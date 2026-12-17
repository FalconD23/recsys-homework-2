"""Поиск соседей блоками, слабая разметка и два уровня оценки пар."""
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .data import SEED

NEIGHBORS = 80
BLOCK = 80
BODY_CUT = 0.08
FILTER_CUT = 0.05
RRF_OFFSET = 20
REL_LIMIT = 100_000


def booster(steps, leaves):
    return HistGradientBoostingClassifier(
        max_iter=steps, max_leaf_nodes=leaves, max_bins=64, min_samples_leaf=40,
        l2_regularization=2.0, learning_rate=0.1, early_stopping=False,
        random_state=SEED,
    )


@dataclass
class Lists:
    # Строка соответствует опоре. Незаполненные места отсекаются маской valid.
    item: np.ndarray
    valid: np.ndarray
    retrieval: np.ndarray
    features: np.ndarray
    related: np.ndarray
    likes: np.ndarray
    views: np.ndarray
    rate: np.ndarray


def top(scores, offset):
    """Положительные соседи, без самой опоры. При ничьей первым идёт меньший индекс."""
    r = np.arange(len(scores))
    scores[r, offset + r] = 0
    idx = np.argsort(-scores, axis=1, kind="stable")[:, :NEIGHBORS]
    return np.where(scores[r[:, None], idx] > 0, idx, -1)


def build_lists(hist, titles, bodies):
    n = hist.shape[1]
    pos = (hist.T > 0).astype(np.float32).tocsr()
    likes = np.diff(pos.indptr).astype(np.float32)
    views = np.bincount(hist.indices, minlength=n).astype(np.float32)
    rate = (likes + 30 * likes.sum() / views.sum()) / (views + 30)
    # Отдельный текстовый канал только для разметки. Префикс слова сглаживает окончания.
    body = TfidfVectorizer(
        token_pattern=r"(?u)\b([а-яёa-z]{5})[а-яёa-z]*\b", min_df=3,
        max_df=0.08, sublinear_tf=True, dtype=np.float32,
    ).fit_transform(bodies)
    word = TfidfVectorizer(token_pattern=r"(?u)\b\w{3,}\b", max_df=0.10,
                           dtype=np.float32).fit_transform(titles)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=2,
                           max_df=0.15, dtype=np.float32).fit_transform(titles)
    cf = normalize(pos)
    vectors = [word, cf, char, body]
    transposes = [v.T.tocsr() for v in vectors]
    width = 2 * NEIGHBORS
    item = np.zeros((n, width), dtype=np.int32)
    retrieval = np.zeros_like(item, dtype=np.float32)
    features = np.zeros((n, width, 5), dtype=np.float32)
    related = np.zeros_like(item, dtype=bool)
    weights = (1 / (RRF_OFFSET + np.arange(1, NEIGHBORS + 1))).astype(np.float32)
    for start in range(0, n, BLOCK):
        sl = slice(start, min(start + BLOCK, n))
        # В памяти одновременно только BLOCK строк каждой матрицы сходства.
        lex, sim, grams, label = [
            (v[sl] @ vt).toarray() for v, vt in zip(vectors, transposes)
        ]
        rows = np.arange(len(lex))[:, None]
        fused = np.zeros_like(lex)
        for channel in (lex, sim):
            idx = top(channel, start)
            # -1 обозначает пропуск. Не добавляем его в индекс.
            r, c = np.nonzero(idx >= 0)
            fused[r, idx[r, c]] += weights[c]
        cand = np.argsort(-fused, axis=1, kind="stable")[:, :width]
        item[sl] = cand
        retrieval[sl] = fused[rows, cand]
        a, b = likes[sl, None], likes[cand]
        common = np.rint(sim[rows, cand] * np.sqrt(a * b))
        features[sl] = np.stack([
            lex[rows, cand], grams[rows, cand], sim[rows, cand],
            np.log1p(common), common / np.maximum(1, a + b - common),
        ], axis=-1)
        related[sl] = label[rows, cand] >= BODY_CUT
    return Lists(item, retrieval > 0, retrieval, features, related, likes, views, rate)


def fit_relevance(lists):
    """Обе ориентации пары попадают в одну выборку. Контроль около 20% пар."""
    i, j = np.arange(len(lists.item), dtype=np.int64)[:, None], lists.item
    key = np.minimum(i, j) * len(lists.item) + np.maximum(i, j)
    control = (((key * 2654435761 + SEED) % 2**32) % 5 == 0) & lists.valid
    pool = np.flatnonzero(lists.valid & ~control)
    idx = np.random.default_rng(SEED).choice(pool, min(len(pool), REL_LIMIT), replace=False)
    features = lists.features.reshape(-1, lists.features.shape[-1])
    model = booster(45, 12).fit(features[idx], lists.related.ravel()[idx])
    prob = np.zeros(lists.item.shape, dtype=np.float32)
    for lo in range(0, len(features), 50_000):
        part = slice(lo, lo + 50_000)
        prob.ravel()[part] = model.predict_proba(features[part])[:, 1]
    prob[~lists.valid] = 0
    keep = lists.valid & (prob >= FILTER_CUT)
    return prob, keep, control, len(idx)


def attraction_features(lists, rel, rows, cols):
    j = lists.item[rows, cols]
    return np.column_stack([
        rel[rows, cols], lists.features[rows, cols], lists.retrieval[rows, cols],
        np.log1p(lists.likes[j]), np.log1p(lists.views[j]), lists.rate[j],
        lists.rate[rows], np.log1p(lists.likes[rows]),
    ]).astype(np.float32)


def fit_attraction(lists, rel, keep, pairs):
    """Один прогноз на пару (опора, кандидат), общую для разных пользователей."""
    u, r, c, y = pairs
    model = booster(55, 12).fit(attraction_features(lists, rel, r, c), y)
    score = np.zeros_like(rel)
    rows, cols = np.nonzero(keep)
    for lo in range(0, len(rows), 50_000):
        a, b = rows[lo:lo+50_000], cols[lo:lo+50_000]
        score[a, b] = model.predict_proba(attraction_features(lists, rel, a, b))[:, 1]
    return score
