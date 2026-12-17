"""Пересечение с показами, агрегация списков и персональный ранкер."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize

from .data import SEED, row, stable_id
from .lists import booster

M = 100
K = 10
GRAPH_K, STEPS, DAMPING = 12, 4, 0.8


def training_roles(users):
    # Две независимые части learn. Бустинг выдачи видит только чужие для
    # модели аттрактивности метки. Валидация и тест в обучении не участвуют.
    return np.array([stable_id(u, SEED + 3) % 5 < 3 for u in users])


def observed(lists, keep, anchors, marks, use):
    """Только показанные (user, anchor, candidate) с явным 0 или 1."""
    labels = np.zeros(marks.shape[1], dtype=np.int8)
    chunks = []
    for u in np.flatnonzero(use):
        aa = anchors[u]
        ids, signs = row(marks, u)
        labels[ids] = signs
        y = labels[lists.item[aa]]
        r, c = np.nonzero(keep[aa] & (y != 0))
        if len(r):
            chunks.append(np.stack([np.full_like(r, u), aa[r], c, y[r, c] > 0])
                          .astype(np.int32))
        labels[ids] = 0
    return np.concatenate(chunks, axis=1)


@dataclass
class Pool:
    ids: np.ndarray
    support: np.ndarray
    relevance: np.ndarray
    attraction: np.ndarray
    retrieval: np.ndarray


def pool(lists, anchors, seen, mask, rel=None, attr=None):
    """Отбор top-M по сумме RRF. Пропуски в выдаче обозначаются -1."""
    shape = (seen.shape[0], M)
    out = Pool(np.full(shape, -1, np.int32), np.zeros(shape, np.int16),
               *[np.zeros(shape, np.float32) for _ in range(3)])
    blocked = np.zeros(seen.shape[1], dtype=bool)
    for u, aa in enumerate(anchors):
        known = row(seen, u)[0]
        blocked[known] = True
        r, c = np.nonzero(mask[aa] & ~blocked[lists.item[aa]])
        blocked[known] = False
        if not len(r):
            continue
        a = aa[r]
        ids, rev, count = np.unique(lists.item[a, c], return_inverse=True, return_counts=True)
        fused = np.bincount(rev, weights=lists.retrieval[a, c])
        order = np.lexsort((ids, -fused))[:M]
        sl = slice(len(order))
        out.ids[u, sl] = ids[order]
        out.support[u, sl] = count[order]
        out.retrieval[u, sl] = fused[order]
        for values, target in ((rel, out.relevance), (attr, out.attraction)):
            if values is not None:
                maximum = np.zeros(len(ids), dtype=np.float32)
                np.maximum.at(maximum, rev, values[a, c])
                target[u, sl] = maximum[order]
    return out


def graph_scores(lists, anchors, candidates):
    """Приближение Personalized PageRank. Строка переходов нормирована по сумме."""
    n = len(lists.item)
    cols = lists.item[:, :GRAPH_K].ravel()
    weights = lists.retrieval[:, :GRAPH_K].ravel()
    rows = np.repeat(np.arange(n), GRAPH_K)
    graph = sparse.csr_matrix((weights, (rows, cols)), shape=(n, n))
    graph.eliminate_zeros()
    empty = np.diff(graph.indptr) == 0
    if empty.any():
        graph = graph + sparse.diags(empty.astype(np.float32))
    transition = normalize(graph, norm="l1").T.tocsr()
    output = np.zeros_like(candidates, dtype=np.float32)
    for start in range(0, len(anchors), 48):
        sl = slice(start, start + 48)
        aa = anchors[sl]
        restart = np.zeros((n, len(aa)), dtype=np.float32)
        for col, ids in enumerate(aa):
            if len(ids):
                restart[ids, col] = 1 / len(ids)
        p = restart
        for _ in range(STEPS):
            p = (1 - DAMPING) * restart + DAMPING * (transition @ p)
        output[sl] = np.take_along_axis(p.T, candidates[sl].clip(min=0), axis=1)
    output[candidates < 0] = 0
    return output


def pair_graph_scores(lists):
    """PPR для пар i2i. Стартуем из одной статьи, сохраняем только её кандидатов."""
    starts = np.arange(len(lists.item))[:, None]
    return graph_scores(lists, starts, np.where(lists.valid, lists.item, -1))


def features(lists, candidates, ppr, u, c):
    item = candidates.ids[u, c]
    return np.column_stack([
        candidates.relevance[u, c], candidates.attraction[u, c],
        candidates.support[u, c], candidates.retrieval[u, c], ppr[u, c],
        np.log1p(lists.views[item]), np.log1p(lists.likes[item]), lists.rate[item],
    ]).astype(np.float32)


def fit_ranker(lists, candidates, anchors, learn, use):
    u, c = np.nonzero((candidates.ids >= 0) & use[:, None])
    signs = np.asarray(learn[u, candidates.ids[u, c]]).ravel()
    observed = signs != 0
    y = signs[observed] > 0
    u, c = u[observed], c[observed]
    ppr = graph_scores(lists, anchors, candidates.ids)
    model = booster(45, 10).fit(features(lists, candidates, ppr, u, c), y)
    return model, (len(y), int(y.sum()), len(np.unique(u)))


def predict_ranker(model, lists, candidates, anchors):
    ppr = graph_scores(lists, anchors, candidates.ids)
    scores = np.zeros_like(ppr)
    u, c = np.nonzero(candidates.ids >= 0)
    for start in range(0, len(u), 50_000):
        sl = slice(start, start + 50_000)
        x = features(lists, candidates, ppr, u[sl], c[sl])
        scores[u[sl], c[sl]] = model.predict_proba(x)[:, 1]
    return scores


def popular(lists, seen):
    """Число единиц в истории. Ничьи разрешаем по индексу в каталоге."""
    order = np.argsort(-lists.likes, kind="stable")
    blocked = np.zeros(seen.shape[1], dtype=bool)
    top = np.empty((seen.shape[0], K), dtype=np.int32)
    for u in range(len(top)):
        ids = row(seen, u)[0]
        blocked[ids] = True
        head = order[:K + len(ids)]
        top[u] = head[~blocked[head]][:K]
        blocked[ids] = False
    return top


def rerank(candidates, scores, fallback):
    # При равенстве скоров сохраняем порядок отбора. Все методы получают
    # один и тот же способ дополнения коротких списков до K.
    order = np.argsort(-np.where(candidates.ids >= 0, scores, -np.inf),
                       axis=1, kind="stable")[:, :K]
    top = np.take_along_axis(candidates.ids, order, axis=1)
    for u in np.flatnonzero(top[:, -1] < 0):
        result = list(dict.fromkeys([i for i in top[u] if i >= 0] + list(fallback[u])))
        top[u] = result[:K]
    return top
