"""Метрики по коротким спискам. Не создаём плотную матрицу user × item."""
import numpy as np
from .ranking import K


def positives(mat):
    return np.diff((mat > 0).indptr)


def targets(marked, seen, original):
    """Убираем известные статьи. Пропущенные генератором цели сохраняются."""
    pos = (marked > 0).astype(np.int8)
    gold = pos - pos.multiply(seen != 0)
    gold.eliminate_zeros()
    counts = np.diff(gold.indptr)
    audit = [
        ("Все единицы", int((original > 0).sum()), int(original.sum())),
        ("В каталоге", int((np.diff(pos.indptr) > 0).sum()), pos.nnz),
        ("После исключения истории", int((counts > 0).sum()), gold.nnz),
    ]
    return gold, audit


def evaluate(ids, gold, seen):
    """Макроусреднение по пользователям с хотя бы одной допустимой целью."""
    counts = np.diff(gold.indptr)
    valid = counts > 0
    assert valid.any()
    sort_ids = np.sort(ids, axis=1)
    assert not np.any((np.diff(sort_ids, axis=1) == 0) & (sort_ids[:, 1:] >= 0))
    u, c = np.nonzero(ids >= 0)
    j = ids[u, c]
    assert not np.asarray(seen[u, j]).any()
    hits = np.zeros_like(ids, dtype=bool)
    hits[u, c] = np.asarray(gold[u, j]).ravel() > 0
    recall = hits[valid].sum(axis=1) / counts[valid]
    discount = 1 / np.log2(np.arange(2, ids.shape[1] + 2))
    ideal = np.cumsum(discount)[np.minimum(counts[valid], ids.shape[1]) - 1]
    ndcg = hits[valid] @ discount / ideal
    return float(ndcg.mean()), float(recall.mean())


def group_ndcg(pairs, lists, rel, attr, pair_ppr):
    """Сравниваем перестановки одних и тех же фактически оценённых пар."""
    u, a, c, y = pairs
    # В observed строки уже идут блоками по пользователю и позиции опоры.
    changes = (u[:-1] != u[1:]) | (a[:-1] != a[1:])
    start = np.r_[0, np.flatnonzero(changes) + 1]
    sizes = np.diff(np.r_[start, len(y)])
    n_pos = np.add.reduceat(y, start)
    eligible = n_pos > 0
    mixed = eligible & (n_pos < sizes)
    group = np.repeat(np.arange(len(start)), sizes)
    discount = np.r_[1 / np.log2(np.arange(2, K + 2)), 0.]
    ideal = np.r_[0., np.cumsum(discount)][np.minimum(K, n_pos)]

    def ndcg(score):
        order = np.lexsort((lists.item[a, c], -score[a, c], group))
        rank = np.arange(len(order)) - start[group]
        dcg = np.add.reduceat(y[order] * discount[np.minimum(K, rank)], start)
        return dcg / np.where(eligible, ideal, 1.)

    left, right, graph = ndcg(rel), ndcg(attr), ndcg(pair_ppr)
    summary = [(title, int(mask.sum()), float(left[mask].mean()), float(right[mask].mean()),
                float(graph[mask].mean()))
               for title, mask in (("Есть единица", eligible), ("Есть оба класса", mixed))]
    return summary, len(start), start, sizes, right - left
