"""Дополнительная проверка Recall@100 на всех целях валидации. Запуск из hw2."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from . import data, lists, metrics, ranking


def check(source, cache, limit, item_ids, parts, gold, seen):
    items, titles, bodies, (hist, learn, _), _ = data.catalog(
        source, cache, item_ids, parts, limit=limit)
    anchors = data.anchors(hist)
    neighbors = lists.build_lists(hist, titles, bodies)
    del titles, bodies
    _, keep, _, _ = lists.fit_relevance(neighbors)
    known = hist + learn

    # Возвращаем ID в пространство полного train. Последний элемент сохраняет пропуск -1.
    index = {item: i for i, item in enumerate(item_ids)}
    original = np.array([index[item] for item in items] + [-1])
    for label, mask in [("до", neighbors.valid), ("после", keep)]:
        candidates = ranking.pool(neighbors, anchors, known, mask)
        ids = original[candidates.ids]
        _, recall = metrics.evaluate(ids, gold, seen)
        print(f"Лимит {limit}, статей {len(items)}, {label} фильтра, "
              f"Recall@{ranking.M} = {recall:.6f}")


def main():
    source = Path(os.environ.get("ZEN_DATA", "data/zen_dataset"))
    if "ZEN_DATA" not in os.environ and not source.is_dir():
        source = Path("../../zen_dataset")
    cache = Path("data/cache")
    data.sample(source, cache)
    _, item_ids, parts = data.split(cache)
    seen = parts[0] + parts[1]
    gold = parts[2] > 0
    print(f"Пользователей с целями {np.count_nonzero(np.diff(gold.indptr))}, целей {gold.nnz}")
    check(source, cache, data.N_ITEMS, item_ids, parts, gold, seen)
    with TemporaryDirectory() as tmp:
        check(source, Path(tmp), 2 * data.N_ITEMS, item_ids, parts, gold, seen)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
