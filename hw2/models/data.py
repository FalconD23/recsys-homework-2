"""Чтение архива по строкам. Исходные идентификаторы статей — знаковые int64."""
import csv
import gzip
import hashlib
import json
import re
import sys
from array import array
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

SEED = 42
BUCKETS = 8
MIN_HISTORY, MAX_HISTORY, MIN_LIKES = 60, 1500, 5
N_ITEMS, N_ANCHORS = 6000, 12
HISTORY, LEARN = 0.65, 0.20
KEY = re.compile(r"'(-?\d+)':")
PAIR = re.compile(r"'(-?\d+)': ([01])")
csv.field_size_limit(sys.maxsize)


def stable_id(uid, seed=SEED):
    key = f"{seed}/{uid}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")


def sample(source, cache):
    """Аудит объёма входа и раздельный кеш train/test. Метки test здесь не читаются."""
    source, cache = Path(source), Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    file = source / "user_ratings.gz"
    marker = cache / "stats.json"
    config = [file.stat().st_size, file.stat().st_mtime_ns, SEED, BUCKETS,
              MIN_HISTORY, MAX_HISTORY, MIN_LIKES]
    if marker.is_file() and all((cache / f"{s}.csv").is_file() for s in ("train", "test")):
        stats = json.loads(marker.read_text())
        if config == stats["config"] and "cohorts" in stats:
            return stats
    marker.unlink(missing_ok=True)
    stats = dict(config=config, eligible=0)
    counts, ids = Counter(), [set(), set()]
    cohorts = {name: [] for name in ("all", "eligible", "sample")}
    users = set()
    with (gzip.open(file, "rt", encoding="utf-8", newline="") as src,
          (cache / "train.csv").open("w", newline="") as train,
          (cache / "test.csv").open("w", newline="") as test):
        reader = csv.reader(src)
        assert next(reader)[1:] == ["userId", "trainRatings", "testRatings"]
        w_train, w_test = csv.writer(train), csv.writer(test)
        for _, uid, raw, heldout in reader:
            if uid in users:
                raise ValueError("Повтор userId")
            users.add(uid)
            a, b = KEY.findall(raw), KEY.findall(heldout)
            if len(a) != raw.count(":") or len(b) != heldout.count(":"):
                raise ValueError("Неизвестный формат ключей")
            ids[0].update(a)
            ids[0].update(b)
            counts["users_all"] += 1
            counts["train_all"] += len(a)
            counts["test_all"] += len(b)
            profile = (len(a), raw.count(": 1"))
            cohorts["all"].append(profile)
            if not (MIN_HISTORY <= len(a) <= MAX_HISTORY and profile[1] >= MIN_LIKES):
                continue
            stats["eligible"] += 1
            cohorts["eligible"].append(profile)
            if stable_id(uid) % BUCKETS:
                continue
            cohorts["sample"].append(profile)
            counts["users_sample"] += 1
            counts["train_sample"] += len(a)
            counts["test_sample"] += len(b)
            ids[1].update(a)
            ids[1].update(b)
            w_train.writerow([uid, raw])
            w_test.writerow([uid, heldout])
    stats.update(counts)
    stats.update(items_all=len(ids[0]), items_sample=len(ids[1]))
    stats["cohorts"] = {}
    for name, profiles in cohorts.items():
        length, likes = np.asarray(profiles).T
        stats["cohorts"][name] = {
            "users": len(length), "quartiles": np.percentile(length, [25, 50, 75]).tolist(),
            "positive_rate": float(likes.sum() / length.sum()),
        }
    marker.write_text(json.dumps(stats))
    return stats


def ratings(raw):
    pairs = PAIR.findall(raw)
    if len(pairs) != raw.count(":"):
        raise ValueError("Ожидались бинарные оценки из архива Дзена")
    return [(int(k), int(v)) for k, v in pairs]


def rows_to_csr(indices, data, indptr, shape):
    # Храним 1 для положительных и -1 для явных нулей. Пропуски в CSR равны 0.
    mat = sparse.csr_matrix((np.asarray(data), np.asarray(indices), np.asarray(indptr)),
                            shape=shape, dtype=np.int8)
    mat.sort_indices()
    assert mat.has_canonical_format
    return mat


def split(cache):
    """Строки трёх матриц идут в одном порядке. Словарь нужен только для индексации."""
    mapping, users = {}, []
    blocks = [(array("i"), array("b"), array("i", [0])) for _ in range(3)]
    with (cache / "train.csv").open(newline="") as src:
        for uid, raw in csv.reader(src):
            users.append(uid)
            pairs = sorted(ratings(raw))
            n = len(pairs)
            order = np.random.default_rng(stable_id(uid, SEED + 1)).permutation(n)
            a, b = int(HISTORY * n), int((HISTORY + LEARN) * n)
            for block, idx in zip(blocks, (order[:a], order[a:b], order[b:])):
                indices, data, ptr = block
                for pos in idx:
                    item, value = pairs[pos]
                    indices.append(mapping.setdefault(item, len(mapping)))
                    data.append(2 * value - 1)
                ptr.append(len(indices))
    shape = len(users), len(mapping)
    mats = [rows_to_csr(*block, shape) for block in blocks]
    return users, np.array(list(mapping), dtype=np.int64), mats


def metadata(source, cache, item_ids, chars=2500):
    file = source / "item_meta.gz"
    signature = hashlib.sha256(item_ids.tobytes()).hexdigest()[:20]
    path = cache / f"meta-{signature}-{file.stat().st_mtime_ns}-{chars}.json"
    if path.exists():
        return json.loads(path.read_text())
    target = set(item_ids.tolist())
    found = {}
    total = 0
    with gzip.open(file, "rt", encoding="utf-8", newline="") as src:
        reader = csv.reader(src)
        assert next(reader)[1:] == ["itemId", "title", "content"]
        for _, key, title, body in reader:
            total += 1
            item = int(key)
            if item in target and title.strip() and body.strip():
                found[item] = [" ".join(title.split()), body[:chars]]
    texts = [found.get(i) for i in item_ids]
    path.write_text(json.dumps([total, texts], ensure_ascii=False))
    return total, texts


def catalog(source, cache, item_ids, mats, limit=N_ITEMS, chars=2500):
    # Частоты считаются только по истории. Разрешение ничьих по исходному ID.
    views = np.bincount(mats[0].indices, minlength=len(item_ids))
    order = np.lexsort((item_ids, -views))[:limit]
    order = order[views[order] > 0]
    n_meta, text = metadata(source, cache, item_ids[order], chars=chars)
    keep = np.array([t is not None for t in text])
    idx = order[keep]
    titles, bodies = zip(*(t for t in text if t is not None))
    result = [mat[:, idx].sorted_indices() for mat in mats]
    return item_ids[idx], titles, bodies, result, n_meta


def anchors(hist):
    """До 12 положительных опор в случайном порядке, фиксированном для всех вариантов."""
    rng = np.random.default_rng(SEED + 2)
    result = []
    for u in range(hist.shape[0]):
        ids, signs = row(hist, u)
        result.append(rng.permutation(ids[signs == 1])[:N_ANCHORS])
    return result


def row(mat, u):
    sl = slice(*mat.indptr[u:u+2])
    return mat.indices[sl], mat.data[sl]


def load_test(cache, users, items):
    mapping = {item: i for i, item in enumerate(items)}
    indices, data, ptr = array("i"), array("b"), array("i", [0])
    original_pos = np.zeros(len(users), dtype=np.int32)
    with (cache / "test.csv").open(newline="") as src:
        for u, (uid, raw) in enumerate(csv.reader(src)):
            assert users[u] == uid
            for key, y in ratings(raw):
                original_pos[u] += y
                if key in mapping:
                    indices.append(mapping[key])
                    data.append(2 * y - 1)
            ptr.append(len(indices))
    assert len(ptr) == len(users) + 1
    return rows_to_csr(indices, data, ptr, (len(users), len(items))), original_pos
