"""Input contexts. Earlier columns occupy lower-order bits internally."""

import csv, hashlib
from pathlib import Path
import numpy as np
import networkx as nx

targets = {
    "Mushroom": (8416, 128, 22, 238710),
    "Phytotherapy": (142, 108, 11, 304),
    "PediaLanguages": (316, 169, 8, 188),
    "WomenDavis": (18, 14, 8, 67),
}


class Context:
    def __init__(self, objects, attributes, rows):
        self.objects, self.attributes = list(objects), list(attributes)
        for names in (self.objects, self.attributes):
            if (
                not names
                or len(set(names)) != len(names)
                or any(not s.strip() for s in names)
            ):
                raise ValueError("Missing or duplicate label")
        a = np.asarray(rows)
        if a.shape != (len(objects), len(attributes)) or not np.isin(a, [0, 1]).all():
            raise ValueError("Malformed binary context")
        self.incidence = a.astype(bool)

        def pack(matrix):
            return [
                int.from_bytes(x, "little")
                for x in np.packbits(matrix, axis=1, bitorder="little")
            ]

        self.rows = pack(a.astype(bool))
        self.cols = pack(self.incidence.T)
        self.G = (1 << len(objects)) - 1
        self.M = (1 << len(attributes)) - 1
        self.digest = hashlib.sha256(
            repr((self.objects, self.attributes, self.rows)).encode()
        ).hexdigest()


def pivot(objects, attrs, pairs):
    edges = set(pairs)
    if any(x not in objects or y not in attrs for x, y in edges):
        raise ValueError("Unknown endpoint")
    return Context(
        objects, attrs, [[int((x, y) in edges) for y in attrs] for x in objects]
    )


def load(path):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        if path.suffix.lower() == ".cxt":
            b = f.read().splitlines()
            n, m = map(int, b[2:4])
            start = 5 if not b[4] else 4
            if b[0] != "B" or len(b) != start + 2 * n + m:
                raise ValueError("Invalid CXT")
            return Context(
                b[start : start + n],
                b[start + n : start + n + m],
                [[".X".index(c) for c in row.upper()] for row in b[-n:]],
            )
        rows = list(csv.reader(f))
        if path.suffix == ".data":
            if any(len(r) != 23 or "" in r for r in rows):
                raise ValueError("Expected Mushroom class and 22 features")
            a = np.array(rows)[:, 1:]
            keys = [(i, x) for i, col in enumerate(a.T) for x in sorted(set(col))]
            return Context(
                list(map(str, range(len(a)))),
                [f"{i+1}={x}" for i, x in keys],
                np.column_stack([a[:, i] == x for i, x in keys]),
            )
        return Context(
            [r[0] for r in rows[1:]],
            rows[0][1:],
            [["01".index(c) if len(c) == 1 else -1 for c in r[1:]] for r in rows[1:]],
        )


def get(name, path=None, seed=42):
    if path:
        return load(path)
    if name == "Digits":
        return Context(
            list("0123456789"),
            list("abcdefg"),
            [
                [c in r for c in "abcdefg"]
                for r in "acdefg fg abcef abcfg bdfg abcdg bcdeg afg abcdefg abdfg".split()
            ],
        )
    if name == "WomenDavis":
        g = nx.davis_southern_women_graph()
        return pivot(g.graph["top"], g.graph["bottom"], g.edges())
    n, m, width, _ = targets[name]
    rng = np.random.default_rng(seed + n)
    patterns = np.zeros((8, m), bool)
    for row in patterns:
        row[rng.choice(width * 2, width, replace=False)] = True
    return Context(
        [f"g{i}" for i in range(n)],
        [f"m{i}" for i in range(m)],
        patterns[rng.integers(8, size=n)],
    )
