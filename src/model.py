"""Ibrahim & Missaoui (2020), Eqs. 1–14 and Algorithms 1–5."""

import math, hashlib
import numpy as np


def bits(x):
    while x:
        b = x & -x
        yield b
        x -= b


def intersect(x, columns, result):
    for b in bits(x):
        result &= columns[b.bit_length() - 1]
        if not result:
            break
    return result


def derive_objects(c, B):
    return intersect(B, c.cols, c.G)


def derive_attributes(c, A):
    return intersect(A, c.rows, c.M)


def closure(c, B):
    return derive_attributes(c, derive_objects(c, B))


def concepts(c):
    """Close-by-One. Reject a child introducing an earlier new attribute."""

    def visit(A, B, start):
        yield B, A
        for i in range(start, len(c.cols)):
            if B >> i & 1:
                continue
            child = A & c.cols[i]
            if not child:
                if (B | ((1 << i) - 1)) == B:
                    yield c.M, 0
                continue
            first = c.rows[(child & -child).bit_length() - 1]
            D = B | (1 << i)
            for bit in bits(first & ~D):
                if not child & ~c.cols[bit.bit_length() - 1]:
                    if bit < 1 << i:
                        break
                    D |= bit
            else:
                yield from visit(child, D, i + 1)

    return dict(visit(c.G, derive_attributes(c, c.G), 0))


def counts(lattice):
    """Partition subsets by closure, querying a trie of smaller closed sets."""
    root = {}
    out = {}

    def subtotal(node, B):
        return node.get(0, 0) + sum(subtotal(v, B) for b, v in node.items() if b & B)

    for B in sorted(lattice, key=int.bit_count):
        out[B] = (1 << B.bit_count()) - subtotal(root, B)
        node = root
        for b in bits(B):
            node = node.setdefault(b, {})
        node[0] = out[B]
    assert sum(out.values()) == 1 << max(map(int.bit_count, lattice))
    return out


def sigma_ex(c):
    return {B: h / (1 << B.bit_count()) for B, h in counts(concepts(c)).items()}


def sigma_in(c):
    lattice = concepts(c)
    h = counts(lattice.values())
    return {B: h[A] / (1 << A.bit_count()) for B, A in lattice.items()}


def decode(keys, rank, order):
    """Zero-based Eqs. 1–2. Empty set last in lexicographic order."""
    size = 1 << len(keys)
    if not 0 <= rank < size:
        raise IndexError(rank)
    if order == "binary_control":
        return sum(keys[-b.bit_length()] for b in bits(rank))
    if order != "lexicographic":
        raise ValueError(order)
    if rank == size - 1:
        return 0
    subset = 0
    for key in keys:
        size >>= 1
        if rank >= size:
            rank -= size
        else:
            subset |= key
            if not rank:
                break
            rank -= 1
    return subset


def minimum_samples(epsilon, delta):
    if not 0 < epsilon < 1 or not 0 < delta < 1:
        raise ValueError()
    return math.floor(math.log(2 / delta) / (2 * epsilon**2)) + 1


def sobol(i, width=64):
    """Algorithm 3 as a fixed-point numerator with denominator 2**width."""
    gray = i ^ (i >> 1)
    x = 0
    for bit in bits(gray):
        j = bit.bit_length()
        x ^= ((1 << j) - 1) << (width - j)
    return x


def inverse(num, den, n, dist, p=0.5, location=0.5, scale=0.5, strict=False):
    """Return zero-based rank and lower/upper support correction flags."""
    if not 0 <= num <= den or n < 1:
        raise ValueError()
    if dist == "uniform":
        return max(0, (num * n - 1) // den), False, False
    s = min(math.nextafter(1.0, 0.0), max(1e-300, num / den))
    if dist == "geometric":
        pos = 1 + math.floor(math.log1p(-s) / math.log1p(-p))
    elif dist == "log-Weibull":
        pos = math.ceil(location - scale * math.log(-math.log(s)))
    else:
        raise ValueError(dist)
    if strict and not 1 <= pos <= n:
        raise ValueError("Outside support")
    return min(n, max(1, pos)) - 1, pos < 1, pos > n


def rng_for(*fields):
    return np.random.PCG64(
        int.from_bytes(hashlib.sha256(repr(fields).encode()).digest(), "big")
    )


def draws(c, B, A, method, order, dist, K, rng, shift="independent", **params):
    """A random permutation per cycle gives balanced prefixes even when N < K."""
    if (
        method not in ("MCS", "LHS", "SoS", "LSS")
        or K < 1
        or shift not in ("shared", "independent")
    ):
        raise ValueError()
    if method in ("SoS", "MCS"):
        K = 1
    keys = list(bits(B))
    n = 1 << len(keys)
    width = max(64, 64 * ((len(keys) + 63) // 64))
    unit = 1 << width

    def random_bits():
        x = rng.random_raw()
        for _ in range(width // 64 - 1):
            x = x << 64 | rng.random_raw()
        return x

    gen = np.random.Generator(rng)
    offsets = {}
    strata = list(range(K))
    j = 0
    while True:
        j += 1
        if K > 1:
            gen.shuffle(strata)
        for i in strata:
            if method == "SoS" or (method == "LSS" and i % 2):
                if shift == "independent" or i not in offsets:
                    offsets[i] = random_bits()
                u = (sobol(j, width) + offsets[i]) % unit
            else:
                u = random_bits()
            # Midpoints exclude endpoints and keep arbitrary-width uniform ranks.
            rank, lo, hi = inverse(
                2 * (i * unit + u) + 1, 2 * K * unit, n, dist, **params
            )
            yield derive_objects(c, decode(keys, rank, order)) == A, lo, hi
