"""Run directly or through pytest."""

from pathlib import Path
import random, math, csv
import pytest, yaml
from src.dataset import Context, get, targets, load
from src.model import *
from src.train import run, trial
from src.evaluate import mae, paired


def test_digits():
    c = get("Digits")
    B = 77
    assert derive_objects(c, B) == 289
    assert sigma_ex(c)[B] == 0.125 and sigma_in(c)[B] == 0.25
    for order, expected in [
        ("lexicographic", "a ac acd acdg acg ad adg ag c cd cdg cg d dg g -"),
        ("binary_control", "- g d dg c cg cd cdg a ag ad adg ac acg acd acdg"),
    ]:
        assert [
            "".join(
                c.attributes[b.bit_length() - 1]
                for b in bits(decode(list(bits(B)), i, order))
            )
            or "-"
            for i in range(16)
        ] == expected.split()


@pytest.mark.parametrize("seed", range(8))
def test_random(seed):
    rng = random.Random(seed)
    c = Context(
        list("abcdef"),
        list("12345"),
        [[rng.randrange(2) for _ in range(5)] for _ in range(6)],
    )
    L = concepts(c)
    assert derive_objects(c, 0) == c.G and derive_attributes(c, 0) == c.M
    assert set(L) == {closure(c, b) for b in range(32)}
    for B, A in L.items():
        assert closure(c, B) == B and derive_attributes(c, A) == B
        subsets = {b for b in range(32) if not b & ~B}
        assert counts(L)[B] == sum(derive_objects(c, b) == A for b in subsets)
        for order in ["binary_control", "lexicographic"]:
            assert {
                decode(list(bits(B)), i, order) for i in range(len(subsets))
            } == subsets


def test_shapes():
    for name, (n, m, *_) in targets.items():
        c = get(name)
        assert c.incidence.shape == (n, m)
        assert sum(counts(concepts(c)).values()) == 2**m
    assert get("Mushroom", "data/mushroom.data").incidence.shape == (8124, 117)


def test_load(tmp_path):
    p = tmp_path / "test.cxt"
    p.write_text("B\n\n2\n2\n\nx\ny\na\nb\nX.\n.X\n")
    assert load(p).rows == [1, 2]
    p = tmp_path / "bad.csv"
    p.write_text(",a,b\nx,1,\n")
    with pytest.raises(ValueError):
        load(p)


def test_math():
    assert minimum_samples(0.1, 0.1) == 150 and minimum_samples(0.001, 0.001) == 3800452
    assert sobol(2) / 2**64 == 0.25 and math.isclose((0.25 + 0.9) % 1, 0.15)
    assert inverse(0, 1, 2, "uniform")[0] == 0
    assert inverse(1, 1, 2, "uniform")[0] == 1
    assert inverse(2**169, 2**169, 2**169, "uniform")[0] == 2**169 - 1
    assert inverse(99, 100, 2, "geometric")[2]
    with pytest.raises(ValueError):
        inverse(99, 100, 2, "geometric", strict=True)
    assert mae([0.5, 1], [0.25, 0.75]) == 0.25
    assert paired([1, 3]) == 2 and paired([1, None]) is None


def test_samples():
    c = get("Digits")

    def sample(method, K, dist="uniform", shift="independent"):
        s = draws(c, 77, 289, method, "lexicographic", dist, K, rng_for(7), shift)
        return [next(s)[0] for _ in range(16)]

    assert sum(sample("LHS", 16)) == 2
    assert sample("MCS", 1) == sample("LSS", 1) == sample("LHS", 1)
    for d in ("uniform", "geometric", "log-Weibull"):
        for shift in ("shared", "independent"):
            for m in ("MCS", "LHS", "LSS", "SoS"):
                assert 0 <= sum(sample(m, 4, d, shift)) <= 16


def test_stop_budget():
    cfg = yaml.safe_load(Path("config.yaml").read_text())

    def check(exp, N, ref={77: (289, 0.125)}):
        return trial(
            get("Digits"), ref, exp, "LHS", "binary_control", "uniform", N, 4, (2,), cfg
        )

    assert check("II", 1)["status"] == "censored"
    assert check("II", 5, {0: (1023, 1)})["actual"] == 1
    assert check("III", 1, {})["status"] == "empty"
    assert check("I", 1)["actual"] == 1 and check("I", 5)["actual"] == 5
    cfg["allocation"] = "ceiling"
    assert check("I", 5)["actual"] == 8


def test_resume(tmp_path):
    cfg = yaml.safe_load(Path("config.yaml").read_text())
    cfg.update(
        datasets={"WomenDavis": "networkx"},
        population="nonempty",
        cap=2,
        budgets=[1],
        N_III=3,
        strata=[2],
    )
    run(cfg, tmp_path)
    p = tmp_path / "real/WomenDavis/results.csv"
    before = p.read_bytes()
    rows = list(csv.DictReader(p.open()))
    assert len(rows) == 52 and rows[0]["concepts"] == "64"
    run(cfg, tmp_path)
    assert before == p.read_bytes()
    cfg["seed"] += 1
    with pytest.raises(ValueError):
        run(cfg, tmp_path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
