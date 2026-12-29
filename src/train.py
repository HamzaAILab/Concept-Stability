"""Single-worker simulation scheduler. Checkpoint at completed parameter cells."""

import argparse, csv, hashlib, json, platform, time, os, sys
from itertools import product
from pathlib import Path
import yaml
from .dataset import get, targets
from .model import concepts, counts, draws, rng_for, derive_objects, derive_attributes
from .evaluate import mae, write_table


def trial(c, reference, exp, method, order, dist, budget, k, seed, cfg):
    if not reference:
        return dict(
            status="empty",
            requested=budget,
            actual=0,
            mae=None,
            seconds=None,
            low=None,
            high=None,
        )
    streams = []
    actual = []
    for B, (A, truth) in reference.items():
        K = (k or (4 if B.bit_count() > 3 else 2)) if method in ("LSS", "LHS") else 1
        rng = rng_for(*seed, B)
        streams.append(
            draws(c, B, A, method, order, dist, K, rng, cfg["shift"], **cfg["params"])
        )
        actual.append(
            ((budget + K - 1) // K) * K
            if cfg["allocation"] == "ceiling" and exp != "II"
            else budget
        )
    exact = [x[1] for x in reference.values()]
    hits = [0] * len(exact)
    low = high = elapsed = 0
    if exp == "II":
        status = "censored"
        for n in range(1, budget + 1):
            start = time.perf_counter()
            for i, stream in enumerate(streams):
                h, l, u = next(stream)
                hits[i] += h
                low += l
                high += u
            estimates = [h / n for h in hits]
            elapsed += time.perf_counter() - start
            error = mae(exact, estimates)
            if error <= cfg["target"]:
                status = "reached"
                break
        actual = [n] * len(exact)
    else:
        status = "fixed"
        start = time.perf_counter()
        for i, stream in enumerate(streams):
            for _ in range(actual[i]):
                h, l, u = next(stream)
                hits[i] += h
                low += l
                high += u
        estimates = [h / n for h, n in zip(hits, actual)]
        elapsed = time.perf_counter() - start
        error = mae(exact, estimates)
    return dict(
        status=status,
        requested=budget,
        actual=sum(actual) / len(actual),
        min_draws=min(actual),
        max_draws=max(actual),
        mae=error,
        seconds=elapsed / len(exact),
        low=low / sum(actual),
        high=high / sum(actual),
    )


def run(cfg, out):
    start = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if cfg["population"] not in ("complete", "nonempty") or cfg["allocation"] not in (
        "ceiling",
        "balanced",
    ):
        raise ValueError("Unknown policy")
    if (
        min(
            *cfg["budgets"], *cfg["strata"], cfg["N_III"], cfg["cap"], cfg["replicates"]
        )
        < 1
    ):
        raise ValueError("Positive budgets required")
    if not all(0 < cfg["params"][s] < 1 for s in ("p", "location", "scale")):
        raise ValueError("Invalid transform parameters")
    code = hashlib.sha256(
        b"".join(
            p.read_bytes()
            for p in sorted(Path(__file__).parent.glob("*.py"))
            if p.name != "evaluate.py"
        )
    ).hexdigest()
    audit = []
    for name, path in cfg["datasets"].items():
        kind = "synthetic" if path == "synthetic" else "real"
        c = get(
            name,
            None if path in ("networkx", "synthetic", "figure1") else path,
            cfg["seed"],
        )
        d = out / kind / name
        d.mkdir(parents=True, exist_ok=True)
        fingerprint = hashlib.sha256(
            json.dumps([cfg, c.digest, code], sort_keys=True).encode()
        ).hexdigest()
        stamp = d / "identity.txt"
        if stamp.exists() and stamp.read_text() != fingerprint:
            raise ValueError(
                "Changed inputs, code or settings. Choose a new output folder."
            )
        stamp.write_text(fingerprint)
        L = concepts(c)
        H = counts(L)
        assert all(
            derive_objects(c, B) == A and derive_attributes(c, A) == B
            for B, A in L.items()
        )
        ref = {
            B: (A, H[B] / (1 << B.bit_count()))
            for B, A in L.items()
            if A or cfg["population"] == "complete"
        }
        write_table(
            d / "exact.csv",
            [
                dict(
                    intent_hex=hex(B),
                    extent_size=A.bit_count(),
                    generators=H[B],
                    sigma_ex=H[B] / (1 << B.bit_count()),
                    included=B in ref,
                )
                for B, A in L.items()
            ],
        )
        audit.append(
            dict(
                dataset=name,
                source=path,
                rows=len(c.rows),
                columns=len(c.cols),
                complete=len(L),
                nonempty=sum(bool(A) for A in L.values()),
                maximum=len(c.cols),
                maximum_nonempty=max(B.bit_count() for B, A in L.items() if A),
                published_shape_max_count=targets.get(name),
                sha256=c.digest,
            )
        )
        (d / "attributes.json").write_text(json.dumps(c.attributes))
        log = d / "checkpoint.jsonl"
        done = {}
        if log.exists():
            with log.open("rb+") as f:
                while line := f.readline():
                    if not line.endswith(b"\n"):
                        f.seek(-len(line), 1)
                        f.truncate()
                        break
                    row = json.loads(line)
                    done[row["key"]] = row
        with log.open("a", encoding="utf8", newline="\n") as f:
            for rep, exp in product(range(cfg["replicates"]), cfg["experiments"]):
                print(name, rep, exp, flush=True)
                pop = {
                    B: v for B, v in ref.items() if exp != "III" or B.bit_count() >= 4
                }
                grid = {
                    "I": [(n, 0) for n in cfg["budgets"]],
                    "II": [(cfg["cap"], 0)],
                    "III": [(cfg["N_III"], k) for k in cfg["strata"]],
                }[exp]
                for method, order, dist, (n, k) in product(
                    cfg["methods"], cfg["orders"], cfg["distributions"], grid
                ):
                    if exp == "III" and (
                        method not in ("LHS", "LSS") or dist != "uniform"
                    ):
                        continue
                    seed = (
                        cfg["seed"],
                        name,
                        rep,
                        exp,
                        method,
                        order,
                        dist,
                        n if exp != "II" else None,
                        k,
                    )
                    key = repr(seed)
                    if key in done:
                        continue
                    row = dict(
                        key=key,
                        dataset=name,
                        source=kind,
                        rep=rep,
                        experiment=exp,
                        method=method,
                        order=order,
                        distribution=dist,
                        K=k or "auto",
                        concepts=len(pop),
                        **trial(c, pop, exp, method, order, dist, n, k, seed, cfg),
                    )
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    done[key] = row
        write_table(d / "results.csv", list(done.values()))
    write_table(out / "table2.csv", audit)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out / "machine.json").write_text(
        json.dumps(
            dict(
                system=platform.platform(),
                cpu=platform.processor() or platform.machine(),
                workers=1,
                python=sys.version,
                wall_seconds_this_invocation=time.perf_counter() - start,
                code_hash=code,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--out", default="results")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.full:
        cfg.update(budgets=list(range(1, 101)), cap=100000)
    run(cfg, args.out)
