import csv


def mae(x, y):
    return sum(abs(a - b) for a, b in zip(x, y, strict=True)) / len(x)


def write_table(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        w.writeheader()
        w.writerows(rows)


def paired(values):
    return sum(values) / 2 if len(values) == 2 and None not in values else None


from pathlib import Path
from statistics import mean
from itertools import product
import math, sys
from .dataset import get, targets
from .model import bits, decode, derive_objects, concepts, counts


def sensitivity(out):
    from .train import trial

    c = get("Digits")
    L = concepts(c)
    h = counts(L)
    ref = {b: (a, h[b] / (1 << b.bit_count())) for b, a in L.items()}
    rows = []
    grid = [0.25, 0.5, 0.75]
    for order in ["binary_control", "lexicographic"]:
        for dist, p, loc, scale in [("geometric", p, 0.5, 0.5) for p in grid] + [
            ("log-Weibull", 0.5, a, b) for a, b in product(grid, repeat=2)
        ]:
            errors = []
            for B, (A, truth) in ref.items():
                keys = list(bits(B))
                n = 1 << len(keys)
                # CDF of the clipped, one-based position. First/last bins absorb the tails.
                prev = estimate = 0
                for i in range(1, n + 1):
                    cdf = (
                        1
                        if i == n
                        else (
                            1 - (1 - p) ** i
                            if dist == "geometric"
                            else math.exp(-math.exp((loc - i) / scale))
                        )
                    )
                    if derive_objects(c, decode(keys, i - 1, order)) == A:
                        estimate += cdf - prev
                    prev = cdf
                errors.append(estimate - truth)
            rows.append(
                dict(
                    order=order,
                    distribution=dist,
                    p=p if dist == "geometric" else "",
                    location=loc if dist != "geometric" else "",
                    scale=scale if dist != "geometric" else "",
                    mean_bias=mean(errors),
                    mean_absolute_bias=mean(map(abs, errors)),
                )
            )
    write_table(out / "digits_bias.csv", rows)
    rows = []
    for shift, allocation, method in product(
        ["independent", "shared"], ["balanced", "ceiling"], ["SoS", "LHS", "LSS", "MCS"]
    ):
        cfg = dict(shift=shift, allocation=allocation, params={})
        rows.append(
            dict(
                shift=shift,
                allocation=allocation,
                method=method,
                **trial(
                    c,
                    ref,
                    "I",
                    method,
                    "lexicographic",
                    "uniform",
                    31,
                    4,
                    (42, "Digits", method),
                    cfg,
                ),
            )
        )
    write_table(out / "digits_profiles.csv", rows)


def figure1(out, plt):
    import networkx as nx

    c = get("Digits")
    L = concepts(c)
    graph = nx.DiGraph()
    graph.add_nodes_from(L)
    graph.add_edges_from((b, d) for b in L for d in L if b != d and b & d == b)
    graph = nx.transitive_reduction(graph)
    fig, (a, b) = plt.subplots(
        2, 1, figsize=(15, 11), height_ratios=[1, 2], layout="constrained"
    )
    a.imshow(c.incidence, cmap="Blues", aspect=0.4, vmin=0, vmax=1.4)
    a.set_xticks(range(7), c.attributes)
    a.set_yticks(range(10), c.objects)
    a.set_title("Digits   /   Segment incidence")
    labels = {
        x: "".join(c.attributes[k.bit_length() - 1] for k in bits(x)) or "∅" for x in L
    }
    positions = {}
    for level in range(8):
        group = [x for x in L if x.bit_count() == level]
        for i, x in enumerate(group):
            positions[x] = ((i + 0.5) / len(group), -level)
    nx.draw_networkx_edges(graph, positions, ax=b, arrows=False, edge_color="#92a9bd")
    nx.draw_networkx_labels(
        graph,
        positions,
        labels,
        ax=b,
        font_size=9,
        bbox=dict(facecolor="#e6f5fa", edgecolor="#6694aa", boxstyle="round,pad=.35"),
    )
    b.set_title("Concept intents   /   Cover relations")
    b.axis("off")
    fig.savefig(out / "Fig1.png", dpi=155)
    plt.close(fig)


def render(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import yaml

    cfg = yaml.safe_load((out / "config.yaml").read_text())
    plt.rcParams.update(
        {
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.titlecolor": "#173757",
            "font.size": 10,
        }
    )
    figure1(out, plt)
    sensitivity(out)
    styles = {"LHS": "b--", "LSS": "g-.", "MCS": "k:", "SoS": "r-"}
    for rep in range(cfg["replicates"]):
        base = out / f"figures_{rep}"
        base.mkdir(exist_ok=True)
        fig6, axes6 = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
        fig7, axes7 = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
        timings = []
        metrics = []
        changes = []
        for idx, name in enumerate(targets):
            files = list(out.glob("*/" + name + "/results.csv"))
            if not files:
                continue
            with files[0].open() as f:
                rows = [r for r in csv.DictReader(f) if int(r["rep"]) == rep]
            title = (
                name
                + "  /  "
                + (
                    "NetworkX"
                    if cfg["datasets"][name] == "networkx"
                    else rows[0]["source"]
                )
            )
            fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout="constrained")
            a6, a7 = axes6.flat[idx], axes7.flat[idx]
            for j, dist in enumerate(cfg["distributions"]):
                for mi, m in enumerate(cfg["methods"]):
                    times = []
                    record = dict(dataset=name, distribution=dist, method=m)
                    for oi, order in enumerate(cfg["orders"]):
                        group = [
                            r
                            for r in rows
                            if r["distribution"] == dist
                            and r["method"] == m
                            and r["order"] == order
                        ]
                        line = [r for r in group if r["experiment"] == "I" and r["mae"]]
                        ax = axes[j, oi]
                        ax.set(
                            title=f'{dist}   ·   {order.replace("_"," ")}',
                            xlabel="Draw budget N",
                            ylabel="Mean absolute error",
                        )
                        if line:
                            y = [float(r["mae"]) for r in line]
                            ax.plot(
                                [int(r["requested"]) for r in line],
                                y,
                                styles[m],
                                label=m,
                            )
                            metrics.append(
                                dict(
                                    dataset=name,
                                    method=m,
                                    distribution=dist,
                                    order=order,
                                    mean_over_budgets=mean(y),
                                    last_mae=y[-1],
                                )
                            )
                        for r in group:
                            if r["experiment"] == "II":
                                times.append(
                                    float(r["seconds"])
                                    if r["status"] == "reached"
                                    else None
                                )
                                for key in ("status", "actual", "mae", "seconds"):
                                    record[order + "_" + key] = r[key]
                    tau = paired(times)
                    timings.append(dict(**record, tau=tau))
                    x = j + (mi - 1.5) * 0.19
                    if tau is None:
                        a6.text(x, 0, "×", ha="center", color="#677284")
                    else:
                        a6.bar(x, tau, 0.18, color=styles[m][0])
            for ax in axes.flat:
                ax.grid(alpha=0.17)
            axes[0, 0].legend(ncol=4, fontsize=8)
            fig.suptitle(title + "   |   Experiment I", fontsize=16)
            fig.savefig(base / f"Fig{idx+2}.png", dpi=130)
            plt.close(fig)
            a6.set(
                title=title,
                xticks=range(len(cfg["distributions"])),
                xticklabels=cfg["distributions"],
                ylabel="Seconds per concept",
            )
            a6.set_ylim(bottom=0)
            a7.set(title=title, xlabel="Strata K", ylabel="Mean absolute error")
            for m in ("LHS", "LSS"):
                curve = {}
                for k in cfg["strata"]:
                    vals = [
                        float(r["mae"])
                        for r in rows
                        if r["experiment"] == "III"
                        and r["method"] == m
                        and int(r["K"]) == k
                        and r["mae"]
                    ]
                    if vals:
                        y = mean(vals)
                        changes.append(
                            dict(
                                dataset=name,
                                method=m,
                                K=k,
                                mean_mae=y,
                                change=y - list(curve.values())[-1] if curve else None,
                            )
                        )
                        curve[k] = y
                if curve:
                    a7.plot(
                        list(curve),
                        list(curve.values()),
                        "b--o" if m == "LHS" else "r-o",
                        label=m,
                    )
            if a7.lines:
                a7.legend()
            else:
                a7.text(0.5, 0.5, "No eligible results", ha="center")
        from matplotlib.patches import Patch

        fig6.legend(
            handles=[Patch(color=styles[m][0], label=m) for m in cfg["methods"]],
            loc="outside lower center",
            ncol=4,
        )
        fig6.suptitle(
            f'Experiment II   /   Target {cfg["target"]}   ·   × means no paired time by N = {cfg["cap"]}'
        )
        fig7.suptitle(f'Experiment III   /   Mean over orders at N = {cfg["N_III"]}')
        for i, fig in [(6, fig6), (7, fig7)]:
            fig.savefig(base / f"Fig{i}.png", dpi=135)
            plt.close(fig)
        write_table(base / "timings.csv", timings)
        write_table(base / "errors.csv", metrics)
        write_table(base / "strata.csv", changes)


if __name__ == "__main__":
    render(Path(sys.argv[1] if len(sys.argv) > 1 else "results"))
