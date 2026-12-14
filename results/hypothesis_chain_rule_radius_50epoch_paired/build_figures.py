"""Build the paired study figures and copy its evidence tables from the raw run."""

import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "hypothesis-paired50-seeds123"
FIGURES = HERE / "figures"
TABLES = HERE / "tables"
SEEDS = (1, 2, 3)
METHODS = {"sam": ("SAM", "#275985"), "cr": ("CR-SAM", "#bd493e")}


def rows(name):
    with (RAW / "report" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def export(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def fixed_checkpoint_sweep(diagnostics):
    keys = ("correction_norm", "correction_ratio", "criterion_increase",
            "first_order_prediction", "taylor_residual")
    groups = defaultdict(list)
    for row in diagnostics:
        assert row["mode"] == "train_fixed_realization" and float(row["training_rho"]) == 0.05
        groups[int(row["epoch"]), float(row["rho"]), row["run"]].append(row)
    across_runs = defaultdict(list)
    for (epoch, rho, run), rows_at_state in groups.items():
        assert len(rows_at_state) == 8 and {int(row["group"]) for row in rows_at_state} == set(range(8))
        across_runs[epoch, rho].append({key: mean(float(row[key]) for row in rows_at_state) for key in keys})
    summary = []
    for (epoch, rho), per_run in sorted(across_runs.items()):
        assert len(per_run) == 6
        record = {"epoch": epoch, "probe_rho": rho, "checkpoints": len(per_run), "groups_per_checkpoint": 8}
        for key in keys:
            values = [r[key] for r in per_run]
            record.update({key + "_min": min(values), key + "_median": median(values), key + "_max": max(values)})
        summary.append(record)
    with (TABLES / "fixed_checkpoint_sweep.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    fig, axes = plt.subplots(2, 2, figsize=(8.3, 6.2))
    panels = ((axes[0, 0], "correction_norm", "A. Correction norm"),
              (axes[0, 1], "correction_ratio", "B. Correction / probe gradient"),
              (axes[1, 0], "taylor_residual", "C. Relative Taylor residual"))
    loss_ax = axes[1, 1]
    for epoch, color in [(1, "#275985"), (50, "#bd493e")]:
        subset = [r for r in summary if r["epoch"] == epoch]
        rho = [r["probe_rho"] for r in subset]
        for ax, key, title in panels:
            ax.plot(rho, [r[key + "_median"] for r in subset], "o-", color=color, label=f"Epoch {epoch}")
            ax.fill_between(rho, [r[key + "_min"] for r in subset], [r[key + "_max"] for r in subset],
                            color=color, alpha=.12)
            ax.set_title(title, loc="left", fontsize=10)
        loss_ax.plot(rho, [r["criterion_increase_median"] for r in subset], "o-", color=color,
                     label=f"Epoch {epoch}: observed")
        loss_ax.plot(rho, [r["first_order_prediction_median"] for r in subset], "--", color=color,
                     label=f"Epoch {epoch}: first-order")
    first = [r for r in summary if r["epoch"] == 1]
    rho = [r["probe_rho"] for r in first[:4]]
    axes[0, 0].plot(rho, [first[0]["correction_norm_median"] * (r / rho[0]) ** 2 for r in rho],
                    color=".35", linestyle=":", label="Quadratic reference")
    loss_ax.set_title("D. Increase in regularized criterion", loc="left", fontsize=10)
    for ax in axes.flat:
        ax.axvline(.05, color=".6", linewidth=.8, linestyle=":")
        ax.set(xscale="log", yscale="log", xlabel="Probe radius")
    axes[0, 0].legend(fontsize=8)
    loss_ax.legend(fontsize=8)
    export(fig, "fixed_checkpoint_sweep")


def main():
    stats = read(RAW / "report" / "paired_statistics.json")
    protocol = read(RAW / "protocol.json")
    evidence = read(RAW / "checksums.json")
    assert stats["complete"] and stats["expected_seeds"] == list(SEEDS) and stats["rho"] == 0.05
    assert protocol["workflow"] == "paired50" and protocol["config"]["epochs"] == 50
    FIGURES.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    for path in [p for p in sorted((RAW / "report").iterdir()) if p.suffix in (".csv", ".json")] + [
        RAW / name for name in ("protocol.json", "selection.json", "data.json", "events.jsonl")
    ]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == evidence[path.relative_to(RAW).as_posix()]
        shutil.copy2(path, TABLES / path.name)

    paired = rows("paired_seeds.csv")
    epochs = rows("epochs.csv")
    diagnostics = rows("aggregate_diagnostics.csv")
    geometry = rows("geometry.csv")
    contrast = stats["contrasts"]["test_cr_minus_sam_pp"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .18, "pdf.fonttype": 42})

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
    for row in paired:
        sam, cr = (float(row[f"test_{method}_error_pct"]) for method in METHODS)
        axes[0].plot([0, 1], [sam, cr], "o-", label="Seed " + row["seed"], linewidth=1.6)
    axes[0].set(xticks=[0, 1], xticklabels=["SAM", "CR-SAM"], ylabel="Final test error (%)")
    axes[0].legend(fontsize=8)
    mean = contrast["mean"]
    axes[1].axvline(0, color=".5", linewidth=1)
    axes[1].scatter([float(row["test_cr_minus_sam_pp"]) for row in paired], [3, 2, 1], color="#275985")
    axes[1].errorbar(mean, 0, xerr=[[mean - contrast["ci95_low"]], [contrast["ci95_high"] - mean]],
                     fmt="o", color="#bd493e", capsize=4)
    axes[1].set(yticks=[0, 1, 2, 3], yticklabels=["Mean (95% CI)", "Seed 3", "Seed 2", "Seed 1"],
                xlabel="CR-SAM minus SAM (percentage points)", ylim=(-.5, 3.5))
    export(fig, "paired_test")

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.0))
    for method, (label, color) in METHODS.items():
        for seed, style in zip(SEEDS, ("-", "--", ":")):
            run = sorted((r for r in epochs if r["method"] == method and int(r["seed"]) == seed),
                         key=lambda r: int(r["epoch"]))
            for ax, key in zip(axes, ("validation_error_pct", "train_eval_loss")):
                ax.plot([int(r["epoch"]) for r in run], [float(r[key]) for r in run],
                        color=color, linestyle=style, label=f"{label}, seed {seed}")
    axes[0].set(ylabel="Validation error (%)", xlim=(20, 50), ylim=(3.6, 12))
    axes[1].set(ylabel="Training evaluation loss", yscale="log")
    axes[0].legend(fontsize=7, ncol=2)
    for ax in axes:
        ax.set_xlabel("Epoch")
    export(fig, "learning")

    fig, axes = plt.subplots(1, 3, figsize=(8.7, 2.9))
    for method, (label, color) in METHODS.items():
        for seed, style in zip(SEEDS, ("-", "--", ":")):
            run = sorted((r for r in diagnostics if r["method"] == method and int(r["seed"]) == seed),
                         key=lambda r: int(r["epoch"]))
            axes[0].plot([int(r["epoch"]) for r in run], [float(r["raw_cosine"]) for r in run],
                         color=color, linestyle=style, label=f"{label}, seed {seed}")
        endpoints = sorted((r for r in geometry if r["method"] == method and r["epoch"] == "50"),
                           key=lambda r: int(r["seed"]))
        offset = -.17 if method == "sam" else .17
        for ax, key in zip(axes[1:], ("sharpness_lower_bound", "largest_algebraic")):
            ax.bar([seed + offset for seed in SEEDS], [float(r[key]) for r in endpoints],
                   width=.32, color=color, label=label)
    axes[0].set(xlabel="Epoch", ylabel="Raw direction cosine")
    axes[0].legend(fontsize=6, loc="lower left")
    axes[1].set(ylabel="Sharpness lower bound")
    axes[1].legend(fontsize=8)
    axes[2].set(ylabel="Largest Ritz estimate")
    for ax in axes[1:]:
        ax.set(xlabel="Seed", xticks=SEEDS)
        ax.yaxis.set_major_locator(MaxNLocator(5))
    export(fig, "diagnostics")
    fixed_checkpoint_sweep(rows("local_diagnostics.csv"))


if __name__ == "__main__":
    main()
