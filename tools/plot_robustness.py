"""Publication assets from audited held-out comparisons."""
from pathlib import Path
from datetime import datetime
import argparse
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


def save(fig, out, stem):
    fig.tight_layout()
    for suffix in ["png", "pdf"]:
        path = out / f"{stem}.{suffix}"
        if path.exists():
            backup = out / "_work/backup" / f"{stem}.{datetime.now():%Y%m%d-%H%M%S%f}.{suffix}"
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, backup)
        fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    a = p.parse_args()
    out = a.runs / "analysis"
    data = pd.read_csv(out / "episode_detail.csv")
    effects = pd.read_csv(out / "paired_effects.csv")
    mock = json.loads((out / "verification.json").read_text(encoding="utf-8"))["mock"]
    tag = " [OFFLINE MOCK]" if mock else ""
    for stem, conditions, labels in [
        ("strong_rules", ["RBASE", "RSAFE", "RSEARCH", "MULTI"], ["Base rule", "Protected rule", "Forecast search", "Multi-role"]),
        ("budget_controls", ["SINGLE1", "SINGLE5", "MULTI"], ["Single: 1 stage", "Single: 5 stages", "Multi: 5 stages"])]:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
        for ax, scenario in zip(axes, ["S1", "S2", "S3"]):
            part = data[data.scenario == scenario]
            for i, condition in enumerate(conditions):
                values = part[part.condition == condition].sort_values("seed").loss.to_numpy()
                ax.bar(i, values.mean(), color=["#8b94a2", "#47a0a8", "#c5904c", "#597bb2"][i], alpha=.75,
                       yerr=values.std(ddof=1) if len(values) > 1 else 0, capsize=4)
                ax.scatter(i + np.linspace(-.12, .12, len(values)), values, color="#222222", s=14, zorder=3)
            ax.set_title(scenario + " parameter variants")
            ax.set_xticks(range(len(labels)), labels, rotation=22, ha="right", fontsize=9)
            ax.set_ylim(0, 1)
            ax.grid(axis="y", alpha=.2)
            ax.set_axisbelow(True)
        axes[0].set_ylabel("Composite loss (lower is better)")
        fig.suptitle(stem.replace("_", " ") + ": mean, sample SD and all variants" + tag)
        save(fig, out, "fig_" + stem)
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1), sharey=True)
    masks = ["NO_REPAIR", "NO_ROAD", "NO_TRAPPED", "NO_BACKUP"]
    labels = ["Repair countdown", "Road state", "Trapped counts", "Backup countdown"]
    for ax, scenario in zip(axes, ["S1", "S2", "S3"]):
        part = effects[(effects.experiment == "information") & (effects.scenario == scenario)].set_index("second")
        for i, condition in enumerate(masks):
            row = part.loc[condition]
            values = json.loads(row.deltas)
            ax.scatter(values, i + np.linspace(-.1, .1, len(values)), color="#999999", s=14, alpha=.65)
            ax.hlines(i, row.ci_low, row.ci_high, color="#346b9c", linewidth=2)
            ax.scatter([row.mean_delta], [i], color="#346b9c", s=32, zorder=4)
        ax.axvline(0, linestyle="--", color="#555555", linewidth=1)
        ax.set_yticks(range(4), labels)
        ax.set_title(scenario + " parameter variants")
        ax.set_xlabel("Loss: omitted shared field minus full sharing")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis="x", labelsize=9)
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle("Shared-field ablations: paired mean and descriptive 95% interval" + tag)
    save(fig, out, "fig_information_ablations")
    print("Saved three figure sets as PNG and vector PDF.")


if __name__ == "__main__":
    main()
