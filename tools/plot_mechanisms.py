"""Standalone scientific figures for Qoder, using audited experiment data."""
from pathlib import Path
from datetime import datetime
import argparse
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    analysis = args.runs / "analysis"
    data = pd.read_csv(analysis / "episode_detail.csv")
    mock = json.loads((analysis / "verification.json").read_text(encoding="utf-8"))["mock"]
    definitions = {
        "E1": (["I0F", "I0M", "I1F", "I1M"], ["Local / fixed", "Local / model", "Shared / fixed", "Shared / model"]),
        "E2": (["RR", "RM", "I1F", "I1M"], ["Rule / fixed", "Rule / model", "Model / fixed", "Model / model"]),
    }
    colors = ["#7a8597", "#38a7ac", "#d79744", "#4b6fa5"]
    for experiment, (codes, labels) in definitions.items():
        fig, axes = plt.subplots(1, 3, figsize=(12.4, 4), sharey=True)
        for ax, scenario in zip(axes, ["S1", "S2", "S3"]):
            part = data[data.scenario == scenario]
            for index, (code, color) in enumerate(zip(codes, colors)):
                values = part[part.condition == code].sort_values("seed").loss.to_numpy()
                ax.bar(index, values.mean(), color=color, alpha=.7, width=.65,
                       yerr=values.std(ddof=1) if len(values) > 1 else 0, capsize=4,
                       error_kw={"elinewidth": 1})
                jitter = np.linspace(-.12, .12, len(values))
                ax.scatter(index + jitter, values, color="#222222", s=14, zorder=3)
            ax.set_title(scenario)
            ax.set_xticks(range(4), labels, rotation=23, ha="right", fontsize=9)
            ax.set_ylim(0, 1)
            ax.grid(axis="y", alpha=.2)
            ax.set_axisbelow(True)
        axes[0].set_ylabel("Composite loss (lower is better)")
        fig.suptitle(f"{experiment}: mean, sample SD and all episode outcomes" + (" [OFFLINE MOCK]" if mock else ""))
        fig.tight_layout()
        for suffix in ["png", "pdf"]:
            target = analysis / f"fig_{experiment}_conditions.{suffix}"
            if target.exists():
                backup = analysis / "_work/backup" / f"{target.stem}.{datetime.now():%Y%m%d-%H%M%S%f}.{suffix}"
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, backup)
            fig.savefig(target, dpi=200, bbox_inches="tight")
        plt.close(fig)
    print("Saved E1/E2 figures, PNG and vector PDF. Error bars are sample SD, not confidence intervals.")


if __name__ == "__main__":
    main()
