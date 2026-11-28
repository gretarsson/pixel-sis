"""Plot completed direction screens; no new fitting or simulation."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pixel_sis.observations import RegionalObservations


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--screen", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((a.screen / "summary.json").read_text())
    config = json.loads((a.screen / "configuration.json").read_text())
    obs = RegionalObservations.load(a.data)
    predictions = []
    for name in ["retrograde", "bidirectional"]:
        with np.load(a.screen / (name + ".npz")) as f:
            predictions.append(6e6 * f["density"])
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 2.8))
    grid = summary["grid"]
    axes[0].plot(
        [r["forward_fraction"] for r in grid],
        [r["relative_rms"] for r in grid],
        "o-",
        color="0.25",
        ms=3,
        lw=1,
    )
    axes[0].set(title="Fixed rates", xlabel="Forward fraction", ylabel="Normalized RMSE")
    axes[0].set_xticks([0, 0.5, 1])
    selections = []
    for ax, label in zip(axes[1:], ["iPL", "iCOAp"]):
        region = obs.labels == label
        groups, counts = np.unique(obs.group[region], return_counts=True)
        group = groups[np.argmax(counts)]
        selected = region & (obs.group == group)
        ax.scatter(
            obs.times[obs.time_index[selected]],
            obs.values[selected],
            s=13,
            color="0.65",
            alpha=0.7,
            linewidths=0,
            label="Mice",
        )
        ax.plot(obs.times, predictions[0][:, group], color="#2878a0", lw=1.6, label="Retrograde")
        ax.plot(
            obs.times,
            predictions[1][:, group],
            color="#cc6c36",
            lw=1.5,
            ls="--",
            label="Refitted mixture",
        )
        ax.set(title=label[1:], xlabel="Month", ylabel="Profiles/mm²", ylim=(0, None))
        ax.set_xticks([0, 3, 6, 9])
        selections.append(
            dict(
                label=label,
                group=int(group),
                plotted_records=int(selected.sum()),
                other_support_records=int(region.sum() - selected.sum()),
            )
        )
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.69, 1.01),
        ncol=3,
        frameon=False,
        fontsize=8,
        handlelength=2,
    )
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.20, top=0.78, wspace=0.53)
    fig.savefig(a.out / "direction.png", dpi=220)
    plt.close(fig)
    metadata = dict(
        configuration=config,
        baseline_summary=json.loads((Path(config["baseline"]) / "summary.json").read_text()),
        results=summary,
        figure_selection=selections,
        figure_scope="ODE search aid, not a new full-reference CTMC validation. Left: fixed-rate equal-region objective. Right: refitted trajectories on each region's most frequent anatomical support; grey points are individual mouse records. The two model curves overlap because the fitted forward fraction is zero. All records enter the objective.",
        interpretation="A single local search returned to the retrograde boundary after adjusting both spreading rates. This does not rule out other optima or models with different susceptibility/removal fields, initial conditions or observation rules.",
    )
    (a.out / "direction_audit.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        json.dumps(dict(figure=str(a.out / "direction.png"), selected_windows=selections), indent=2)
    )


if __name__ == "__main__":
    main()
