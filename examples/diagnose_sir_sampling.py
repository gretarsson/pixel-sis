"""Optimistic sampling sensitivity at fixed SIR parameters and capture depth.

Every window/time may choose arbitrary normalized nonnegative voxel weights.
The resulting interval is a relaxation, not a reconstructed section mask or
an uncertainty interval. Extrema use estimated CTMC means, not exact expectations.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from pixel_sis.observations import RegionalObservations


def project_group_means(values, weights, groups, lower, upper):
    """Least SSE with one interval-constrained prediction per group."""
    y, w, g, lo, hi = map(np.asarray, (values, weights, groups, lower, upper))
    if np.any(lo > hi):
        raise ValueError("Inverted feasible interval")
    unique, inverse = np.unique(g, return_inverse=True)
    mass = np.bincount(inverse, weights=w)
    mean = np.divide(
        np.bincount(inverse, weights=w * y), mass, out=np.zeros_like(mass), where=mass > 0
    )
    first = np.unique(inverse, return_index=True)[1]
    if not (np.array_equal(lo, lo[first][inverse]) and np.array_equal(hi, hi[first][inverse])):
        raise ValueError("Each group must share one feasible interval")
    projected = np.clip(mean, lo[first], hi[first])
    scatter = w * (y - mean[inverse]) ** 2
    mismatch = w * (projected[inverse] - mean[inverse]) ** 2
    np.testing.assert_allclose(
        np.sum(scatter + mismatch), np.sum(w * (projected[inverse] - y) ** 2), atol=1e-12
    )
    return dict(
        group=unique,
        mass=mass,
        observed_mean=mean,
        projected=projected,
        record_mean=mean[inverse],
        scatter=scatter,
        mismatch=mismatch,
    )


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--ensemble", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--depth", type=float, default=6.0)
    a = parser.parse_args()
    if not np.isfinite(a.depth) or a.depth <= 0:
        parser.error("Capture depth must be finite and positive")
    a.out.mkdir(parents=True, exist_ok=True)
    obs = RegionalObservations.load(a.data)
    with np.load(a.ensemble) as f:
        visible = "visibility_rate" in f
        counts = f["visible_mean" if visible else "count_mean"]
        mcse = f["visible_mc_se" if visible else "count_mc_se"]
        times = f["times"]
        np.testing.assert_array_equal(times, obs.times)
        stored_density = f["density_samples"].mean(0)
    np.testing.assert_allclose((obs.operator @ counts.T).T, stored_density, atol=1e-18, rtol=1e-10)
    voxel_volume = 100.0**3
    scale = a.depth * 1e6 / voxel_volume
    values = scale * counts
    lower = np.zeros((len(times), obs.operator.shape[0]))
    upper = np.zeros_like(lower)
    upper_pointwise_mcse = np.zeros_like(lower)
    for g in range(obs.operator.shape[0]):
        support = obs.operator[g].indices
        if not len(support):
            raise ValueError("Empty observation support")
        np.testing.assert_allclose(obs.operator[g].data, 1 / (len(support) * voxel_volume))
        x = values[:, support]
        lower[:, g], upper[:, g] = x.min(1), x.max(1)
        selected = support[np.argmax(x, axis=1)]
        upper_pointwise_mcse[:, g] = scale * mcse[np.arange(len(times)), selected]
    prediction = a.depth * obs.predictions(stored_density)
    idx = (obs.time_index, obs.group)
    cell = obs.time_index * obs.operator.shape[0] + obs.group
    result = project_group_means(obs.values, obs.weights, cell, lower[idx], upper[idx])
    norm = float(obs.weights @ obs.values**2)
    mismatch = obs.weights * (prediction - result["record_mean"]) ** 2
    rows = []
    for label in np.unique(obs.labels):
        mask = obs.labels == label
        rows.append(
            dict(
                label=str(label),
                original_mean_mismatch=float(mismatch[mask].sum() / norm),
                optimistic_sampling_mean_mismatch=float(result["mismatch"][mask].sum() / norm),
            )
        )
    rows.sort(key=lambda r: -r["optimistic_sampling_mean_mismatch"])
    cells = []
    for k, g in enumerate(result["group"]):
        t, window = divmod(int(g), obs.operator.shape[0])
        mask = cell == g
        cells.append(
            dict(
                group=window,
                month=float(times[t]),
                labels=np.unique(obs.labels[mask]).tolist(),
                records=int(mask.sum()),
                observed_weighted_mean=float(result["observed_mean"][k]),
                model_uniform_mean=float(prediction[mask][0]),
                voxel_min=float(lower[t, window]),
                voxel_max=float(upper[t, window]),
                selected_max_voxel_pointwise_mcse=float(upper_pointwise_mcse[t, window]),
                feasible_shared_mean=float(result["projected"][k]),
            )
        )
    summary = dict(
        ensemble=str(a.ensemble),
        readout="visible subset" if visible else "all I",
        capture_depth_um=a.depth,
        voxel_um=100,
        original_rms=float(np.sqrt(obs.weights @ (prediction - obs.values) ** 2 / norm)),
        optimistic_sampling_rms=float(
            np.sqrt((result["scatter"] + result["mismatch"]).sum() / norm)
        ),
        within_group_scatter=float(result["scatter"].sum() / norm),
        original_mean_mismatch=float(mismatch.sum() / norm),
        optimistic_sampling_mean_mismatch=float(result["mismatch"].sum() / norm),
        groups_above_voxel_max=sum(c["observed_weighted_mean"] > c["voxel_max"] for c in cells),
        groups_below_voxel_min=sum(c["observed_weighted_mean"] < c["voxel_min"] for c in cells),
        total_observed_groups=len(cells),
        regional_errors=rows,
        cells=cells,
        assumptions="Fixed parameters, fixed 6-um capture depth unless explicitly overridden, and within-voxel homogeneous readout. One shared prediction per observed window/time. Arbitrary nonnegative normalized spatial weights may change across every window and time. This is more flexible than actual section geometry and is not a fitted measurement model.",
        uncertainty="Voxel extrema use estimated ensemble means. Selected-voxel MC SEs are descriptive, not simultaneous confidence bounds on the extrema. No parameter uncertainty or calibrated animal-noise model is included.",
        interpretation="This gives the optimistic SSE attainable by spatial reweighting of these estimated voxel means. Remaining mean discrepancies cannot be removed by that reweighting at these parameters and capture depth. It does not rule out different dynamics, capture geometry, detection, or sampling beyond the declared voxel model.",
    )
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.1), layout="constrained")
    plotted = []
    for ax, label in zip(axes.flat, ["iMOs", "iPL", "iBLA", "iCOAp"]):
        groups, frequencies = np.unique(obs.group[obs.labels == label], return_counts=True)
        window = int(groups[np.argmax(frequencies)])
        mask = (obs.labels == label) & (obs.group == window)
        group_prediction = a.depth * 1e6 * stored_density[:, window]
        ax.fill_between(
            times,
            lower[:, window],
            upper[:, window],
            color="#91bab5",
            alpha=0.35,
            linewidth=0,
            label="Voxel range",
        )
        ax.plot(times, group_prediction, color="#16877e", lw=1.7, label="Regional mean")
        for t, month in enumerate(times):
            selected = mask & (obs.time_index == t)
            if not selected.any():
                continue
            ax.scatter(
                month + np.linspace(-0.055, 0.055, selected.sum()),
                obs.values[selected],
                s=9,
                color=".6",
                alpha=0.65,
                linewidth=0,
            )
            ax.plot(
                month, np.average(obs.values[selected], weights=obs.weights[selected]), "ko", ms=3
            )
        ax.set(title=label[1:] + " (right)", xlabel="Months", ylim=(0, None))
        ax.spines[["top", "right"]].set_visible(False)
        plotted.append(
            dict(
                label=label,
                window=window,
                records=int(mask.sum()),
                omitted_other_support_records=int(np.sum(obs.labels == label) - mask.sum()),
            )
        )
    for ax in axes[:, 0]:
        ax.set_ylabel("Profiles / mm²")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=2, frameon=False)
    for ext in ["png", "pdf"]:
        fig.savefig(a.out / ("sampling_range." + ext), dpi=200)
    (a.out / "figure_selection.json").write_text(json.dumps(plotted, indent=2))
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k not in ["cells", "regional_errors"]}, indent=2
        )
    )
    print(json.dumps(rows[:8], indent=2))


if __name__ == "__main__":
    main()
