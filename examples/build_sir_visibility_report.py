"""Compare completed immediate and delayed-visibility SIR reference ensembles."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from pixel_sis.observations import RegionalObservations


def main():
    parser = argparse.ArgumentParser()
    for name in ["data", "baseline", "reference", "screen", "out"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--initial-screen", type=Path)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    obs = RegionalObservations.load(a.data)
    weights = np.zeros(len(obs.values))
    for t in range(len(obs.times)):
        mice = np.unique(obs.mouse_index[obs.time_index == t])
        for mouse in mice:
            mask = (obs.time_index == t) & (obs.mouse_index == mouse)
            weights[mask] = 1 / (len(obs.times) * len(mice) * mask.sum())
    metrics = []
    for name, directory in [("Immediate", a.baseline), ("Visibility", a.reference)]:
        with np.load(directory / "ensemble.npz") as f:
            samples = 6e6 * f["density_samples"][:, obs.time_index, obs.group]
            if np.min(f["population"] - f["count_mean"] - f["removed_mean"]) < -1e-7:
                raise ValueError("Invalid SIR state conservation")
            row = dict(name=name, source=str(directory), paths=len(samples))
            if "visibility_rate" in f:
                if np.min(f["count_mean"] - f["visible_mean"]) < -1e-7:
                    raise ValueError("Visible cells exceed infected cells")
                row["visibility_rate"] = float(f["visibility_rate"])
                row["intrinsic_maturation_timescale_months"] = 1 / row["visibility_rate"]
                row["visible_total_means"] = f["visible_total_conditional_means"].mean(0).tolist()
            row["infected_total_means"] = f["total_samples"].mean(0).tolist()
            row["removed_total_means"] = f["removed_total_samples"].mean(0).tolist()
        prediction = samples.mean(0)
        for kind, w in [("area", obs.weights), ("regions", weights)]:
            norm = float(w @ obs.values**2)
            rms = float(np.sqrt(w @ (prediction - obs.values) ** 2 / norm))
            gradient = w * (prediction - obs.values) / (norm * rms)
            row[kind + "_rms"] = rms
            row[kind + "_mc_se"] = float(np.std(samples @ gradient, ddof=1) / np.sqrt(len(samples)))
        metrics.append(row)
    if "visibility_rate" not in metrics[1]:
        raise ValueError("The reference must use a visibility readout")
    fitted = json.loads((a.screen / "summary.json").read_text())
    provenance = {}
    sources = [("baseline", a.baseline), ("screen", a.screen), ("reference", a.reference)]
    if a.initial_screen is not None:
        sources.append(("initial_screen", a.initial_screen))
    for name, folder in sources:
        provenance[name] = {}
        for filename in ["configuration.json", "summary.json", "starts.json"]:
            path = folder / filename
            if path.exists():
                provenance[name][filename] = json.loads(path.read_text())
    (a.out / "metrics.json").write_text(
        json.dumps(dict(cases=metrics, provenance=provenance), indent=2)
    )
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("plot_sir_diagnostics.py")),
            "--data",
            str(a.data),
            "--baseline",
            str(a.baseline / "ensemble.npz"),
            "--revised",
            str(a.reference / "ensemble.npz"),
            "--out",
            str(a.out),
            "--baseline-label",
            "Immediate",
            "--revised-label",
            "Visibility",
        ],
        check=True,
    )
    table = [
        r"\begin{tabular}{lrrr}\toprule Readout & Area RMS & Equal-region RMS & Paths\\\midrule"
    ]
    for row in metrics:
        table.append(
            f"{row['name']} & {row['area_rms']:.4f} & {row['regions_rms']:.4f} & {row['paths']}\\\\"
        )
    table.append(r"\bottomrule\end{tabular}")
    (a.out / "results.tex").write_text("\n".join(table))
    parameters = fitted["parameters"]
    names = [
        r"\beta_T",
        r"\beta_L",
        r"\gamma_O",
        "q_G",
        "q_D",
        r"\gamma_G",
        r"\gamma_D",
        r"\chi_{BLA}",
        r"\gamma_{BLA}",
        r"\chi_{SNc}",
        r"\gamma_{SNc}",
    ]
    parameter_table = [r"\begin{tabular}{lr}\toprule Parameter & Value\\\midrule"]
    for name, value in zip(names, parameters):
        parameter_table.append(f"${name}$ & {value:.8g}\\\\")
    parameter_table.append(r"\bottomrule\end{tabular}")
    (a.out / "parameters.tex").write_text("\n".join(parameter_table))
    nu = fitted["visibility_rate"]
    (a.out / "numbers.tex").write_text(
        f"The selected maturation rate is $\\nu={nu:.6g}$/month, with intrinsic timescale "
        f"$1/\\nu={1 / nu:.4g}$ months. This is the waiting-time mean in the absence of removal, "
        "not the mean time observed among cells that survive to become visible. "
        f"The fitted expected initial burden is {fitted['initial_total']:.6g} cells, "
        f"with projected fraction {fitted['projection_fraction']:.6g}. "
        f"Area-score Monte Carlo SE is {metrics[1]['area_mc_se']:.5f}; "
        f"equal-region-score SE is {metrics[1]['regions_mc_se']:.5f}.\n"
    )
    print(json.dumps(dict(cases=metrics), indent=2))


if __name__ == "__main__":
    main()
