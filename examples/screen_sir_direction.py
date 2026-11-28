"""Compare retrograde SIR with a global forward-contact fraction.

Uses the existing population-weighted ODE search basis. All initial counts,
susceptibility/removal fields and the immediate 6-um readout remain fixed.
The original fine-reference fits are not overwritten.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from screen_sir_rates import integrate_sir

from pixel_sis.observations import RegionalObservations


def aggregate_forward(U, V, N, labels, susceptibility, normalizer):
    """Return target-row arrivals after population-weighted source aggregation."""
    n = labels.max() + 1
    G = sparse.csr_matrix((np.ones(len(N)), (np.arange(len(N)), labels)), shape=(len(N), n))
    population = np.asarray(G.T @ N).ravel()
    H = (G.T @ U.multiply(N[:, None])).multiply((1 / (population * normalizer))[:, None])
    T = V.multiply(susceptibility[None, :]) @ G
    return np.asarray((T.T @ H.T).toarray(), order="C")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--basis", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-evaluations", type=int, default=0)
    a = p.parse_args()
    if a.max_evaluations < 0:
        p.error("max-evaluations must be nonnegative")
    if (a.out / "summary.json").exists():
        p.error("Use a new output directory; completed screens are not overwritten")
    a.out.mkdir(parents=True, exist_ok=True)
    begun = time.perf_counter()
    obs = RegionalObservations.load(a.data)
    w = np.zeros(len(obs.values))
    for t in range(len(obs.times)):
        mice = np.unique(obs.mouse_index[obs.time_index == t])
        for mouse in mice:
            k = (obs.time_index == t) & (obs.mouse_index == mouse)
            w[k] = 1 / (len(obs.times) * len(mice) * k.sum())
    norm = w @ obs.values**2
    old_norm = obs.weights @ obs.values**2
    source = json.loads((a.baseline / "summary.json").read_text())
    if source.get("visibility_rate") is not None or len(source["parameters"]) != 11:
        p.error("This screen requires the immediate-readout eleven-parameter regional fit")
    parameters = np.array(source["parameters"])
    bt, bl, go, qg, qd, gg, gd = parameters[:7]
    with np.load(a.basis / "basis.npz") as f:
        QT, LT, N, fields, labels = [
            f[k] for k in ["tracer", "local", "population", "fields", "labels"]
        ]
    with np.load(a.baseline / "surrogate.npz") as f:
        fine_initial = f["initial_fine_mean"]
        fine_masks = f["fine_region_masks"]
    masks = np.array([np.bincount(labels, weights=m, minlength=len(N)) > 0 for m in fine_masks])
    for fine, coarse in zip(fine_masks, masks):
        np.testing.assert_array_equal(coarse[labels], fine)
    QR = np.einsum("c,cij->ij", [1, qg, qd], QT)
    KL = np.einsum("c,cij->ij", [1, qg, qd], LT)
    gamma = np.array([go, gg, gd]) @ fields
    for mask, (chi, removal) in zip(masks, parameters[7:11].reshape(2, 2)):
        QR[mask] = chi * QT[:, mask].sum(0)
        KL[mask] = chi * LT[:, mask].sum(0)
        gamma[mask] = removal
    del QT, LT
    fine_population = np.load(a.data / "merfish_population.npy")
    np.testing.assert_array_equal(N, np.bincount(labels, weights=fine_population))
    with np.load(a.data / "merfish_cell_composition.npz") as f:
        fractions, names, ids = f["fractions"].astype(float), f["names"], f["class_ids"]
        np.testing.assert_array_equal(f["reference_population"], fine_population)
    fractions /= fractions.sum(axis=1, keepdims=True)
    glut = np.array([str(name).endswith(" Glut") for name in names])
    ds = np.isin(ids, [20, 21])
    fine_fields = np.stack(
        [fractions[:, ~(glut | ds)].sum(1), fractions[:, glut].sum(1), fractions[:, ds].sum(1)]
    )
    fine_fields /= fine_fields.sum(0)
    fine_chi = np.array([1, qg, qd]) @ fine_fields
    for mask, (chi, _) in zip(fine_masks, parameters[7:11].reshape(2, 2)):
        fine_chi[mask] = chi
    del fractions, fine_fields
    U = sparse.load_npz(a.data / "raw_source_factors.npz").astype(float)
    V = sparse.load_npz(a.data / "raw_target_factors.npz").astype(float)
    normalizer = float(
        fine_population @ (U @ (V @ np.ones(len(fine_population)))) / fine_population.sum()
    )
    QF = aggregate_forward(U, V, fine_population, labels, fine_chi, normalizer)
    del U, V
    O = sparse.load_npz(a.basis / "observation.npz")
    initial = np.bincount(labels, weights=fine_initial, minlength=len(N))
    history = []

    def predict(total, local, fraction, rtol=2e-5, save=None):
        K = total * ((1 - fraction) * QR + fraction * QF) + local * KL
        I, R, nfev = integrate_sir(lambda x: K @ x, N, initial, obs.times, gamma, rtol=rtol)
        density = (O @ I.T).T
        pred = 6 * obs.predictions(density)
        row = dict(
            beta_T=float(total),
            beta_L=float(local),
            forward_fraction=float(fraction),
            relative_rms=float(np.sqrt(w @ (pred - obs.values) ** 2 / norm)),
            original_area_rms=float(np.sqrt(obs.weights @ (pred - obs.values) ** 2 / old_norm)),
            ode_evaluations=nfev,
            elapsed_seconds=time.perf_counter() - begun,
        )
        if save is not None:
            np.savez_compressed(
                save,
                counts=I,
                removed=R,
                density=density,
                population=N,
                times=obs.times,
                initial_fine_mean=fine_initial,
                fine_region_masks=fine_masks,
            )
        return row

    config = dict(
        basis=str(a.basis),
        baseline=str(a.baseline),
        normalizer=normalizer,
        fixed="Initial distribution, susceptibility and removal fields, observation windows, 6-um immediate I readout, R invisible",
        tracer="Q(a) = (1-a) D^-1 W^T D/c + a W/c; no source-wise renormalization",
        objective="Equal time, mouse and regional record weights; original area-proxy score also reported",
        fractions=[0, 0.01, 0.03, 0.1, 0.3, 1],
        max_evaluations_per_search=a.max_evaluations,
        search_design="One retrograde-only continuation and one bidirectional continuation from best fixed-rate grid point, minimum initial forward fraction 0.03",
        full_reference_validated=False,
    )
    (a.out / "configuration.json").write_text(json.dumps(config, indent=2))
    grid = []
    for fraction in config["fractions"]:
        row = predict(bt, bl, fraction, rtol=2e-8)
        grid.append(row)
        print("Direction grid", json.dumps(row), flush=True)
    (a.out / "grid.json").write_text(json.dumps(grid, indent=2))
    completed = []
    for bidirectional in [False, True] if a.max_evaluations else []:
        fraction = (
            max(0.03, min(grid, key=lambda r: r["relative_rms"])["forward_fraction"])
            if bidirectional
            else 0
        )
        start = np.r_[np.log([bt, bl]), fraction] if bidirectional else np.log([bt, bl])
        simplex = np.tile(start, (len(start) + 1, 1))
        for k in range(len(start)):
            simplex[k + 1, k] += -0.05 if k == 2 and fraction > 0.9 else (0.05 if k == 2 else 0.2)

        def objective(x):
            row = predict(*np.exp(x[:2]), x[2] if bidirectional else 0)
            history.append(dict(bidirectional=bidirectional, **row))
            return row["relative_rms"] ** 2

        result = minimize(
            objective,
            start,
            method="Nelder-Mead",
            bounds=[(np.log(1e-5), np.log(30))] * 2 + ([(0, 1)] if bidirectional else []),
            options=dict(
                maxfev=a.max_evaluations, initial_simplex=simplex, xatol=0.002, fatol=1e-8
            ),
        )
        row = predict(
            *np.exp(result.x[:2]),
            result.x[2] if bidirectional else 0,
            rtol=2e-8,
            save=a.out / ("bidirectional.npz" if bidirectional else "retrograde.npz"),
        )
        row.update(
            bidirectional=bidirectional,
            optimizer_success=bool(result.success),
            evaluations=int(result.nfev),
        )
        completed.append(row)
        (a.out / "searches.json").write_text(json.dumps(completed, indent=2))
        (a.out / "trace.json").write_text(json.dumps(history, indent=2))
        print("Completed search", json.dumps(row), flush=True)
    (a.out / "summary.json").write_text(
        json.dumps(dict(grid=grid, searches=completed, full_reference_validated=False), indent=2)
    )


if __name__ == "__main__":
    main()
