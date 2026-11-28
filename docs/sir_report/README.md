# SIR fitting and diagnostic extensions

This is an exploratory, in-sample comparison. Regional-rate extensions now reproduce a rise and fall in amygdala and substantia nigra pathology, with remaining timing and amplitude errors. `R` contributes no pathology signal. The reference remains the 100-µm CTMC; coarse ODE models are search aids only.

Use the prepared reference directory described in `docs/data.md`. Data and historical output folders are not included in the public repository. Python dependencies are pinned in `pyproject.toml`. Run one numerical thread:

```sh
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1
```

The completed run folders are recorded in `metrics.json`. Reproduction scripts:

- `examples/run_sir_fits.py`: original three-start uniform SIR fit. The mixed family completed; the remaining tracer-only search was stopped when the research question changed. Do not report an unfinished tracer-only fit.
- `examples/diagnose_sir.py`: residuals, readout capacity, descriptive amplitude diagnostics and initial tracer arrivals.
- `examples/screen_sir_rates.py`: broad uniform-rate ODE screen.
- `examples/screen_sir_turnover.py`: separate low/high-turnover searches.
- `examples/screen_sir_initial_state.py`: fit initial burden and a tracer-defined projected fraction jointly with the uniform rates.
- `examples/check_sir_initial_state.py`: fresh full-reference CTMC check, with explicitly independent binomial initial counts.
- `examples/screen_sir_composition.py`: anatomical ODE screen for composition-dependent voxel rates. `--weighting regions` changes the loss; it does not change the mouse data. `--starts-from` records continued initialization explicitly.
- `examples/check_sir_composition.py`: fresh CTMC check using exact event thinning. `--start 2` selects the third finite-budget candidate; omitting it selects the screen's best candidate.
- `examples/diagnose_sir_regional_rates.py`: fit bilateral BLA/SNc rate overrides to the two right-sided trajectories only; report whole-brain error separately.
- `examples/fit_sir_regional_extension.py`: jointly fit the seven composition parameters and four regional overrides against the whole cohort. `--at-risk` adds two initially eligible fractions, while preserving the earlier infected marginal.
- `examples/build_sir_report.py`: assemble figures and scores from completed ensembles only.
- `examples/decompose_sir_error.py`: exact weighted SSE decomposition into scatter among observations in the same window/time and mismatch with their weighted mean. This changes no data or objective.
- `examples/screen_sir_seed_position.py`: cover the interior of right CP with 24 geometry-selected candidate locations plus the original source, at fixed rates and initial burden. Infeasible initial probabilities are rejected.

For the runs documented here, use these output names and options:

```sh
python examples/screen_sir_rates.py --data tracer_sis/data \
  --out outputs/sir_broad_rates_positive_20261127 --iterations 50
python examples/screen_sir_turnover.py --data tracer_sis/data \
  --out outputs/sir_turnover_screen_20261127
python examples/screen_sir_initial_state.py --data tracer_sis/data \
  --out outputs/sir_initial_screen_20261127 --iterations 40
python examples/check_sir_initial_state.py --data tracer_sis/data \
  --screen outputs/sir_initial_screen_20261127 \
  --out outputs/sir_initial_reference_20261127 --runs 64
python examples/screen_sir_composition.py --data tracer_sis/data \
  --initial-source outputs/sir_initial_screen_20261127/surrogate.npz \
  --out outputs/sir_composition_screen_20261127 --max-evaluations 220
python examples/check_sir_composition.py --data tracer_sis/data \
  --screen outputs/sir_composition_screen_20261127 --start 2 \
  --initial-source outputs/sir_initial_screen_20261127/surrogate.npz \
  --out outputs/sir_composition_reference_start2_20261127 --runs 64
python examples/screen_sir_composition.py --data tracer_sis/data \
  --initial-source outputs/sir_initial_screen_20261127/surrogate.npz \
  --basis-source outputs/sir_composition_screen_20261127 \
  --starts-from outputs/sir_composition_screen_20261127/starts.json \
  --weighting regions --out outputs/sir_composition_regions_20261127 \
  --max-evaluations 500
python examples/check_sir_composition.py --data tracer_sis/data \
  --screen outputs/sir_composition_regions_20261127 \
  --initial-source outputs/sir_initial_screen_20261127/surrogate.npz \
  --out outputs/sir_composition_regions_reference_20261127 --runs 128
python examples/diagnose_sir_regional_rates.py --data tracer_sis/data \
  --basis outputs/sir_composition_screen_20261127 \
  --baseline outputs/sir_composition_regions_20261127 \
  --out outputs/sir_regional_diagnostic_20261127 --iterations 35
python examples/fit_sir_regional_extension.py --data tracer_sis/data \
  --basis outputs/sir_composition_screen_20261127 \
  --baseline outputs/sir_composition_regions_20261127 \
  --diagnostic outputs/sir_regional_diagnostic_20261127 \
  --out outputs/sir_regional_joint_20261127 --max-evaluations 700
python examples/check_sir_composition.py --data tracer_sis/data \
  --screen outputs/sir_regional_joint_20261127 \
  --initial-source outputs/sir_initial_screen_20261127/surrogate.npz \
  --regional-source outputs/sir_regional_joint_20261127 \
  --prepare-susceptibility \
  --out outputs/sir_regional_joint_reference_20261127 --runs 64
python examples/fit_sir_regional_extension.py --data tracer_sis/data \
  --basis outputs/sir_composition_screen_20261127 \
  --baseline outputs/sir_composition_regions_20261127 \
  --diagnostic outputs/sir_regional_diagnostic_20261127 \
  --continue-from outputs/sir_regional_joint_20261127 --at-risk \
  --out outputs/sir_regional_atrisk_20261127 --max-evaluations 900
python examples/check_sir_composition.py --data tracer_sis/data \
  --screen outputs/sir_regional_atrisk_20261127 \
  --initial-source outputs/sir_initial_screen_20261127/surrogate.npz \
  --regional-source outputs/sir_regional_atrisk_20261127 \
  --prepare-susceptibility \
  --out outputs/sir_regional_atrisk_reference_20261127 --runs 64
python examples/screen_sir_composition.py --data tracer_sis/data \
  --initial-source outputs/sir_initial_screen_20261127/surrogate.npz \
  --out outputs/sir_seed_basis_200um_20261127 --cp-width-um 200 --prepare-only
python examples/screen_sir_seed_position.py --data tracer_sis/data \
  --basis outputs/sir_seed_basis_200um_20261127 \
  --rates-source outputs/sir_regional_joint_20261127 \
  --initial-source outputs/sir_initial_screen_20261127 \
  --out outputs/sir_seed_positions_20261127 --candidates 24
python examples/fit_sir_regional_extension.py --data tracer_sis/data \
  --basis outputs/sir_seed_basis_200um_20261127 \
  --baseline outputs/sir_composition_regions_20261127 \
  --diagnostic outputs/sir_regional_diagnostic_20261127 \
  --continue-from outputs/sir_regional_joint_20261127 \
  --fit-initial outputs/sir_seed_positions_20261127 \
  --out outputs/sir_seed_joint_initial_20261127 --max-evaluations 400
python examples/fit_sir_regional_extension.py --data tracer_sis/data \
  --basis outputs/sir_seed_basis_200um_20261127 \
  --baseline outputs/sir_composition_regions_20261127 \
  --diagnostic outputs/sir_regional_diagnostic_20261127 \
  --continue-from outputs/sir_regional_joint_20261127 \
  --fit-initial outputs/sir_initial_screen_20261127 \
  --out outputs/sir_original_seed_joint_initial_20261127 --max-evaluations 400
python examples/check_sir_composition.py --data tracer_sis/data \
  --screen outputs/sir_seed_joint_initial_20261127 \
  --initial-source outputs/sir_seed_joint_initial_20261127/surrogate.npz \
  --regional-source outputs/sir_seed_joint_initial_20261127 \
  --prepare-susceptibility \
  --out outputs/sir_seed_joint_initial_reference_20261127 --runs 64
python examples/build_sir_report.py --data tracer_sis/data \
  --outputs outputs --report docs/sir_report
tectonic -o docs/sir_report docs/sir_report/sir_fit_report.tex
```

The coarse screens read precomputed population-weighted operators from the existing research dataset. They are not standalone Allen-data downloaders. The composition basis is rebuilt from the frozen voxel tracer factors, geometry, independent composition prior and local normalizers when absent. Do not substitute different inputs under the same cache/output path.

The initial-condition fit and composition fits are provisional, finite searches; most ended at their evaluation budgets. No global optimum, uniquely identified biological rates, held-out biological validation, or successful reconstruction of the actual section-sampling operator is claimed.

The regional extensions were chosen after inspecting residuals. The joint rate
fit used three stated starts with 700 evaluations each; initial resistance used
three stated starts with 900 evaluations each. All six stopped at their budgets.
The initial-resistance fit keeps the infected marginal fixed and draws a joint
multinomial S/I/R state. Its initial R means pre-existing resistance; reported
new removals exclude this initial count. Model N, contact denominators and the
6-µm immediate readout stay fixed. The diagnostic that fits only BLA/SNc is not
included as a successful whole-brain fit. The eight-path initial-resistance
pilot is superseded by the 64-path check (same first eight seeds).

Prepared susceptibility sampling retains the exact generator while avoiding a
global maximum-rate envelope. Nonuniform removal now uses a weighted event tree.
For heterogeneous rates this changes seeded event paths relative to the earlier
sampler, while preserving their law. The default uniform SIS reference remains
bitwise unchanged. Validation includes 62 tests with the local reference data,
finite-state master equations, an independent ODE solver, initial-state moments
and repeat loading of the compiled composition kernel cache.

The source-location experiment keeps the seed Gaussian width at 150 µm and its
cutoff at 300 µm. Positions are chosen by deterministic farthest-point coverage
within right CP, at least 300 µm inside the boundary, plus the old provisional
position. Its ODE grid treats every CP location equally at 200 µm; other regions
remain anatomical compartments (3,117 total). The source choice is fitted to the
same cohort, not identified from registered injection data. Both subsequent
joint refinements use one local start and 400 evaluations, with no convergence
claim. They optimize the existing eleven rate parameters and the two expected
initial component counts. Their sum is at most 100,000 and each voxel's infection
probability must not exceed one. The prior initial-resistance extension is not
used here. The final comparison uses 64 full-reference paths.

`regional_provenance.json` records the new search configurations, candidate
locations, parameters and simulation summaries. The decomposition figure and
its exact numerical contributions are in `figures/decomposition/`.

The paired-channel audit matches all 18,292 fitted cell-body values back to the
original tables and compares reported positivity with neuritic area. It changes
no values and fits no additional observation model. At 0.2 months, 433 of 1,341
records have positive neuritic area, versus one with positive cell-body density.
The study uses a cell classifier for counts and a separate subcellular spot
measure for inclusion area; these outputs are not interchangeable. Neurites can
also originate in somata outside the measured region. See `channel_audit.json`.
Reproduce with:

```sh
python examples/audit_sir_pathology_channels.py --data tracer_sis/data \
  --out outputs/sir_paired_channel_audit_20261127
```

`sampling/coordinate_archive_audit.json` verifies the full supplied coordinate
archive and inventories its metadata workbook without changing either. It
records aggregate file/point totals, all JSON field names, the archive hash,
and eight deterministic point-spacing examples. Exported points are not
established cell counts, and this archive contains no measured-tissue masks
or tabular count/area reports. See `docs/observations.md` for the implications.
The script uses the existing NumPy/SciPy dependencies and standard-library XLSX
XML reading; it does not require Excel or additional workbook packages.

```sh
python examples/audit_coordinate_archive.py --archive /path/to/coordinate_archive.zip \
  --out outputs/coordinate_archive_audit.json
```

## Separate visibility experiment

`visibility/visibility_report.pdf` tests one shared maturation rate for a visible
subset of `I`. All initial affected cells are hidden, and `R` remains invisible.
This adds an observation assumption after testing the immediate model. The
reference simulator integrates the conditional visibility mean along each exact
SIR path; it does not approximate the SIR transitions or draw visible-count
distributions. See `docs/model.md` for the equations and output fields.

The initial screen uses three deterministic starts, 300 evaluations each, on
the same 3,117-compartment basis as the source-position experiment. It jointly
refits the eleven existing rate coefficients, two initial component counts,
and one visibility rate. The source position is held fixed at the earlier
selected position; initial resistance is not used. All numerical jobs use one
CPU thread. The immediate and visibility fits are finite searches with
different histories, not an equal-budget model-selection comparison.

```sh
python examples/fit_sir_regional_extension.py --data tracer_sis/data \
  --basis outputs/sir_seed_basis_200um_20261127 \
  --baseline outputs/sir_composition_regions_20261127 \
  --diagnostic outputs/sir_regional_diagnostic_20261127 \
  --continue-from outputs/sir_seed_joint_initial_20261127 \
  --fit-initial outputs/sir_seed_positions_20261127 --visibility \
  --max-evaluations 300 --out outputs/sir_visibility_screen_20261128
python examples/fit_sir_regional_extension.py --data tracer_sis/data \
  --basis outputs/sir_seed_basis_200um_20261127 \
  --baseline outputs/sir_composition_regions_20261127 \
  --diagnostic outputs/sir_regional_diagnostic_20261127 \
  --continue-from outputs/sir_visibility_screen_20261128 \
  --fit-initial outputs/sir_seed_positions_20261127 --visibility \
  --max-evaluations 600 --out outputs/sir_visibility_refined_20261128
python examples/check_sir_composition.py --data tracer_sis/data \
  --screen outputs/sir_visibility_refined_20261128 \
  --initial-source outputs/sir_visibility_refined_20261128/surrogate.npz \
  --regional-source outputs/sir_visibility_refined_20261128 \
  --prepare-susceptibility --runs 64 \
  --out outputs/sir_visibility_reference_20261128
python examples/build_sir_visibility_report.py --data tracer_sis/data \
  --baseline outputs/sir_seed_joint_initial_reference_20261127 \
  --reference outputs/sir_visibility_reference_20261128 \
  --screen outputs/sir_visibility_refined_20261128 \
  --initial-screen outputs/sir_visibility_screen_20261128 \
  --out docs/sir_report/visibility
tectonic -o docs/sir_report/visibility \
  docs/sir_report/visibility/visibility_report.tex
```

The best screen candidate receives one additional 600-evaluation continuation.
The continuation is initialized from the recorded best candidate, not a new
random initialization. No convergence or global-optimum claim is made.

All 76 local tests pass, including independent hidden/visible finite-state
generators, an independent ODE solution, preservation of seeded SIR paths, and
the original full-reference SIS regression. These verify implementation rather
than biological validity. The visibility supplement stores the completed
reference scores and the exact fit and simulation configurations.

The 64-path full-reference visibility fit scores 0.8035 under the original area
weights and 0.8237 under equal-region weights, versus 0.8077 and 0.8359 for the
immediate source-refit baseline. This is about 1.0% and 2.9% lower squared error,
respectively. It reduces some early-positive predictions and changes the PL
trajectory, but leaves major cortical discrepancies. Its fitted initial burden
is about 61,195 cells (previously 24,873), exposing the trade-off between hidden
burden and visibility. A single visibility rate is not a sufficient explanation
of the data. The plot uses completed full-reference ensembles, not screen curves.

## Sampling and count-exposure audit

The separate `sampling/sampling_report.pdf` reuses those two completed 64-path
ensembles at fixed parameters and 6-µm capture depth. It allows arbitrary
normalized nonnegative voxel weights separately for each observed window/time,
then projects the observed weighted mean onto the available voxel range. This
is an optimistic diagnostic, not a reconstructed sampling map or a new fitted
model. The formula keeps within-window/time scatter and minimizes shared-mean
SSE exactly for the estimated voxel means. Sampling extrema have Monte Carlo
error; selected-voxel SEs are not simultaneous confidence bounds.

The count-exposure audit matches all fitted density and area values to the
source tables. Their product generally does not recover an integer count.
It records decimal-rounding assumptions and an additional numerical tolerance;
neither establishes the missing number of aggregation rows. Published values
are unchanged. Original Nutil count/area tables or N2U checkpoints are needed
before using a raw-count likelihood with measured tissue exposure.

```sh
python examples/diagnose_sir_sampling.py --data tracer_sis/data \
  --ensemble outputs/sir_seed_joint_initial_reference_20261127/ensemble.npz \
  --out outputs/sir_sampling_immediate_20261128
python examples/diagnose_sir_sampling.py --data tracer_sis/data \
  --ensemble outputs/sir_visibility_reference_20261128/ensemble.npz \
  --out outputs/sir_sampling_visibility_20261128
python examples/audit_sir_count_exposure.py --data tracer_sis/data \
  --out outputs/sir_count_exposure_audit_20261128
python examples/build_sir_sampling_report.py \
  --immediate outputs/sir_sampling_immediate_20261128 \
  --visibility outputs/sir_sampling_visibility_20261128 \
  --exposure outputs/sir_count_exposure_audit_20261128 \
  --out docs/sir_report/sampling
tectonic -o docs/sir_report/sampling docs/sir_report/sampling/sampling_report.tex
```

## Tracer-direction diagnostic

The separate [direction figure](direction/direction.png) tests

$$Q(a)=(1-a)D^{-1}W^TD/c+aW/c,\qquad 0\leq a\leq1.$$

Both components use the existing forward population-weighted normalization
`c`; neither is normalized separately at each source. The target susceptibility
still multiplies these contacts. All susceptibility/removal fields, initial
counts and spatial distribution, anatomical windows and the immediate 6-µm
readout stay fixed at the source-refit baseline. `R` remains invisible.

This is a 3,117-compartment ODE screen, not a new 100-µm CTMC result. At fixed
rates, the equal-region normalized RMSE increases from 0.83470 for retrograde
contacts to 0.95110 for forward contacts. We then refit the total tracer and
local rates for a retrograde-only model and refit those two rates plus `a` for
the mixture. These are two deterministic local searches, capped at 180
evaluations each; they stop successfully after 50 and 98 evaluations. The
mixture starts at `a=0.03` and returns to `a=0`, giving essentially the same
error (0.834704) as the refitted retrograde-only model. This diagnostic finds
no useful forward contribution under the fixed fields and initial state. It
does not establish a global optimum or exclude other bidirectional models.

The right-hand panels show the fitted mean curves and individual mouse records
on each region's most frequent anatomical support. Fifty PL and 55 COAp records
are plotted; two PL records on another support are omitted from the figure,
but all 18,292 records enter the objective. The model curves overlap because
the fitted forward fraction is zero. `direction/direction_audit.json` records
the starting model, settings, grid values, both search outcomes and figure
selection. The original reference model and fits are unchanged.

```sh
python examples/screen_sir_direction.py --data tracer_sis/data \
  --basis outputs/sir_seed_basis_200um_20261127 \
  --baseline outputs/sir_seed_joint_initial_20261127 \
  --out outputs/sir_direction_refit_20261128 --max-evaluations 180
python examples/plot_sir_direction.py --data tracer_sis/data \
  --screen outputs/sir_direction_refit_20261128 \
  --out docs/sir_report/direction
```

The forward aggregation is checked against explicit pairwise contacts with
unequal populations and nonuniform susceptibility. The zero-forward screen
reproduces the saved baseline ODE objective to numerical precision.
