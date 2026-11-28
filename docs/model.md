# Reference model

The reference has 448,962 modeled voxels and 39,476,440 estimated neurons.
`I_i` is a count from 0 to `N_i`, rather than a binary state for the entire voxel.
Uniform contact rules within each reference voxel allow the underlying assumed
cell process to be simulated exactly as a count CTMC.

## Tracer contacts

Let `W = U V` be the prepared, source-row voxel projection matrix, `N` the fixed
reference populations and `D = diag(N)`. The forward normalization is

$$c=\frac{\sum_j N_j\sum_i W_{ji}}{\sum_j N_j}
=24.381317861482305.$$

The reference uses

$$Q=D^{-1}(W/c)^T D.$$

This reverses the assumed cell-level contacts. For unequal populations, simply
transposing the voxel matrix would describe a different process. Source strengths
are retained; `Q` is not normalized to sum to one in every row. The implementation
samples through sparse factors and never constructs the full voxel-by-voxel matrix.

The supplied factors come from an inferred Allen tracer-based connectivity model.
Left-hemisphere sources use the historical mirrored-source construction. Neither
source interpolation nor this symmetry assumption establishes individual synapses.

## Local contacts

For center distance `d_ji`,

$$L_{ji}=\frac{N_i\exp[-d_{ji}^2/(2\sigma^2)]\,1(d_{ji}\leq600\,\mu m)}
{\sum_kN_k\exp[-d_{jk}^2/(2\sigma^2)]\,1(d_{jk}\leq600\,\mu m)},
\quad\sigma=200\,\mu m.$$

The zero-distance term is included. Contacts are conditioned on the modeled brain
domain. Source normalization is a retained assumption, not a measurement of local
connection strength. At high occupancy the simulator switches to an equivalent
susceptible-target proposal to avoid wasted attempts; the generator is unchanged.

## Population and initial condition

The population prior uses registered neuronal MERFISH detections from a reference
animal, a factor-20 section-sampling correction, and source-normalized Gaussian
smoothing with sigma 200 µm. Integer populations conserve the estimated total and
have a floor of one on the model domain. They are not a census of the pathology mice.

The fixed initial condition contains 1,000 affected cells in a Gaussian focus in
right caudoputamen (sigma 150 µm, cutoff 300 µm). The exact focus is provisional;
registered injection coordinates are not known. The loader reads the original
initial vector rather than reconstructing or moving it.

The historical center-versus-edge coordinate convention in population preparation
still needs a dedicated registration audit. This release preserves the frozen
prepared arrays; no coordinate shift is silently introduced during cleanup.

## Simulation and limitations

The default dynamics are SIS. Selecting `dynamics="sir"` gives

$$ (S_i,I_i,R_i)\longrightarrow(S_i-1,I_i+1,R_i)
\quad\text{at rate}\quad
\frac{S_i}{N_i}\sum_j(\beta_TQ_{ji}+\beta_LL_{ji})I_j,$$

$$ (S_i,I_i,R_i)\longrightarrow(S_i,I_i-1,R_i+1)
\quad\text{at rate}\quad\gamma I_i.$$

By default `R_i=0` and `S_i=N_i-I_i(0)`. `N_i` is the original population and
`S_i+I_i+R_i=N_i` throughout. Removal is irreversible and does not change contact
normalization or tissue volume. Death and permanent resistance are alternative
interpretations of `R`, not separately estimated states. The observation map
uses only `I`; `R` is assumed no longer detectable by the pathology measurement.

Both variants use the same exact count-process kernel. SIR output adds removed
voxel means and Monte Carlo SEs, and per-path totals for removed and susceptible
cells. By default `count_mean`, `density_samples` and `total_samples` refer to
infected cells only. The optional visibility readout below changes only the
meaning of `density_samples`. Finite-state master-equation tests cover both the explicit
local-contact sampler and the geometric local sampler.

Independent realizations use seed `seed_base + 100003*r`. Time is in months in the
mouse experiments. A simulation reaching its attempt limit raises without returning
an incomplete trajectory. Reported Monte Carlo standard errors quantify numerical
uncertainty in ensemble means, not biological uncertainty between animals.

Exact simulation of the specified count model does not imply that the inferred
contacts, homogeneous rates, compartment mechanism, or observation mapping are biologically
exact. Current fits capture only some broad propagation patterns.

## Explicit diagnostic extensions

The Python ensemble API accepts `initial_probabilities=p`, giving independent
`Binomial(N_i,p_i)` initial counts on each realization. The expected initial
total is `sum(N*p)`; the realized total varies. Initial draws use PCG64 with
`SeedSequence([seed_base, replicate_index, 731901])`, independently of the event
generator's stream. Omitting this option retains the original fixed counts.

Optional `susceptibility=chi` and `clearance_multiplier=m` define fixed,
nonnegative voxel fields. Infection hazards are multiplied by the target's
`chi_i`; removal hazards become `gamma*m_i*I_i`. Removal uses an event tree weighted
by `m_i*I_i`. Infection uses rejection with `max(chi)`, or a prepared sampler:
`model = pixel_sis.model.with_susceptibility(model, chi)`. In the latter case,
omit the `susceptibility` argument to avoid applying it twice. This sampler
reweights target contacts and retains their resulting source strengths; it does
not normalize the model's rates away. Both samplers give the same exact count
CTMC. The original contact normalization is unchanged. These fields are explicit
model changes, not numerical corrections to a homogeneous process.

For SIR, `initial_removed_probabilities=pR` together with
`initial_probabilities=pI` defines independent multinomial S/I/R counts in each
voxel with probabilities `(1-pI-pR, pI, pR)`. This preserves the infected marginal
`Binomial(N_i,pI_i)` while allowing pre-existing resistance. It requires
`pI+pR <= 1`. Contacts, tissue volume and denominators retain the original `N`.
Outputs distinguish initially resistant counts, total removed counts and newly
removed counts. Initial resistance is not evidence of pre-experimental death.

For SIR, `visibility_rate=nu` tests an additional observation hypothesis. All
initial and newly infected cells enter `I` without a visible cell-body inclusion.
They become visible at rate `nu` while remaining infected. Let `M_i` be the
visible subset of `I_i`. Its maturation rate is `nu*(I_i-M_i)` and its removal
rate is `gamma_i*M_i`. Hidden and visible infected cells have identical
transmission and removal rates. `M(0)=0`; removed cells still give zero signal.
The deterministic search equations add

$$\dot M_i=\nu(I_i-M_i)-\gamma_iM_i,$$

and use `M`, rather than `I`, in the observation map. This is one shared
exponential maturation assumption, not a fitted arbitrary time shift.

The reference simulator integrates visibility out exactly conditional on each
SIR path. Between infected-count changes, its conditional mean `m_i` evolves as
`dm_i/dt = nu*(I_i-m_i)`. An infection leaves `m_i` unchanged; a removal
multiplies it by `(I_i-1)/I_i`, using the pre-removal count. Since visibility
does not affect SIR event rates, no extra event draws are needed. At fixed
parameters and seeds, SIR paths remain unchanged. Independent finite-state tests explicitly simulate
the hidden/visible transitions through their full generator and check these means.

With this option, `density_samples` contains projected conditional visibility
means for each SIR path. `visible_mean`, `visible_mc_se`, and
`visible_total_conditional_means` store the corresponding voxel estimates and
per-path totals. These are not visible-count distribution draws. Their Monte
Carlo SE measures uncertainty in the estimated mean, not the variance between
animals. `count_mean` and `total_samples` still describe all infected cells.

The [SIR diagnostic report](sir_report/sir_fit_report.pdf) tests a tracer-defined
initial distribution and fields built from independent MERFISH composition.
Every cell in a voxel still has the same rates in that experiment. It is not a
simulation with individually labeled neuronal types. Both the original weighted
error and an equal-region sensitivity score are reported.
Later experiments add bilateral BLA/SNc rate overrides and, separately, initial
resistance in those regions. They were selected after examining fit residuals;
their improvement is exploratory and does not independently validate the mechanism.
