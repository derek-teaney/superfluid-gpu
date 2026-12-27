# SuperPions Simulation

This repository contains the C/C++ source code for the Model G Simulation

## Dependencies

To build and run this simulation, you will need the following installed on your system:
* **CMake** 
* **PETSc**
* **HDF5**
* **FFTW3**

## Standard Build Instructions (Local Machine)

If you are building this project on a standard local machine or laptop with the dependencies installed, you can use the standard CMake workflow:

```bash
# 1. Create a build directory
mkdir build
cd build

# 2. Configure the project
cmake -DCMAKE_BUILD_TYPE=Release ..

# 3. Compile the code
make
```

## Building on Perlmutter

You need to setup the perlmuttter environment
```bash
source platforms/perlmutter/setupprlm.sh
```
More detailed instructions are in Perlmutter.md

## Building on other machines

See `platforms/PORTING.md` for how to set up the dependencies on a new cluster
(bwUniCluster 3.0 example in `platforms/bwuni3/`).

## Output datasets

One HDF5 file per event (`<outputfiletag>_<event>.h5`). Each dataset is an
extendible table: one row per readout, columns as in "row". Conventions:

- Frames:
  - **fixed** means the stored components, with H along φ₀. The stored charges
    are ρ = (A₁, A₂, A₃, V₁, V₂, V₃): contracting with n = e₀ gives
    A = (0, ρ₀, ρ₁, ρ₂) and V = (0, ρ₃, ρ₄, ρ₅).
  - **magnetisation** means rotated with the direction n of the volume average
    of φ.
  - **local** means rotated with n(x) = φ(x)/|φ(x)| at every site:
    A_a = ρ_ab n_b, V_a = ρ̃_ab n_b.
- 3D spectra use f(k) = N⁻³ Σ_x e^{-ikx} f(x) and the radial bins of
  `fields_bin_edges` (exact shells, then 20 per decade). They come in two
  normalisations:
  - **mean per mode**: Σ_shell weight·|f(k)|², divided by the mode count of the
    shell and by the number of components summed;
  - **sum over the shell**: Σ_shell weight·(…) with no division by the mode
    count.
- Walls: averages over the two other directions, then N_x⁻¹ Σ_x e^{ikx}. The
  `_k` datasets store (Re, Im) in the last index.

| Dataset | Frame | Row | Normalisation, notes | Written when |
|---|---|---|---|---|
| `timeout` | — | 1 | time t | every `saveFrequency` |
| `phi` | fixed | NObs = 4 + 3 + 3 + 1 | volume averages of φ_a, A_i, V_i, φ² | every `saveFrequency` |
| `energy` | — | 1 | ideal-sector energy Σ_x | with `compute_energy` |
| `n0moments` | local | 4 | ⟨n₀^p⟩, p = 1..4 | with `measure_nmoments` |
| `n0hist` | local | `n0_histogram_bins` | probability density of n₀ on [−1, 1] | with `n0_histogram_bins` > 0 |
| `n0relation` | local | 2 | ⟨n₀A²⟩/χ², ⟨n₀(∇n)²⟩ | with `measure_n0relation` |
| `wallx_k`, `wally_k`, `wallz_k` | fixed | NObs × (N/2+1) × 2 | wall transforms of φ_a, A_i, V_i, φ² | every `saveFrequency` |
| `wallx_k_rotated` (y, z) | magnetisation | 14 × (N/2+1) × 2 | σ, π_b, A_a, V_a, φ² | every `saveFrequency` |
| `wallx_phase_k` (y, z) | local | 14 × (N/2+1) × 2 | the same with n(x) | every `saveFrequency` |
| `wallx`, `wally`, `wallz` | fixed | NObs × N | **created, never filled** | — |
| `wallx_phase`, `wally_phase`, `wallz_phase` | local | 14 × N | **created, never filled** | — |
| `fields_Pphi` | fixed | nb | mean per mode of \|φ_a(k)\|², summed over a and divided by 4 | every `saveFrequencyFields` |
| `fields_PAA` | local | nb | mean per mode of \|A_a(k)\|², divided by 4 | every `saveFrequencyFields` |
| `fields_ReC` | fixed × local | nb | mean per mode of Re[φ_a(k) A_a(k)*], divided by 4 | every `saveFrequencyFields` |
| `fields_PVV` | local | nb | mean per mode of \|V_a(k)\|², divided by 4 | with `vector_spectra` |
| `fixed_Pphi0` | fixed | nb | mean per mode of \|φ₀(k)\|² (along H) | with `fixed_frame_spectra` |
| `fixed_PphiT` | fixed | nb | mean per mode of \|φ_i(k)\|², i = 1..3, divided by 3 | with `fixed_frame_spectra` |
| `fixed_PA` | fixed | nb | mean per mode of \|A_i(k)\|² (stored ρ₀ᵢ), divided by 3 | with `fixed_frame_spectra` |
| `fixed_PV` | fixed | nb | mean per mode of \|V_i(k)\|² (stored isovector charges), divided by 3 | with `fixed_frame_spectra` |
| `fixed_ReAV` | fixed | nb | mean per mode of Re[A_i(k) V_i(k)*], like index, divided by 3 | with `fixed_frame_spectra` |
| `fields_time` | — | 1 | time of the field spectra | every `saveFrequencyFields` |
| `fields_bin_edges`, `fields_kbins`, `fields_Nshell` | — | nb+1, nb, nb | edges, mean \|k\|, mode count (written once) | first field spectrum |
| `coarsen_Pphi`, `coarsen_PAA`, `coarsen_ReC`, `coarsen_PVV` | as `fields_*` | nb | the same, for the coarsened field | each coarsening readout |
| `coarsen_time`, `coarsen_step`, `coarsen_tstart` | — | 1 | diffusion time τ, τ/dt, start time | each coarsening readout |
| `coarsen_bin_edges`, `coarsen_kbins`, `coarsen_Nshell` | — | as `fields_*` | written once | first coarsening readout |
| `topcharge_Sk` | — | own bins (width 2π/L) | mean per mode of \|q(k)\|² of the topological charge density | every `saveFrequencyTopcharge` |
| `topcharge_kbins`, `topcharge_Nshell` | — | own bins | written once | first readout |
| `topcharge_zeromode` | — | 2 | q(k = 0), (Re, Im) | every `saveFrequencyTopcharge` |
| `kick_N` | fixed | 2 × nb | sum over the shell of \|η(k)\|² divided by N⁶, axial and vector (η = initial charge / `charge_amplitude`) | every `saveFrequencyKick` |
| `kick_X` | fixed | 4 × nb | sum over the shell of Re[ρ(k) η(k)*] divided by N⁶: ρ_A·η_A, ρ_V·η_V, ρ_A·η_V, ρ_V·η_A | every `saveFrequencyKick` |
| `kick_XT0` | local | 2 × nb | sum over the shell, twist T[n] of the unit field against η (A, V) | with `kick_twist` |
| `kick_XT` | — | 2 Nflow × nb | the same for each flow length | with `kick_twist` and `kick_flow_l2` |
| `kick_Z`, `kick_l2` | — | Nflow | ⟨u·u⟩ of the flowed unit field; flow lengths | with `kick_flow_l2` |
| `kick_time`, `kick_eps`, `kick_kbins`, `kick_Nshell` | — | 1, 1, nb, nb | time; kick amplitude; bins (written once) | every `saveFrequencyKick` |

nb is the number of radial bins of `fields_bin_edges` (29 at N = 64, 52 at
N = 900). Attribute `code_commit` holds the git version of the run.
