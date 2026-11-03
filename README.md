# swgo_dsbo

End-to-end optimization of the SWGO array layout with
[dsbo](https://github.com/tobiaskortus/dsbo), following Dorigo et al.,
*Toward the End-To-End Optimization of the SWGO Array Layout* (arXiv:2310.01857).

The problem setup, parameterization and figures of merit are written up in the
companion paper repository, `swgo_dsbo_paper` (Appendix B maps each component to dsbo).
See [CHECKLIST.md](CHECKLIST.md) for the implementation plan.

## Setup

```sh
git clone --recurse-submodules git@github.com:JamesCarzon/swgo_dsbo.git
cd swgo_dsbo
python -m pip install -e external/dsbo
```

If you cloned without `--recurse-submodules`, run `git submodule update --init`.

## External data (SWGOLO)

The shower-model parameter tables and benchmark layouts are read in place from a
local SWGOLO checkout. They are not copied into this repo. Point `SWGOLO_ROOT` at it:

```sh
export SWGOLO_ROOT=../../repos/SWGOLO   # default location in the workspace
```

Files used: `Fit_Photon_10_pars.txt`, `Fit_Proton_2_pars.txt`,
`Layouts/Layout_101..113.txt`, `Thisp_Parameters/`, `initial_layout.txt`.

## Layout (planned)

```
external/dsbo/   dsbo, git submodule
swgo/physics/    pure-torch shower, detector, likelihood, inference, utility code
swgo/modules/    dsbo Module wrappers
configs/         run configurations (convergence_36, site_pampa_61, full_330, benchmarks)
scripts/         run_optimization.py, evaluate_benchmarks.py
tests/
```
