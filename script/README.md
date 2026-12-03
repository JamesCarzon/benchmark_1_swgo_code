# SWGOLO NN pipeline

Adapted from SWGOLO `script_version/` (commit `35bc793`). The network and training
code are unchanged. The shower simulator is not: `GenerateShowers` and its helpers were
replaced by `functions.simulate_showers`, built on Federico Nardi's `SWGOShowerSurrogate`
(SWGOLO `feature/benchmark_v2` @ `0c7dca7`, vendored as `src/swgo_surrogate.py` and
`src/core_region.py`, with its tests in `tests/`). Compared with `35bc793`:

- Showers are simulated in batches (one call per layout) instead of one at a time.
- Zenith angles reach 65° (uniform in cos θ) instead of 15°; `NormalizeLabels` scales
  θ by 65°.
- Counts are Poisson around the surrogate's expected counts instead of 5% Gaussian
  smearing, and arrival times follow the surrogate's timing model. A unit that sees
  nothing gets time 0 in the network input, as before.
- A unit is one tank of radius `unit_radius_m` (default 1.91 m) instead of the 19-tank
  cluster (8.28 m); this also sets the minimum spacing.
- Shower cores fall uniformly in the union of 2 km disks around the units
  (`core_region.sample_union_disks`) instead of a fixed ±1 km (training) or ±3 km
  (optimization) square. The optimizer's "seen" term divides by that region's area.
- Training showers: gamma and proton 1:1, energy log-uniform in 0.1-10 PeV. The
  optimizer and its fine-tuning keep SWGOLO's E^-2.7 spectrum and, as upstream did in
  practice, a 1:1 gamma:proton mix (upstream's `hg_dist`, 1e-4 gammas, was computed but
  never used).
- Poisson counts carry no gradient, so `optimization.py` uses a straight-through
  estimator: counts and times keep their sampled values but are differentiated as their
  expectations with respect to the unit positions.
- Datasets and networks made with the earlier simulator (output `subdir = swgolo`) do
  not match this one; new outputs go to `subdir = benchmark_v2`.

`script/generate_dataset.py` is the surrogate's own stand-alone dataset generator (any
layout as a CSV, `.npz` output); it reads the fit tables from `config.ini`.

The I/O changes from upstream:

- `functions.py` (now `src/functions.py`) reads the fit tables named in `config.ini`
  instead of a hard-coded directory, and takes `n_events`/`n_validation` from it.
- Every script writes its stdout to `<log>/<subdir>/<script>.log` and its stderr (warnings,
  errors, tracebacks) to `<err>/<subdir>/<script>.err`.
- Outputs go to `<data>/<subdir>/` (datasets) and `<results>/<subdir>/<set_name>/` (model,
  plots, `checkpoint.pth`, `layouts/Layout_<step>.txt`, `utility_<set_name>.txt`), never
  to the working directory.
- `optimization.py` takes `--run_name` (output folder; default: the model name) and
  `--initial_layout` (default: `initial_layout` in `config.ini`, the ring layout), and
  takes `n_batch` and `steps_per_call` from `config.ini`. When resuming from a
  checkpoint it continues from the last saved layout. Upstream reloads the initial
  layout on every call, so each call restarted the positions while keeping the
  optimizer state.
- Progress messages in `inputs_labels.py` report correct percentages for any sample size.

Additions (upstream behaviour stays the default):

- `inputs_labels.py --layouts disk --name <name>` gives every shower its own random
  layout: 90 units uniform in a disk of radius `random_layout_radius` (config.ini), at
  least 2 × TankRadius apart (`src/layouts.py`). The layouts come from a separate
  random stream, so the shower draws are identical to the rings dataset with the same
  seed; only the unit positions differ. Output goes to `<data>/<subdir>/<name>/`, with
  `example_layouts.png`.
- `optimization.py --no_finetune` (or the environment variable `SWGOLO_FINETUNE=0`)
  keeps the network fixed during optimization, skipping the fine-tuning every 5 steps.
- `optimization.py --seed S` seeds the shower draws with S + step at every step, so
  runs with the same seed see the same shower parameters at each step. It also saves the
  three score parts per step to `utility_parts_<run>.txt` (seen, energy, direction).
- `training.py --arch deepsets` trains a deep-sets network (`src/models.py`)
  instead of the fully connected one: a small network applied to every unit, pooled
  over units (mean and max), then a second small network, with SWGOLO's output heads.
  It ignores unit order and takes any number of units (75k parameters, against 452k).
  `models.load_model` recognizes either architecture from the saved weights, so
  the other scripts need no flag.
- `compare_networks.py` evaluates several networks on the same showers over a set of
  test layouts (see below).
- `report.py --suite PREFIX --nets ... --starts ...` judges a grid of runs on held-out
  test showers (see below).

## Running

`experiments/scripts/run_swgolo.sh` is the only runner; its header lists every stage and
option. Examples (`R=../../experiments/scripts/run_swgolo.sh`, with `PYTHON` set):

```sh
$R                                                   # SWGOLO as is: data train eval optimize report
STARTS="rings l1000" $R optimize report              # baseline: optimize from two starts
SET_NAME=swgolo_cl_disk LAYOUTS=disk DATA_NAME=disk $R data train eval   # random-layout network
SET_NAME=swgolo_ds_disk ARCH=deepsets DATA_NAME=disk $R train eval       # deep sets, same data
NETS="swgolo_cl swgolo_cl_disk swgolo_ds_disk" STARTS="rings hex2km l1000" RUN_PREFIX=suite \
  SWGOLO_FINETUNE=0 OPT_SEED=0 $R optimize report    # network suite (below)
```

`optimize` runs every network in `NETS` from every start in `STARTS`, in parallel, as runs
`[<RUN_PREFIX>_]<net>_<start>`. Starts are names from `layouts.START_LAYOUTS`
(`rings`: centralized, the training rings within 1 km; `hex2km`: uniform, a hexagonal grid
filling a 2 km disk; `l1000`: irregular, SWGOLO's clustered `Layout_1000`) or files.

Stages:

| Stage | Script | Reads | Writes |
|---|---|---|---|
| `data` | `inputs_labels.py` | fit tables | `inputs.pt`, `labels.pt`, `inputs_val.pt`, `labels_val.pt` |
| `train` | `training.py` | datasets | `<set_name>.pth`, `training_loss.png` |
| `eval` | `reco_true_plotsv2.py` | model | `true_reco_<set_name>.pt`, energy/core/theta/phi plots |
| `optimize` | `optimization.py` | model, initial layout | checkpoint, layouts, utility history and plots |
| `report` | `report.py` | models, runs, starting layouts | summary figure and metrics JSON in `<results>/<subdir>/report/<name>/` |
| `compare` | `compare_networks.py` | models, runs | per-layout comparison figure and JSON in `<results>/<subdir>/compare/<name>/` |

Without `RUN_PREFIX`, `report.py` compares each run's start
(red) and final (green) layout on the same simulated showers: layout, distance from
centre, pointing and energy error vs energy for gammas the array sees, and the score
during optimization. It can be run while an optimization is still going.

With `RUN_PREFIX` (suite mode), `report.py --suite` judges every run on one held-out set
of 20k test showers from the optimizer's own mix (energy ~ E^-2.7, cores within 2 km of a unit;
seed 7·10^8, used by nothing else). For each run, the start and final layouts are
reconstructed with that run's network, which is held fixed during the run. The
optimizer's score (seen + energy + direction/100) is then computed on the test showers,
with a paired bootstrap interval for the change. The "seen" part depends only on the
layout, so it is the same for every network at the same start. One row per start:
layouts, score per step, score change on test showers by part, and pointing and energy
error vs energy (open: start, filled: final).

`compare_networks.py --models swgolo_cl swgolo_cl_disk` simulates the same showers on
each test layout (default: the rings, `Layout_1000`, the baseline runs' final layouts and
three held-out random disk layouts) and plots pointing and energy error vs energy for
each network. Simulation and metric helpers shared by both scripts live in
`src/evaluate.py`.

To run a script by hand, put `src/` on `PYTHONPATH`:

```sh
PYTHONPATH=src python script/optimization.py --model_path <model.pth>
```

The surrogate's tests (formulas against 80 C++ reference values, gradients, timing,
core sampling):

```sh
PYTHONPATH=src python tests/demo_and_tests.py
PYTHONPATH=src python tests/test_core_region.py
```

With the batched simulator, `data` takes seconds at the default sizes for the ring
layouts (a 2,500-shower test took 0.12 s on 4 processes); `--layouts disk` simulates one
shower per call and is slower. Datasets are reproducible from `seed`.
