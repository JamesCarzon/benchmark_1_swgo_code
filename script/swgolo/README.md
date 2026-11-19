# SWGOLO NN pipeline

Adapted from SWGOLO `script_version/` (commit `35bc793`). The physics, network and
training code are unchanged; only I/O was changed:

- `functions.py` (now `src/swgolo/functions.py`) reads the fit tables named in `config.ini`
  instead of a hard-coded directory, and takes `n_events`/`n_validation` from it.
- Every script writes its stdout to `<log>/swgolo/<script>.log` and its stderr (warnings,
  errors, tracebacks) to `<err>/swgolo/<script>.err`.
- Outputs go to `<data>/swgolo/` (datasets) and `<results>/swgolo/<set_name>/` (model,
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
  least 2 × TankRadius apart (`src/swgolo/layouts.py`). The layouts come from a separate
  random stream, so the shower draws are identical to the rings dataset with the same
  seed; only the unit positions differ. Output goes to `<data>/swgolo/<name>/`, with
  `example_layouts.png`.
- `optimization.py --no_finetune` (or the environment variable `SWGOLO_FINETUNE=0`)
  keeps the network fixed during optimization, skipping the fine-tuning every 5 steps.
- `compare_networks.py` evaluates several networks on the same showers over a set of
  test layouts (see below).

## Running

```sh
PYTHON=~/miniconda3/envs/46_929/bin/python ../../experiments/scripts/run_swgolo.sh            # all stages
PYTHON=... RUN_NAME=myrun LAYOUT=<layout.txt> OPT_CALLS=5 ../../experiments/scripts/run_swgolo.sh optimize
PYTHON=... OPT_CALLS=10 ../../experiments/scripts/run_swgolo_two_layouts.sh  # baseline: rings and Layout_1000
PYTHON=... SET_NAME=swgolo_cl_disk LAYOUTS=disk DATA_NAME=disk \
  ../../experiments/scripts/run_swgolo.sh data train eval                   # network trained on random layouts
```

Stages, in order:

| Stage | Script | Reads | Writes |
|---|---|---|---|
| `data` | `inputs_labels.py` | fit tables | `inputs.pt`, `labels.pt`, `inputs_val.pt`, `labels_val.pt` |
| `train` | `training.py` | datasets | `<set_name>.pth`, `training_loss.png` |
| `eval` | `reco_true_plotsv2.py` | model | `true_reco_<set_name>.pt`, energy/core/theta/phi plots |
| `optimize` | `optimization.py` | model, initial layout | checkpoint, layouts, utility history and plots |
| (compare) | `compare_networks.py` | models | per-layout comparison figure and JSON in `<results>/swgolo/compare/<name>/` |
| (report) | `report.py` | model, runs, initial layouts | one-row-per-run summary figure and metrics JSON in `<results>/swgolo/report/<name>/` |

`report.py` (run by `experiments/scripts/report_swgolo.sh`) compares each run's start
(red) and final (green) layout on the same simulated showers: layout, distance from
centre, pointing and energy error vs energy for gammas the array sees, and the score
during optimization. It can be run while an optimization is still going.

`compare_networks.py --models swgolo_cl swgolo_cl_disk` simulates the same showers on
each test layout (default: the rings, `Layout_1000`, the baseline runs' final layouts and
three held-out random disk layouts) and plots pointing and energy error vs energy for
each network. Simulation and metric helpers shared by both scripts live in
`src/swgolo/evaluate.py`.

To run a script by hand, put `src/` on `PYTHONPATH`:

```sh
PYTHONPATH=src python script/swgolo/optimization.py --model_path <model.pth>
```

At the default sizes, `data` takes about 20 min on 16 processes (`n_workers`; about 43 ms
per shower per process). Datasets are reproducible from `seed`.
