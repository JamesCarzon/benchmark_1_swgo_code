# swgo_dsbo

End-to-end optimization of the SWGO array layout with
[dsbo](https://github.com/tobiaskortus/dsbo).

## Reference setup

**The question.** When a very energetic particle from space hits the top of the
atmosphere, it sets off a *shower*: a cascade of millions of smaller particles that rains
down on the ground. SWGO is a field of detectors that catches some of these particles
and works out what started the shower. We want to know **where to put the detectors**
so that they learn as much as possible about each shower.

The pipeline (network, training, utilities and optimizer) is adapted from the SWGOLO
code (SWGOLO `script_version/`, commit `35bc793`) and lives in `src/` and `script/`.
Showers come from Federico Nardi's shower surrogate (SWGOLO branch
`feature/benchmark_v2`, commit `0c7dca7`, `src/swgo_surrogate.py`): a differentiable
PyTorch translation of `swgolo199SA.cpp`. Its formulas, validation and known differences
from the C++ are in [docs/model_notes.md](docs/model_notes.md). The figures below are
from Dorigo et al., [arXiv:2310.01857](https://arxiv.org/abs/2310.01857), unless they
say otherwise.

### 1. The shape of the data on the ground

![Particles from one proton shower and one gamma shower, seen from above](docs/figures/footprint_100TeV.jpg)

Each dot is one particle from a single shower landing on the ground, seen from above.
Left: a shower started by a **proton** (an ordinary cosmic ray). Right: a shower started
by a **gamma ray** (light). The gamma shower is tidier and has almost no muons (green).
That difference is how the array tells the two apart.

### 2. How many particles land, and how far out

![Number of particles vs distance from the shower centre, for 20 energies](docs/figures/lateral_fit_gamma_em.png)

Each small panel is one shower energy, from low (top left) to high (bottom right). The
curve shows how many particles land per square metre at each distance from the centre
of the shower. Lots land near the middle and very few land far away. Bigger showers make
more particles everywhere. The black points come from detailed simulations. The red
line is the simple recipe our code uses instead, with numbers stored in
`Fit_Photon_10_pars.txt` and `Fit_Proton_2_pars.txt`. Showers come in tilted by up
to 65° (uniform in cos θ); the panels show the near-vertical group. Each unit counts a
random (Poisson) number of particles around the curve's expected value, plus a small
background, and records their average arrival time.

### 3. What the array looks like from the sky

![A single detector unit made of 19 tanks](docs/figures/macro_units.png)

A detector *unit* is a water tank or a cluster of tanks. Dorigo et al. used the
19-tank cluster (bottom left), about 17 m across. We now use a single tank of radius
1.91 m (SWGO's A1 tank, the surrogate's default), set by `unit_radius_m` in `config.ini`.

![The two 90-unit layouts, seen from above](docs/figures/arrays_from_above.png)

*Drawn from our own layout files.* There are **90 units**. Each red dot is one unit. Units
may not sit closer than 2 × `unit_radius_m`. The blue box is where pretend showers landed
in the earlier simulations; now shower centres land anywhere within 2 km of some unit,
so the landing region follows the layout. Left: the tidy rings the computer learns on. Right: the spread-out layout
the optimizer starts from (`Layout_1000.txt`).

### 4. Guessing what happened

For every shower, each unit records how many particles it caught and when they arrived.
A **guesser** (a neural network) reads those 90 recordings and guesses:

- where the centre of the shower hit the ground,
- how much energy it had,
- which direction it came from,
- whether it was a gamma ray or a proton.

We teach the guesser on hundreds of thousands of pretend showers whose answers we know.

### 5. How we score an array design

We drop a batch of pretend showers on the array, let the guesser work, and add up three
scores. Higher is better.

| Score | The question it asks | How it is counted |
|---|---|---|
| **Seen** | How many showers did the array notice? | A shower counts as *seen* when at least 3 units each catch 5 or more particles. Seen = √(number of showers seen), adjusted for the area of the region the pretend showers landed in. |
| **Energy** | How close is the energy guess? | Each seen shower adds 1 ÷ (energy miss² + a small number). A near-perfect guess adds a lot; a bad guess adds almost nothing. |
| **Direction** | How close is the direction guess? | The same, using how far off the tilt guess is. |

**Total score = Seen + Energy + Direction ÷ 100.**

"Seen" is counted softly (a shower can be 80% seen), so the computer can tell which way
to move each unit to raise the score.

### 6. Improving the design

The optimizer repeats a simple loop:

1. Drop 500 pretend showers on the current layout and compute the total score.
2. Work out, for every unit, which way to slide it to raise the score, and slide it a
   little.
3. Push apart any units that end up too close.
4. Every 5 rounds, let the guesser practise on the new layout.

### 7. What the results look like

![The same 36-unit array at five moments during optimization, from three starts](docs/figures/layout_evolution_36.png)

Each row is one run from a different starting layout, shown at five moments from left
(start) to right (end). Red dots are the units. The light dots are the centres of
showers the array noticed. The units spread out to catch more showers.

![Final layouts and how much better they measure showers](docs/figures/results_330_three_utilities.png)

One row per run. From left to right:

1. where the units ended up;
2. how far each unit is from the centre of the array;
3. how far off the direction guesses are, at each energy;
4. how far off the energy guesses are, at each energy.

In the last three panels, red is the **starting** layout and blue is the **final**
layout. Lower is better in the two right-hand panels, and the final layout wins at
every energy. Our own report will follow this format.

The companion paper repository, `benchmark_1_swgo_paper`, still describes the Dorigo et al.
version of the problem.

See [CHECKLIST.md](CHECKLIST.md) for the work plan, which moves simulation,
training, optimization and surrogates onto GPUs.

## Setup

```sh
git clone --recurse-submodules git@github.com:JamesCarzon/benchmark_1_swgo_code.git
cd benchmark_1_swgo_code
python -m pip install -e external/dsbo
cp config.ini.example config.ini
```

If you cloned without `--recurse-submodules`, run `git submodule update --init`.
The SWGOLO pipeline needs Python 3.10+, PyTorch, NumPy, Matplotlib and Pandas.

## Configuration

All paths and run sizes come from `config.ini` at the repo root. It is git-ignored;
`config.ini.example` is the committed template. Set `SWGO_DSBO_CONFIG` to use a
different file. By default everything lives in the workspace `experiments/` directory:

| Key | Default | Contents |
|---|---|---|
| `assets` | `experiments/assets` | read-only inputs: shower-parameterization tables and layouts (see its README) |
| `data` | `experiments/data` | generated datasets |
| `results` | `experiments/results` | models, checkpoints, layouts, plots |
| `log` | `experiments/log` | stdout of every run (`<script>.log`) |
| `err` | `experiments/err` | stderr of every run: warnings, errors, tracebacks (`<script>.err`) |

Code in this repo reads only its own files and these directories, never `repos/`.

## Running the SWGOLO pipeline

```sh
PYTHON=/path/to/python ../../experiments/scripts/run_swgolo.sh [data|train|eval|optimize|report|compare ...]
```

With no stages, it runs data, train, eval, optimize and report. See
[script/README.md](script/README.md) for what each stage reads and writes.

## Repository layout

```
config.ini.example   template for config.ini (git-ignored)
external/dsbo/       dsbo, git submodule; imported directly
external/aido/       AIDO (Schmidt et al.), git submodule; for reference and comparison
data/                example inputs and datasets for users of the public repo
src/                 pipeline modules: config loader, simulator, network, utilities;
                     (planned) dsbo pieces: parameter space, modules, workflow, problem
script/              pipeline entry points
script/dsbo/         (planned) scripts that run the problem with dsbo
```

Scripts put `src/` on `PYTHONPATH`, so the modules in `src/` (`config`, `functions`, ...)
import by name.
