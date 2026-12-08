# Example data

Small example inputs and datasets for users of this repository, so the pipeline can be
tried without generating everything first. This directory is to be populated; keep
files small (a few MB each).

Generated datasets, trained networks and optimization runs do not go here: they go to
the `data` and `results` paths named in `config.ini` (see the main README).

## Contents

| folder | content |
|---|---|
| `surrogate_working_points_100/` | Layout-free showers from the surrogate: 8 cases (gamma and proton, 0.7 and 7 PeV, zenith 15 and 35 degrees), 100 showers each, given as particle counts in 30 rings of 100 m around the shower axis. See the README in the folder. |
| `layouts/` | Three example detector layouts from SWGOLO as CSV: the A1 reference array, six rings, and `Layout_1000`. |

The same shower set with 1,000,000 showers per case (9.4 GB) is too large for this repository; it will be
published on Zenodo and linked here.
