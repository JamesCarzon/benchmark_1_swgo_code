# Implementation checklist

A linear work plan for running the SWGOLO layout problem on dsbo and comparing the two.
Each step builds on the ones before it. The SWGOLO pipeline (`src/swgolo/`,
`script/swgolo/`) is the ground truth: its shower parameterization, utilities and
gradient choices are what dsbo must reproduce. dsbo is imported directly from
`external/dsbo`. The dsbo pieces live as modules directly in `src/`, and the scripts
that run them live in `script/dsbo/`.

1. [x] **Port SWGOLO.** Copy the script version into `src/swgolo/` and `script/swgolo/`,
       with paths from `config.ini`, logs in `experiments/log` and `experiments/err`,
       and a runner (`experiments/scripts/run_swgolo.sh`).
2. [ ] **Baseline run.** Run the SWGOLO pipeline as is from two initial layouts, and
       report it in the form of Dorigo et al. Fig. `330_3200_3utilities.png`: final
       layout, radial distribution, and pointing and energy resolution vs energy,
       initial vs final.
3. [ ] **Reproducibility.** Seeds in `config.ini` and replayable shower sets, so that
       runs can be compared at equal randomness.
4. [ ] **Batched GPU simulator.** Vectorize the SWGOLO shower simulation over showers
       and units in torch, running on CPU or GPU, and check that it matches
       `swgolo.functions` in distribution.
5. [ ] **GPU training.** Train and fine-tune the reconstruction network on GPU with the
       batched simulator, and check that its resolutions match the baseline.
6. [ ] **Design space.** Declare the 90 unit positions as a dsbo `ParameterSpace`, with
       the initial layouts as starting points.
7. [ ] **Modules.** Wrap the pipeline as dsbo `Module`s: shower generation, array
       response, NN reconstruction, utility.
8. [ ] **Workflow.** Connect the modules into one dsbo `Workflow` that returns
       `loss = -U`.
9. [ ] **Gradients.** Check the workflow's layout gradient against SWGOLO's autograd
       gradient and against finite differences.
10. [ ] **Problem and constraints.** A dsbo `Problem` with the minimum spacing and the
        optional site triangle.
11. [ ] **GPU optimization loop.** Run the layout updates with a dsbo optimizer on GPU,
        including the periodic fine-tuning of the network.
12. [ ] **GPU surrogates.** Replace the simulation and array response with a learned
        dsbo surrogate trained on GPU, and check its utility and gradient against the
        simulator.
13. [ ] **Comparison.** Run SWGOLO, dsbo, and dsbo with surrogates from the same
        starts, seeds and budget, and compare utilities, layouts and resolutions.
14. [ ] **Distributed runs.** Run on several GPUs or SLURM workers through dsbo's
        Dask backend.
