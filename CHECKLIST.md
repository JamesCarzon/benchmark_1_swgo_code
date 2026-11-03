# Implementation checklist

High-level tasks for running the SWGO layout problem on dsbo. Section and
appendix numbers refer to the companion paper, `swgo_dsbo_paper`.

- [ ] **Shower model.** Lateral distribution, geometry, expected signal and trigger
      probability as differentiable torch functions (Sec. 2.4, App. A.2–A.3).
- [ ] **Validation against Dorigo et al.** Check the shower model against the SWGOLO
      tables and the paper's figures.
- [ ] **Design space.** Declare the layout as a dsbo `ParameterSpace`, with array
      styles as initial guesses (Secs. 2.2–2.3).
- [ ] **Modules.** Wrap the pipeline as dsbo `Module`s: ShowerGenerator,
      ArrayResponse, Reconstruction, TestStatisticPDF, Utility (App. B).
- [ ] **Workflow.** Connect the PDF and utility branches into one `Workflow` that
      returns `loss = -U`.
- [ ] **Gradients.** Implement each module's backward pass and check it against
      finite differences.
- [ ] **Problem and constraints.** `SWGOLayoutProblem` with the site region,
      non-overlap and optional symmetry constraints (Sec. 3.2–3.3).
- [ ] **Optimization loop.** Run the simulate → differentiate → update protocol with
      a dsbo optimizer (Sec. 3.3).
- [ ] **Reproduce results.** Convergence runs (36 units), the Pampa La Bola site
      (61 units) and full scale (330 units); evaluate the A1–F1 benchmarks.
- [ ] **Distributed runs.** Execute on Dask/SLURM workers.
- [ ] **Surrogates.** Replace Reconstruction with a learned dsbo surrogate.
