# Vendored from SWGOLO (github.com/tdorigo/SWGOLO), branch feature/benchmark_v2,
# commit 0c7dca7, swgo_benchmark_v2/; author Federico Nardi; CC0 1.0.
"""Additional geometry/exposure tests for benchmark v2."""
import math
import numpy as np
import torch
from core_region import (sample_union_disks, sample_bbox,
                         soft_union_coverage, expected_rate_uniform_envelope)

rng = np.random.default_rng(41)
r = 40.
# Coincident disks have area pi*r^2; all points have overlap count 2.
coincident = np.array([[0., 0.], [0., 0.]])
x, w, k = sample_union_disks(coincident, 1000, r, rng)
assert np.all(k == 2)
np.testing.assert_allclose(w, math.pi*r*r)
# Non-overlapping disks have area 2*pi*r^2, overlap count 1.
disjoint = np.array([[-200., 0.], [200., 0.]])
x, w, k = sample_union_disks(disjoint, 1000, r, rng)
assert np.all(k == 1)
np.testing.assert_allclose(w, 2*math.pi*r*r)
# Overlap area agrees with analytic two-circle union area (within MC error).
sep = 40.0
partial = np.array([[0., 0.], [sep, 0.]])
x, w, k = sample_union_disks(partial, 30000, r, rng)
intersect = 2*r*r*math.acos(sep/(2*r)) - sep/2*math.sqrt(4*r*r - sep*sep)
area_exact = 2*math.pi*r*r-intersect
assert abs(w.mean()/area_exact-1) < 0.01, (w.mean(),area_exact)
# Differentiable coverage under movement of detector.
layout = torch.tensor([[0.,0.],[70.,0.]],dtype=torch.float64,requires_grad=True)
cores = torch.tensor([[0.,0.],[40.,0.],[200.,0.]],dtype=torch.float64)
s = soft_union_coverage(cores,layout,radius_m=50.,width_m=5.)
assert 0 <= s.min() and s.max() <= 1
value = expected_rate_uniform_envelope(cores,layout,torch.ones(3,dtype=torch.float64),
                                       envelope_area_m2=2e5,radius_m=50.,width_m=5.)
grad, = torch.autograd.grad(value,layout)
assert grad.isfinite().all()
# Finite-difference check of support gradients.
h=1e-3
with torch.no_grad():
    lp=layout.clone(); lm=layout.clone()
    lp[1,0]+=h; lm[1,0]-=h
    fd=(soft_union_coverage(cores,lp,radius_m=50.,width_m=5.).sum()
        -soft_union_coverage(cores,lm,radius_m=50.,width_m=5.).sum())/(2*h)
with torch.enable_grad():
    direct,=torch.autograd.grad(s.sum(),layout)
assert math.isclose(fd.item(),direct[1,0].item(), rel_tol=1e-5,abs_tol=1e-7)
print('PASS core regions: coincident, disjoint, overlap area, smooth gradients')
