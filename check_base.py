# -*- coding: utf-8 -*-
"""check_base.py - compares the NOPTMAX=0 test run (DW_final0.rei) with the calibrated
model (nitrfinalvf_r.rei) and looks for solver failures in the MF6 listing files."""
import os, sys
import pyemu

DW = sys.argv[1] if len(sys.argv) > 1 else "."
new = pyemu.pst_utils.read_resfile(os.path.join(DW, "DW_final0.rei"))
old = pyemu.pst_utils.read_resfile(os.path.join(DW, "nitrfinalvf_r.rei"))
common = [n for n in old.index if n in new.index and old.loc[n, "weight"] > 0]
d = (new.loc[common, "modelled"] - old.loc[common, "modelled"]).abs()
grp = old.loc[common, "group"]
ok = True
for g in sorted(grp.unique()):
    dm = d[grp == g].max()
    tol = 0.05 if g == "head" else 0.5           # m and mg/L
    print(f"  group {g:8s}: max |test - calibrated| = {dm:.4g}  (tolerance {tol})")
    ok &= bool(dm <= tol)
for lst in ["NitrFinalvF.lst", "NitrFinalvF.NO3.lst"]:
    p = os.path.join(DW, lst)
    if os.path.exists(p):
        n = sum("FAILED TO MEET SOLVER CONVERGENCE" in l.upper() for l in open(p, errors="ignore"))
        print(f"  {lst}: {n} time steps without convergence")
        ok &= n == 0
z = new.loc[new.weight == 0, "modelled"]
print(f"  new zero-weight observations read: {len(z)} (min {z.min():.3g}, max {z.max():.3g})")
print("CHECK OK" if ok else "CHECK FAILED")
