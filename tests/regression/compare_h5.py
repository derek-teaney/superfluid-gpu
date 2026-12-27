#!/usr/bin/env python3
"""Compare every dataset of a new output file with a reference file.

    python3 compare_h5.py reference.h5 new.h5 [--tol 1e-12]

For each dataset present in either file: shape, max |new - ref|, and the relative difference
max |new - ref| / max |ref| (0 when both are zero). Datasets missing in one file, or with a
different shape, are listed as such. Exit status 1 if any dataset is missing, has another shape,
or differs by more than --tol (relative). Attributes are not compared (code_commit differs).
"""
import argparse
import sys

import h5py
import numpy as np


def datasets(f):
    out = {}

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            out[name] = obj

    f.visititems(visit)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("new")
    ap.add_argument("--tol", type=float, default=1e-12)
    a = ap.parse_args()

    bad = 0
    with h5py.File(a.ref, "r") as fr, h5py.File(a.new, "r") as fn:
        dr, dn = datasets(fr), datasets(fn)
        names = sorted(set(dr) | set(dn))
        w = max(len(n) for n in names)
        print(f"{'dataset':<{w}}  {'shape':>16}  {'max abs diff':>12}  {'rel diff':>10}")
        for name in names:

            # missing on one side
            if name not in dr or name not in dn:
                print(f"{name:<{w}}  {'only in ' + ('new' if name in dn else 'ref'):>16}")
                bad += 1
                continue
            x, y = dr[name][()], dn[name][()]

            # shape and type
            if x.shape != y.shape:
                print(f"{name:<{w}}  shape {x.shape} -> {y.shape}")
                bad += 1
                continue
            if x.size == 0:
                print(f"{name:<{w}}  {str(x.shape):>16}  {'(empty)':>12}")
                continue

            # differences
            x = np.asarray(x, dtype=float)
            y = np.asarray(y, dtype=float)
            d = np.nanmax(np.abs(y - x)) if np.isfinite(x).any() else 0.0
            nan_mismatch = np.any(np.isnan(x) != np.isnan(y))
            scale = np.nanmax(np.abs(x))
            rel = d / scale if scale > 0 else (0.0 if d == 0 else np.inf)
            flag = ""
            if rel > a.tol or nan_mismatch:
                flag = "  <-- DIFFERS" + (" (nan pattern)" if nan_mismatch else "")
                bad += 1
            print(f"{name:<{w}}  {str(x.shape):>16}  {d:12.3e}  {rel:10.3e}{flag}")

    print(f"\n{len(names)} datasets, {bad} missing, reshaped or above rel tol {a.tol:g}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
