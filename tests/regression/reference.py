#!/usr/bin/env python3
"""A small text reference of an output file, kept in the repository.

    python3 reference.py make  reference.json output.h5
    python3 reference.py check reference.json output.h5 [--tol 1e-8]

make stores every dataset with at most MAXSIZE values (the scalars, moments,
binned spectra; not the walls and histograms) as text. check compares the
datasets of the reference that the output also has (an output with fewer
measurements on, e.g. no charge kick, is compared on what it has); a dataset
with another shape or a relative difference above --tol fails.
Exit status = number of failures.
"""
import argparse
import json
import sys

import h5py
import numpy as np

MAXSIZE = 4000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("make", "check"))
    ap.add_argument("reference")
    ap.add_argument("output")
    ap.add_argument("--tol", type=float, default=1e-8)
    a = ap.parse_args()

    with h5py.File(a.output, "r") as f:
        data = {k: np.asarray(f[k][()], dtype=float) for k in f
                if isinstance(f[k], h5py.Dataset)}

    # make: the small datasets as text
    if a.mode == "make":
        ref = {k: {"shape": list(v.shape), "values": [repr(float(x)) for x in v.ravel()]}
               for k, v in sorted(data.items()) if 0 < v.size <= MAXSIZE}
        json.dump(ref, open(a.reference, "w"), indent=0)
        print(f"{len(ref)} datasets written to {a.reference}")
        return

    # check: every reference dataset the output has rows of
    ref = json.load(open(a.reference))
    bad = used = 0
    for k, r in ref.items():
        if k not in data or data[k].size == 0:
            continue
        used += 1
        x = np.array([float(s) for s in r["values"]]).reshape(r["shape"])
        y = data[k]
        if x.shape != y.shape:
            print(f"{k}: shape {x.shape} -> {y.shape}  FAIL")
            bad += 1
            continue
        scale = np.nanmax(np.abs(x))
        rel = np.nanmax(np.abs(y - x)) / scale if scale > 0 else np.nanmax(np.abs(y))
        if not rel <= a.tol:
            print(f"{k}: rel diff {rel:.2e}  FAIL")
            bad += 1
    print(f"{used} datasets compared, {bad} failed (rel tol {a.tol:g})")
    sys.exit(bad if used else 1)


if __name__ == "__main__":
    main()
