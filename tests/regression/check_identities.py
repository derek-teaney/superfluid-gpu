#!/usr/bin/env python3
"""Identities between independent measurements in one output file.

    python3 check_identities.py output.h5 [--tol 1e-10]

1. Frame sum rule: sum_a |phi_a(k)|^2 does not depend on the frame, so
   fixed_Pphi0 + 3 fixed_PphiT = 4 fields_Pphi in every bin and at every time
   (needs fixed_frame_spectra).
2. Walls against the 3D spectra: the bins |n|^2 = 1 and 4 hold only the six
   axis modes (n,0,0), (0,n,0), (0,0,n) and their mirrors, whose phi_a(k) is
   the wall transform. So fields_Pphi[bin] = (2/24) sum_axes sum_a |W_a(n)|^2
   with W = wall{x,y,z}_k[:, a, n], n = 1 (bin 0) and n = 2 (bin 3), at the
   times both are written. SitePass and FieldSpectra share no code.

Exit status = number of failed identities.
"""
import argparse
import sys

import h5py
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--tol", type=float, default=1e-10)
    a = ap.parse_args()
    bad = 0

    with h5py.File(a.file, "r") as f:
        P = f["fields_Pphi"][:]
        if P.shape[0] == 0:
            print("no field spectra in this file")
            sys.exit(1)

        # 1. frame sum rule
        if "fixed_Pphi0" in f and f["fixed_Pphi0"].shape[0] == P.shape[0]:
            lhs = f["fixed_Pphi0"][:] + 3 * f["fixed_PphiT"][:]
            err = np.max(np.abs(lhs - 4 * P) / (4 * P))
            ok = err < a.tol
            bad += not ok
            print(f"frame sum rule: max rel {err:.2e}  {'PASS' if ok else 'FAIL'}")
        else:
            print("frame sum rule: no fixed-frame spectra, skipped")

        # 2. walls against the bins of the axis modes
        tf, tw = f["fields_time"][:, 0], f["timeout"][:, 0]
        for n, b in ((1, 0), (2, 3)):
            err, used = 0.0, 0
            for i, t in enumerate(tf):
                j = int(np.argmin(np.abs(tw - t)))
                if abs(tw[j] - t) > 1e-9:
                    continue

                # the four phi components of the three wall transforms
                s = 0.0
                for w in ("wallx_k", "wally_k", "wallz_k"):
                    W = f[w][j]
                    s += 2 * np.sum(W[0:4, n, 0] ** 2 + W[0:4, n, 1] ** 2)
                err = max(err, abs(s / 24 / P[i, b] - 1))
                used += 1
            ok = used > 0 and err < a.tol
            bad += not ok
            print(f"walls vs bin |n|^2 = {n * n}: {used} times, max rel {err:.2e}  "
                  f"{'PASS' if ok else 'FAIL'}")

    sys.exit(bad)


if __name__ == "__main__":
    main()
