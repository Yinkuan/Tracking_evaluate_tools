#!/usr/bin/env python3
"""
Standalone test: verifies LaSOT NormPrecision matches the MATLAB toolkit reference.

Usage:
  python test_lasot_precision.py <gt_dir> <result_dir> <absent_dir>

Example:
  python test_lasot_precision.py ./uav123_groundtruth ./uav123_result ./uav123_absent

Expected output:
  NormPrecision@0.20 ≈ 0.805 (for the reference UAV123 data)
"""
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluator import lasot_calc_seq_err, lasot_evaluate, load_txt_rect


def main():
    if len(sys.argv) < 4:
        print("Usage: python test_lasot_precision.py <gt_dir> <result_dir> <absent_dir>")
        sys.exit(1)

    gt_dir = sys.argv[1]
    res_dir = sys.argv[2]
    abs_dir = sys.argv[3]

    # Load sequences
    seqs = sorted([f[:-4] for f in os.listdir(gt_dir) if f.endswith('.txt')])
    print(f"Found {len(seqs)} sequences")

    # Load GT
    gt = {}
    for s in seqs:
        gt[s] = load_txt_rect(os.path.join(gt_dir, s + '.txt'))

    # Load tracking results
    results = {}
    for s in seqs:
        fp = os.path.join(res_dir, s + '.txt')
        if os.path.exists(fp):
            results[s] = load_txt_rect(fp)
    print(f"Loaded results for {len(results)} sequences")

    # Load absent annotations
    absent = {}
    for s in seqs:
        fp = os.path.join(abs_dir, s + '.txt')
        if os.path.exists(fp):
            with open(fp, 'r') as f:
                vals = [int(float(l.strip())) for l in f if l.strip()]
            absent[s] = np.array(vals, dtype=np.float64)

    # Run LaSOT evaluation (NormPrecision)
    tracking_results = {'tracker': results}
    res = lasot_evaluate(tracking_results, gt, seqs, absent, norm_dst=True)
    norm_prec = res['tracker']['NormPrecision@0.20']
    auc = res['tracker']['AUC']
    success = res['tracker']['Success@0.5']

    print(f"\n=== LaSOT Evaluation Results (norm_dst=True) ===")
    print(f"  AUC:                  {auc}")
    print(f"  Success@0.5:          {success}")
    print(f"  NormPrecision@0.20:   {norm_prec}")

    # Run LaSOT evaluation (regular Precision)
    res2 = lasot_evaluate(tracking_results, gt, seqs, absent, norm_dst=False)
    prec = res2['tracker']['Precision@20']
    print(f"\n=== LaSOT Evaluation Results (norm_dst=False) ===")
    print(f"  AUC:                  {res2['tracker']['AUC']}")
    print(f"  Success@0.5:          {res2['tracker']['Success@0.5']}")
    print(f"  Precision@20:         {prec}")

    # Verify key behavior
    print(f"\n=== Verification ===")
    print(f"  err_center[~idx] = -1  (MATLAB behavior: -1 <= threshold counts as 'correct')")

    # Count sequences with placeholders
    placeholder_seqs = 0
    for s in seqs:
        if s in gt and np.any(np.all(gt[s] == [1, 1, 1, 1], axis=1)):
            placeholder_seqs += 1
    print(f"  Sequences with [1,1,1,1] placeholders: {placeholder_seqs}/{len(seqs)}")

    if abs(norm_prec - 0.805) < 0.001:
        print(f"\n  ✓ NormPrecision@0.20 = {norm_prec} ≈ 0.805 PASS")
    else:
        print(f"\n  ✗ NormPrecision@0.20 = {norm_prec} ≠ 0.805 FAIL")


if __name__ == '__main__':
    main()
