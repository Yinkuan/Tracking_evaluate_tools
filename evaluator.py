"""
Core evaluation engine for tracking results.
Faithfully reproduces metrics from:
  - OTB Benchmark (MATLAB)
  - ORTrack (Python)
  - LaSOT Toolkit (MATLAB)
"""
import numpy as np
import os, json, glob


# ============================================================
# Low-level geometry helpers
# ============================================================

def calc_rect_int(A, B):
    """IoU between two sets of [x,y,w,h] boxes – mirrors OTB/LaSOT calc_rect_int.m"""
    leftA, bottomA = A[:, 0], A[:, 1]
    rightA = leftA + A[:, 2] - 1
    topA = bottomA + A[:, 3] - 1

    leftB, bottomB = B[:, 0], B[:, 1]
    rightB = leftB + B[:, 2] - 1
    topB = bottomB + B[:, 3] - 1

    inter_w = np.maximum(0, np.minimum(rightA, rightB) - np.maximum(leftA, leftB) + 1)
    inter_h = np.maximum(0, np.minimum(topA, topB) - np.maximum(bottomA, bottomB) + 1)
    inter = inter_w * inter_h
    areaA = A[:, 2] * A[:, 3]
    areaB = B[:, 2] * B[:, 3]
    union = areaA + areaB - inter
    union = np.where(union == 0, 1e-16, union)
    return inter / union


def calc_center(rects):
    """Center [cx, cy] from [x,y,w,h] – uses (w-1)/2 convention matching OTB/LaSOT"""
    cx = rects[:, 0] + (rects[:, 2] - 1) / 2.0
    cy = rects[:, 1] + (rects[:, 3] - 1) / 2.0
    return np.stack([cx, cy], axis=1)


# ============================================================
# OTB-style evaluation  (calcSeqErrRobust.m + genPerfMat.m)
# ============================================================

def otb_calc_seq_err(pred, anno):
    """
    Reproduces OTB calcSeqErrRobust.m for 'rect' type results.
    Returns errCoverage, errCenter arrays (length = seq_length).
    Invalid GT frames get errCoverage=-1, errCenter=-1.
    """
    pred = pred.copy().astype(np.float64)
    anno = anno.copy().astype(np.float64)
    seq_length = len(anno)

    # ---- [1,1,1,1] placeholder → NaN  (UAV123 etc.) ----
    placeholder_mask = np.all(anno == [1, 1, 1, 1], axis=1)
    if np.any(placeholder_mask):
        anno[placeholder_mask] = np.nan

    # Truncate or pad pred to match anno length
    if len(pred) > seq_length:
        pred = pred[:seq_length]
    elif len(pred) < seq_length:
        pad = np.tile(pred[-1:], (seq_length - len(pred), 1))
        pred = np.concatenate([pred, pad], axis=0)

    # Handle NaN / invalid predictions: propagate previous valid box
    for i in range(1, seq_length):
        r = pred[i]
        r_anno = anno[i]
        if (np.any(np.isnan(r)) or r[2] <= 0 or r[3] <= 0) and not np.any(np.isnan(r_anno)):
            pred[i] = pred[i - 1]

    # First frame uses GT (if GT[0] is NaN, keep pred[0])
    if not np.any(np.isnan(anno[0])):
        pred[0] = anno[0]

    centerGT = np.zeros((seq_length, 2))
    center = np.zeros((seq_length, 2))
    # Only compute centers for non-NaN frames to avoid NaN propagation issues
    non_nan = ~np.any(np.isnan(anno), axis=1)
    if non_nan.any():
        centerGT[non_nan] = calc_center(anno[non_nan])
        center[non_nan] = calc_center(pred[non_nan])

    errCenter = np.sqrt(np.sum((center - centerGT) ** 2, axis=1))

    # Valid GT frames: all 4 values > 0  (NaN > 0 is False → correctly excluded)
    idx = np.all(anno > 0, axis=1)

    tmp = calc_rect_int(pred[idx], anno[idx]) if idx.any() else np.array([])
    errCoverage = -np.ones(seq_length)
    if idx.any():
        errCoverage[idx] = tmp
    # MATLAB behavior: errCenter(~idx) = -1
    # In MATLAB, -1 <= threshold is TRUE, so NaN/invalid GT frames count as "correct"
    # for precision. This matches the original OTB calcSeqErrRobust.m behavior.
    errCenter[~idx] = -1

    return errCoverage, errCenter


def otb_evaluate(tracking_results, groundtruth, dataset_seqs):
    """
    Full OTB evaluation over a dataset.
    Returns dict with per-tracker metrics:
      AUC, Success@0.5, Precision@20, success_curve, precision_curve
    """
    threshold_overlap = np.arange(0, 1.05, 0.05)  # 0:0.05:1 -> 21 values
    threshold_error = np.arange(0, 51)  # 0:50 -> 51 values

    results = {}
    for tracker_name, tracker_data in tracking_results.items():
        n_seqs = len(dataset_seqs)
        success_rate_overlap = np.zeros((n_seqs, len(threshold_overlap)))
        success_rate_error = np.zeros((n_seqs, len(threshold_error)))
        valid_seqs = []

        for seq_idx, seq_name in enumerate(dataset_seqs):
            if seq_name not in tracker_data or seq_name not in groundtruth:
                continue
            pred = tracker_data[seq_name]
            anno = groundtruth[seq_name]

            errCoverage, errCenter = otb_calc_seq_err(pred, anno)
            seq_length = len(anno)

            for t_idx, t in enumerate(threshold_overlap):
                success_rate_overlap[seq_idx, t_idx] = np.sum(errCoverage > t) / (seq_length + 1e-16)

            for t_idx, t in enumerate(threshold_error):
                success_rate_error[seq_idx, t_idx] = np.sum(errCenter <= t) / (seq_length + 1e-16)

            valid_seqs.append(seq_idx)

        if not valid_seqs:
            continue

        # Average over valid sequences (same as OTB: mean of non-zero rows)
        sr_overlap = success_rate_overlap[valid_seqs]
        sr_overlap = sr_overlap[sr_overlap.sum(axis=1) > 1e-16]
        avg_overlap = sr_overlap.mean(axis=0) if len(sr_overlap) > 0 else np.zeros(len(threshold_overlap))

        sr_error = success_rate_error[valid_seqs]
        sr_error = sr_error[sr_error.sum(axis=1) > 1e-16]
        avg_error = sr_error.mean(axis=0) if len(sr_error) > 0 else np.zeros(len(threshold_error))

        auc = avg_overlap.mean()
        success_05 = avg_overlap[10] if len(threshold_overlap) > 10 else 0  # threshold=0.5 -> index 10
        prec_20 = avg_error[20] if len(threshold_error) > 20 else 0  # threshold=20 -> index 20

        results[tracker_name] = {
            'AUC': round(float(auc), 4),
            'Success@0.5': round(float(success_05), 4),
            'Precision@20': round(float(prec_20), 4),
            'success_curve': avg_overlap.tolist(),
            'precision_curve': avg_error.tolist(),
            'threshold_overlap': threshold_overlap.tolist(),
            'threshold_error': threshold_error.tolist(),
        }

    return results


def otb_evaluate_per_attribute(tracking_results, groundtruth, dataset_seqs, attributes, att_info):
    """OTB attribute-based evaluation."""
    results = {}
    threshold_overlap = np.arange(0, 1.05, 0.05)
    threshold_error = np.arange(0, 51)

    for att_idx, att_name in enumerate(att_info):
        # Find sequences with this attribute
        att_seqs = [seq for seq in dataset_seqs if seq in attributes and
                    att_idx < len(attributes[seq]) and attributes[seq][att_idx] == 1]
        if len(att_seqs) < 1:
            continue

        att_results = {}
        for tracker_name, tracker_data in tracking_results.items():
            n_seqs = len(att_seqs)
            sr_overlap_all = np.zeros((n_seqs, len(threshold_overlap)))
            sr_error_all = np.zeros((n_seqs, len(threshold_error)))
            valid = []

            for seq_idx, seq_name in enumerate(att_seqs):
                if seq_name not in tracker_data or seq_name not in groundtruth:
                    continue
                pred = tracker_data[seq_name]
                anno = groundtruth[seq_name]

                errCoverage, errCenter = otb_calc_seq_err(pred, anno)
                seq_length = len(anno)

                for t_idx, t in enumerate(threshold_overlap):
                    sr_overlap_all[seq_idx, t_idx] = np.sum(errCoverage > t) / (seq_length + 1e-16)
                for t_idx, t in enumerate(threshold_error):
                    sr_error_all[seq_idx, t_idx] = np.sum(errCenter <= t) / (seq_length + 1e-16)
                valid.append(seq_idx)

            if not valid:
                continue

            sr_o = sr_overlap_all[valid]
            sr_o = sr_o[sr_o.sum(axis=1) > 1e-16]
            avg_o = sr_o.mean(axis=0) if len(sr_o) > 0 else np.zeros(len(threshold_overlap))

            sr_e = sr_error_all[valid]
            sr_e = sr_e[sr_e.sum(axis=1) > 1e-16]
            avg_e = sr_e.mean(axis=0) if len(sr_e) > 0 else np.zeros(len(threshold_error))

            att_results[tracker_name] = {
                'AUC': round(float(avg_o.mean()), 4),
                'Success@0.5': round(float(avg_o[10]), 4),
                'Precision@20': round(float(avg_e[20]), 4),
                'success_curve': avg_o.tolist(),
                'precision_curve': avg_e.tolist(),
            }

        results[att_name] = {'trackers': att_results, 'num_seqs': len(att_seqs)}

    return results


# ============================================================
# ORTrack-style evaluation (extract_results.py)
# ============================================================

def ortrack_calc_seq_err(pred, anno, dataset_type='default', target_visible=None):
    """
    Reproduces ORTrack calc_seq_err_robust from extract_results.py EXACTLY.

    dataset_type mapping (must match ORTrack seq.dataset strings):
      'uav'   → UAVDataset only (err_center[~valid] = -1)
      'lasot' → LaSOTDataset (additional target_visible handling)
      anything else ('default', 'uav123', 'uavtrack112', 'dtb70', ...) → Inf for err_center
    """
    pred = pred.copy().astype(np.float64)
    anno = anno.copy().astype(np.float64)

    # ORTrack does NOT convert [1,1,1,1] to NaN.
    # NaN annotations come from the original GT files themselves.
    # We do NOT modify anno here.

    # Handle length mismatch  (ORTrack lines 59-72)
    if len(pred) != len(anno):
        if len(pred) > len(anno):
            pred = pred[:len(anno)]
        else:
            pad = np.zeros((len(anno) - len(pred), 4))
            pred = np.concatenate([pred, pad], axis=0)

    # Handle zero-width/height predictions: propagate previous  (ORTrack lines 54-57)
    for i in range(1, len(pred)):
        if (pred[i, 2] == 0 or pred[i, 3] == 0) and not np.any(np.isnan(anno[i])):
            pred[i] = pred[i - 1]

    # First frame = GT  (ORTrack line 74: unconditional)
    pred[0] = anno[0]

    # Valid frames  (ORTrack lines 76-80)
    # NaN > 0 is False in both numpy and torch, so NaN frames are excluded
    if target_visible is not None:
        tv = target_visible.astype(bool)
        valid = (anno[:, 2] > 0) & (anno[:, 3] > 0) & tv
    else:
        valid = (anno[:, 2] > 0) & (anno[:, 3] > 0)

    # --- err_center (non-normalized)  (ORTrack lines 16-25, normalized=False) ---
    pred_center = pred[:, :2] + 0.5 * (pred[:, 2:] - 1.0)
    anno_center = anno[:, :2] + 0.5 * (anno[:, 2:] - 1.0)
    err_center = np.sqrt(np.sum((pred_center - anno_center) ** 2, axis=1))

    # --- err_center_normalized  (ORTrack lines 16-25, normalized=True) ---
    # In ORTrack: pred_center / anno_bb[:, 2:] and anno_center / anno_bb[:, 2:]
    # When anno has NaN, division produces NaN → overwritten by sentinel later
    pred_center_n = pred[:, :2] + 0.5 * (pred[:, 2:] - 1.0)
    anno_center_n = anno[:, :2] + 0.5 * (anno[:, 2:] - 1.0)
    pred_center_n = pred_center_n / anno[:, 2:]
    anno_center_n = anno_center_n / anno[:, 2:]
    err_center_norm = np.sqrt(np.sum((pred_center_n - anno_center_n) ** 2, axis=1))

    # --- err_overlap (IoU)  (ORTrack lines 28-37) ---
    # When anno has NaN, torch.max/torch.min propagate NaN → overwritten later
    tl = np.maximum(pred[:, :2], anno[:, :2])
    br = np.minimum(pred[:, :2] + pred[:, 2:] - 1.0,
                    anno[:, :2] + anno[:, 2:] - 1.0)
    sz = np.maximum(br - tl + 1.0, 0)
    intersection = sz[:, 0] * sz[:, 1]
    union = pred[:, 2] * pred[:, 3] + anno[:, 2] * anno[:, 3] - intersection
    # Avoid division by zero; NaN union stays NaN
    union_safe = np.where(union == 0, 1e-16, union)
    err_overlap = intersection / union_safe

    # --- Handle invalid annotations  (ORTrack lines 86-92) ---
    # err_center: only dataset='uav' gets -1.0; ALL others get Inf
    if dataset_type in ['uav']:
        err_center[~valid] = -1.0
    else:
        err_center[~valid] = np.inf
    # err_center_normalized: ALWAYS -1.0  (-1.0 <= threshold → True, counts as correct)
    err_center_norm[~valid] = -1.0
    # err_overlap: ALWAYS -1.0  (-1.0 > threshold → False, counts as incorrect)
    err_overlap[~valid] = -1.0

    # --- LaSOT special handling  (ORTrack lines 94-96) ---
    if dataset_type == 'lasot' and target_visible is not None:
        tv = target_visible.astype(bool)
        err_center_norm[~tv] = np.inf
        err_center[~tv] = np.inf

    return err_overlap, err_center, err_center_norm, valid


def ortrack_evaluate(tracking_results, groundtruth, dataset_seqs, dataset_type='default',
                     absent_data=None, time_data=None):
    """
    Full ORTrack evaluation.
    Returns per-tracker: AUC, OP50, OP75, Precision@20, NormPrecision, FPS,
                         success_curve, precision_curve, norm_precision_curve
    """
    plot_bin_gap = 0.05
    threshold_overlap = np.arange(0.0, 1.0 + plot_bin_gap, plot_bin_gap)
    threshold_center = np.arange(0, 51, dtype=np.float64)
    threshold_center_norm = np.arange(0, 51, dtype=np.float64) / 100.0

    results = {}
    for tracker_name, tracker_data in tracking_results.items():
        n_seqs = len(dataset_seqs)
        sr_overlap = np.zeros((n_seqs, len(threshold_overlap)))
        sr_center = np.zeros((n_seqs, len(threshold_center)))
        sr_center_norm = np.zeros((n_seqs, len(threshold_center_norm)))
        avg_overlap_all = np.zeros(n_seqs)
        valid_sequence = np.ones(n_seqs, dtype=bool)
        speeds = np.zeros(n_seqs)

        for seq_idx, seq_name in enumerate(dataset_seqs):
            if seq_name not in tracker_data or seq_name not in groundtruth:
                valid_sequence[seq_idx] = False
                continue

            pred = tracker_data[seq_name]
            anno = groundtruth[seq_name]

            target_visible = None
            if absent_data and seq_name in absent_data:
                # absent=1 means missing, so visible = 1 - absent
                absent = absent_data[seq_name]
                target_visible = 1.0 - absent[:len(anno)]

            # ortrack_calc_seq_err handles NaN annotations directly (no [1,1,1,1] conversion)
            # matching ORTrack original behavior exactly

            err_overlap, err_center, err_center_norm, valid_frame = ortrack_calc_seq_err(
                pred, anno, dataset_type, target_visible)

            avg_overlap_all[seq_idx] = err_overlap[valid_frame].mean() if valid_frame.any() else 0

            seq_length = len(anno)

            sr_overlap[seq_idx] = (err_overlap.reshape(-1, 1) > threshold_overlap.reshape(1, -1)).sum(0) / seq_length
            sr_center[seq_idx] = (err_center.reshape(-1, 1) <= threshold_center.reshape(1, -1)).sum(0) / seq_length
            sr_center_norm[seq_idx] = (err_center_norm.reshape(-1, 1) <= threshold_center_norm.reshape(1, -1)).sum(0) / seq_length

            # FPS from time data
            if time_data and tracker_name in time_data and seq_name in time_data[tracker_name]:
                times = time_data[tracker_name][seq_name]
                times = times[times > 0]
                if len(times) > 0:
                    speeds[seq_idx] = np.mean(1.0 / times)

        valid = valid_sequence

        # AUC curve: mean over valid sequences * 100
        auc_curve = sr_overlap[valid].mean(axis=0) * 100.0 if valid.any() else np.zeros(len(threshold_overlap))
        auc = auc_curve.mean()

        # OP50, OP75
        idx_50 = np.argmin(np.abs(threshold_overlap - 0.50))
        idx_75 = np.argmin(np.abs(threshold_overlap - 0.75))
        op50 = auc_curve[idx_50]
        op75 = auc_curve[idx_75]

        # Precision curve
        prec_curve = sr_center[valid].mean(axis=0) * 100.0 if valid.any() else np.zeros(len(threshold_center))
        prec_20 = prec_curve[20]  # index 20 = threshold 20

        # Norm precision curve
        norm_prec_curve = sr_center_norm[valid].mean(axis=0) * 100.0 if valid.any() else np.zeros(len(threshold_center_norm))
        norm_prec_20 = norm_prec_curve[20]  # index 20 = threshold 0.20

        # FPS
        fps = np.sum(speeds) / max(np.count_nonzero(speeds), 1) if np.count_nonzero(speeds) > 0 else -1

        results[tracker_name] = {
            'AUC': round(float(auc), 2),
            'OP50': round(float(op50), 2),
            'OP75': round(float(op75), 2),
            'Precision@20': round(float(prec_20), 2),
            'NormPrecision': round(float(norm_prec_20), 2),
            'FPS': round(float(fps), 2),
            'success_curve': (auc_curve).tolist(),
            'precision_curve': (prec_curve).tolist(),
            'norm_precision_curve': (norm_prec_curve).tolist(),
            'threshold_overlap': threshold_overlap.tolist(),
            'threshold_center': threshold_center.tolist(),
            'threshold_center_norm': threshold_center_norm.tolist(),
        }

    return results


def ortrack_evaluate_per_attribute(tracking_results, groundtruth, dataset_seqs,
                                    attributes, att_info, dataset_type='default',
                                    absent_data=None):
    """ORTrack attribute-based evaluation."""
    results = {}
    plot_bin_gap = 0.05
    threshold_overlap = np.arange(0.0, 1.0 + plot_bin_gap, plot_bin_gap)
    threshold_center = np.arange(0, 51, dtype=np.float64)
    threshold_center_norm = np.arange(0, 51, dtype=np.float64) / 100.0

    for att_idx, att_name in enumerate(att_info):
        att_seqs = [seq for seq in dataset_seqs if seq in attributes and
                    att_idx < len(attributes[seq]) and attributes[seq][att_idx] == 1]
        if len(att_seqs) < 1:
            continue

        att_results = {}
        for tracker_name, tracker_data in tracking_results.items():
            n_seqs = len(att_seqs)
            sr_overlap = np.zeros((n_seqs, len(threshold_overlap)))
            sr_center = np.zeros((n_seqs, len(threshold_center)))
            sr_center_norm = np.zeros((n_seqs, len(threshold_center_norm)))
            valid_list = []

            for seq_idx, seq_name in enumerate(att_seqs):
                if seq_name not in tracker_data or seq_name not in groundtruth:
                    continue

                pred = tracker_data[seq_name]
                anno = groundtruth[seq_name]
                target_visible = None
                if absent_data and seq_name in absent_data:
                    absent = absent_data[seq_name]
                    target_visible = 1.0 - absent[:len(anno)]

                # ortrack_calc_seq_err handles NaN directly, matching ORTrack original

                err_overlap, err_center, err_center_norm, valid_frame = ortrack_calc_seq_err(
                    pred, anno, dataset_type, target_visible)

                seq_length = len(anno)
                sr_overlap[seq_idx] = (err_overlap.reshape(-1, 1) > threshold_overlap.reshape(1, -1)).sum(0) / seq_length
                sr_center[seq_idx] = (err_center.reshape(-1, 1) <= threshold_center.reshape(1, -1)).sum(0) / seq_length
                sr_center_norm[seq_idx] = (err_center_norm.reshape(-1, 1) <= threshold_center_norm.reshape(1, -1)).sum(0) / seq_length
                valid_list.append(seq_idx)

            if not valid_list:
                continue

            valid_sr_o = sr_overlap[valid_list]
            valid_sr_o = valid_sr_o[valid_sr_o.sum(axis=1) > 1e-16]
            auc_curve = valid_sr_o.mean(axis=0) * 100.0 if len(valid_sr_o) > 0 else np.zeros(len(threshold_overlap))
            auc = auc_curve.mean()

            idx_50 = np.argmin(np.abs(threshold_overlap - 0.50))
            idx_75 = np.argmin(np.abs(threshold_overlap - 0.75))

            valid_sr_c = sr_center[valid_list]
            valid_sr_c = valid_sr_c[valid_sr_c.sum(axis=1) > 1e-16]
            prec_curve = valid_sr_c.mean(axis=0) * 100.0 if len(valid_sr_c) > 0 else np.zeros(len(threshold_center))

            valid_sr_cn = sr_center_norm[valid_list]
            valid_sr_cn = valid_sr_cn[valid_sr_cn.sum(axis=1) > 1e-16]
            norm_prec_curve = valid_sr_cn.mean(axis=0) * 100.0 if len(valid_sr_cn) > 0 else np.zeros(len(threshold_center_norm))

            att_results[tracker_name] = {
                'AUC': round(float(auc), 2),
                'OP50': round(float(auc_curve[idx_50]), 2),
                'OP75': round(float(auc_curve[idx_75]), 2),
                'Precision@20': round(float(prec_curve[20]), 2),
                'NormPrecision': round(float(norm_prec_curve[20]), 2),
                'success_curve': auc_curve.tolist(),
                'precision_curve': prec_curve.tolist(),
                'norm_precision_curve': norm_prec_curve.tolist(),
            }

        results[att_name] = {'trackers': att_results, 'num_seqs': len(att_seqs)}

    return results


# ============================================================
# LaSOT-style evaluation (calc_seq_err_robust.m + eval_tracker.m)
# ============================================================

def lasot_calc_seq_err(pred, anno, absent_anno, norm_dst=True):
    """
    Reproduces LaSOT calc_seq_err_robust.m.
    Handles absent frames, [1,1,1,1] GT placeholders, and normalization.

    Key behavior (matching MATLAB):
    - Absent frames are REMOVED before calculation
    - [1,1,1,1] placeholders → NaN → idx=False → errCenter=-1
    - errCenter=-1 satisfies (errCenter <= threshold), so placeholder frames
      count as "correct" in precision. This is the intended MATLAB behavior.
    - errCoverage=-1 does NOT satisfy (errCoverage > threshold), so placeholder
      frames do NOT count as "correct" in success rate. This is also correct.
    - Denominator is original anno length (len_all = size(anno,1)), not filtered length.
    """
    pred = pred.copy().astype(np.float64)
    anno = anno.copy().astype(np.float64)
    seq_length = len(anno)

    # Ensure absent_anno is exactly seq_length, fill missing with 0
    if absent_anno is not None and len(absent_anno) > 0:
        absent_arr = np.zeros(seq_length)
        min_len = min(len(absent_anno), seq_length)
        absent_arr[:min_len] = absent_anno[:min_len]
        absent_anno = absent_arr
    else:
        absent_anno = np.zeros(seq_length)

    # Convert [1,1,1,1] placeholders to NaN (NOT to absent!)
    # In original MATLAB, these are NaN in GT. After absent removal they remain
    # and get err_center=-1 via the idx check, counting as "correct" for precision.
    gt_placeholder = np.all(anno == [1, 1, 1, 1], axis=1)
    if np.any(gt_placeholder):
        anno[gt_placeholder] = np.nan

    # Handle pred length mismatch (monkey-17 case)
    if len(pred) != seq_length:
        pred = pred[:seq_length]

    # Handle invalid tracking results
    for i in range(1, seq_length):
        r = pred[i]
        r_anno = anno[i]
        if (np.any(np.isnan(r)) or not np.all(np.isreal(r)) or r[2] <= 0 or r[3] <= 0) and not np.any(np.isnan(r_anno)):
            pred[i] = pred[i - 1]

    # First frame = GT (if GT[0] is NaN, keep pred[0] as-is)
    if not np.any(np.isnan(anno[0])):
        pred[0] = anno[0]

    # Remove absent frames (but NOT NaN placeholder frames)
    absent_idx = absent_anno == 1
    pred_filtered = pred[~absent_idx]
    anno_filtered = anno[~absent_idx]

    new_seq_length = len(anno_filtered)

    # Center positions — NaN in anno_filtered produces NaN centers, which is fine
    # because they'll be overwritten by -1 via the idx check below
    centerGT = np.zeros((new_seq_length, 2))
    center = np.zeros((new_seq_length, 2))
    non_nan = ~np.any(np.isnan(anno_filtered), axis=1)
    if non_nan.any():
        centerGT[non_nan] = calc_center(anno_filtered[non_nan])
        center[non_nan] = calc_center(pred_filtered[non_nan])

    # Compute center error (with optional normalization)
    if norm_dst:
        wh = anno_filtered[:, 2:].copy()
        wh[np.isnan(wh)] = 1.0  # avoid NaN propagation
        wh[wh == 0] = 1  # avoid div by zero
        center_n = center.copy()
        centerGT_n = centerGT.copy()
        center_n[:, 0] /= wh[:, 0]
        center_n[:, 1] /= wh[:, 1]
        centerGT_n[:, 0] /= wh[:, 0]
        centerGT_n[:, 1] /= wh[:, 1]
        err_center = np.sqrt(np.sum((center_n - centerGT_n) ** 2, axis=1))
    else:
        err_center = np.sqrt(np.sum((center - centerGT) ** 2, axis=1))

    # Valid GT check: NaN > 0 is False, so NaN frames get idx=False
    idx = np.all(anno_filtered > 0, axis=1)

    # Compute overlap only for valid frames
    tmp = calc_rect_int(pred_filtered[idx], anno_filtered[idx]) if idx.any() else np.array([])
    errCoverage = -np.ones(new_seq_length)
    if idx.any():
        errCoverage[idx] = tmp
    # MATLAB behavior: errCenter(~idx) = -1
    # In MATLAB, -1 <= threshold is TRUE, so placeholder/NaN frames count as "correct"
    # for precision. This is intentional: absent/invisible frames incur no precision penalty.
    err_center[~idx] = -1

    return errCoverage, err_center


def lasot_evaluate(tracking_results, groundtruth, dataset_seqs, absent_data=None, norm_dst=True):
    """
    Full LaSOT evaluation.
    norm_dst=True: NormPrecision with threshold 0:0.5 (divided by 100)
    norm_dst=False: regular Precision with threshold 0:50
    """
    threshold_overlap = np.arange(0, 1.05, 0.05)  # 0:0.05:1
    threshold_error = np.arange(0, 51, dtype=np.float64)
    if norm_dst:
        threshold_error = threshold_error / 100.0

    results = {}
    for tracker_name, tracker_data in tracking_results.items():
        n_seqs = len(dataset_seqs)
        sr_overlap_all = np.zeros((n_seqs, len(threshold_overlap)))
        sr_error_all = np.zeros((n_seqs, len(threshold_error)))
        valid_seqs = []

        for seq_idx, seq_name in enumerate(dataset_seqs):
            if seq_name not in tracker_data or seq_name not in groundtruth:
                continue

            pred = tracker_data[seq_name]
            anno = groundtruth[seq_name]
            absent = absent_data.get(seq_name, np.zeros(len(anno))) if absent_data else np.zeros(len(anno))

            errCoverage, err_center = lasot_calc_seq_err(pred, anno, absent, norm_dst)

            # Note: LaSOT uses original anno length for normalization (len_all = size(anno,1))
            len_all = len(anno)

            for t_idx, t in enumerate(threshold_overlap):
                sr_overlap_all[seq_idx, t_idx] = np.sum(errCoverage > t) / (len_all + 1e-16)

            for t_idx, t in enumerate(threshold_error):
                sr_error_all[seq_idx, t_idx] = np.sum(err_center <= t) / (len_all + 1e-16)

            valid_seqs.append(seq_idx)

        if not valid_seqs:
            continue

        sr_o = sr_overlap_all[valid_seqs]
        sr_o = sr_o[sr_o.sum(axis=1) > 1e-16]
        avg_o = sr_o.mean(axis=0) if len(sr_o) > 0 else np.zeros(len(threshold_overlap))

        sr_e = sr_error_all[valid_seqs]
        sr_e = sr_e[sr_e.sum(axis=1) > 1e-16]
        avg_e = sr_e.mean(axis=0) if len(sr_e) > 0 else np.zeros(len(threshold_error))

        auc = avg_o.mean()
        success_05 = avg_o[10]  # threshold=0.5 at index 10

        if norm_dst:
            # rank_idx=21 in MATLAB corresponds to threshold_error[20] = 0.20
            prec_score = avg_e[20]
            metric_prec_name = 'NormPrecision@0.20'
        else:
            prec_score = avg_e[20]  # threshold=20
            metric_prec_name = 'Precision@20'

        results[tracker_name] = {
            'AUC': round(float(auc), 4),
            'Success@0.5': round(float(success_05), 4),
            metric_prec_name: round(float(prec_score), 4),
            'success_curve': avg_o.tolist(),
            'precision_curve': avg_e.tolist(),
            'threshold_overlap': threshold_overlap.tolist(),
            'threshold_error': threshold_error.tolist(),
        }

    return results


def lasot_evaluate_per_attribute(tracking_results, groundtruth, dataset_seqs,
                                  attributes, att_info, absent_data=None, norm_dst=True):
    """LaSOT attribute-based evaluation."""
    results = {}
    threshold_overlap = np.arange(0, 1.05, 0.05)
    threshold_error = np.arange(0, 51, dtype=np.float64)
    if norm_dst:
        threshold_error = threshold_error / 100.0

    for att_idx, att_name in enumerate(att_info):
        att_seqs = [seq for seq in dataset_seqs if seq in attributes and
                    att_idx < len(attributes[seq]) and attributes[seq][att_idx] == 1]
        if len(att_seqs) < 1:
            continue

        att_results = {}
        for tracker_name, tracker_data in tracking_results.items():
            n_seqs = len(att_seqs)
            sr_o = np.zeros((n_seqs, len(threshold_overlap)))
            sr_e = np.zeros((n_seqs, len(threshold_error)))
            valid = []

            for seq_idx, seq_name in enumerate(att_seqs):
                if seq_name not in tracker_data or seq_name not in groundtruth:
                    continue
                pred = tracker_data[seq_name]
                anno = groundtruth[seq_name]
                absent = absent_data.get(seq_name, np.zeros(len(anno))) if absent_data else np.zeros(len(anno))

                errCov, errCen = lasot_calc_seq_err(pred, anno, absent, norm_dst)
                len_all = len(anno)

                for t_idx, t in enumerate(threshold_overlap):
                    sr_o[seq_idx, t_idx] = np.sum(errCov > t) / (len_all + 1e-16)
                for t_idx, t in enumerate(threshold_error):
                    sr_e[seq_idx, t_idx] = np.sum(errCen <= t) / (len_all + 1e-16)
                valid.append(seq_idx)

            if not valid:
                continue

            valid_o = sr_o[valid]
            valid_o = valid_o[valid_o.sum(axis=1) > 1e-16]
            avg_o = valid_o.mean(axis=0) if len(valid_o) > 0 else np.zeros(len(threshold_overlap))

            valid_e = sr_e[valid]
            valid_e = valid_e[valid_e.sum(axis=1) > 1e-16]
            avg_e = valid_e.mean(axis=0) if len(valid_e) > 0 else np.zeros(len(threshold_error))

            if norm_dst:
                prec_name = 'NormPrecision@0.20'
            else:
                prec_name = 'Precision@20'

            att_results[tracker_name] = {
                'AUC': round(float(avg_o.mean()), 4),
                'Success@0.5': round(float(avg_o[10]), 4),
                prec_name: round(float(avg_e[20]), 4),
                'success_curve': avg_o.tolist(),
                'precision_curve': avg_e.tolist(),
            }

        results[att_name] = {'trackers': att_results, 'num_seqs': len(att_seqs)}

    return results


# ============================================================
# IoU computation per-frame (for IoU plots)
# ============================================================

def compute_iou_per_frame(pred, anno):
    """Compute per-frame IoU between prediction and GT."""
    pred = pred.astype(np.float64)
    anno = anno.astype(np.float64)
    min_len = min(len(pred), len(anno))
    pred = pred[:min_len]
    anno = anno[:min_len]
    return calc_rect_int(pred, anno)


# ============================================================
# File I/O helpers
# ============================================================

def load_txt_rect(filepath):
    """Load a bounding box txt file (supports comma, tab, space delimiters)."""
    try:
        data = np.loadtxt(filepath, delimiter=',')
    except ValueError:
        try:
            data = np.loadtxt(filepath, delimiter='\t')
        except ValueError:
            try:
                data = np.loadtxt(filepath)
            except Exception:
                # Try line by line
                lines = open(filepath).readlines()
                data = []
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    for sep in [',', '\t', ' ']:
                        parts = line.split(sep)
                        if len(parts) >= 4:
                            try:
                                vals = [float(x) for x in parts[:4]]
                                data.append(vals)
                                break
                            except ValueError:
                                continue
                data = np.array(data) if data else np.array([]).reshape(0, 4)
    if data.ndim == 1 and len(data) >= 4:
        data = data.reshape(1, -1)
    return data[:, :4] if data.shape[1] > 4 else data


def load_time_txt(filepath):
    """Load timing data from txt file."""
    try:
        return np.loadtxt(filepath)
    except Exception:
        return np.array([])
