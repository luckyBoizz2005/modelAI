"""Per-sample binary segmentation metrics, including explicit empty cases."""
"Tinh toan cac chi so danh gia"
import numpy as np


def segmentation_metrics(prediction, target, grid=None):
    p, t = np.asarray(prediction), np.asarray(target)
    def binary(a):
        if a.dtype.kind in "biu" and a.size:
            return a.min() >= 0 and a.max() <= 1
        return np.all((a == 0) | (a == 1))

    if p.ndim != 3 or p.shape != t.shape or not binary(p) or not binary(t):
        raise ValueError("Metrics expect matching binary XYZ masks")
    p, t = p.astype(bool), t.astype(bool)
    npred, ntrue = int(p.sum()), int(t.sum())
    tp = int(np.count_nonzero(p & t))
    both_empty = npred == ntrue == 0
    result = {"dice": 1.0 if both_empty else 2*tp/(npred+ntrue),
              "iou": 1.0 if both_empty else tp/(npred+ntrue-tp),
              "precision": tp/npred if npred else (1.0 if both_empty else 0.0),
              "recall": tp/ntrue if ntrue else (1.0 if both_empty else 0.0),
              "predicted_voxels": npred, "target_voxels": ntrue,
              "prediction_empty": npred == 0, "target_empty": ntrue == 0}
    spacing = np.asarray(grid["spacing"] if grid else (1, 1, 1), dtype=float)
    unit = grid["coordinate_unit"] if grid else "voxel"
    result["position_unit"] = unit
    result["centroid_defined"] = bool(npred and ntrue)
    pi, ti = np.argwhere(p), np.argwhere(t)
    for axis, name in enumerate(("x", "y", "z")):
        delta = float((pi[:, axis].mean()-ti[:, axis].mean())*spacing[axis]) if npred and ntrue else None
        result[f"centroid_{name}_offset"] = delta
        result[f"centroid_{name}_error"] = abs(delta) if delta is not None else None
    result["centroid_distance"] = (float(np.linalg.norm((pi.mean(0)-ti.mean(0))*spacing))
                                   if npred and ntrue else None)
    # Empty masks have height 0; centroid remains undefined.
    ph = float((np.ptp(pi[:, 2])+1)*spacing[2]) if npred else 0.0
    th = float((np.ptp(ti[:, 2])+1)*spacing[2]) if ntrue else 0.0
    result.update(predicted_height_z=ph, target_height_z=th,
                  height_z_offset=ph-th, height_z_error=abs(ph-th))
    return result


def summarize(rows):
    if not rows:
        return {"samples": 0}
    fields = ("dice", "iou", "precision", "recall", "centroid_x_error", "centroid_y_error",
              "centroid_z_error", "centroid_distance")
    result = {"samples": len(rows), "aggregation": "arithmetic_mean_per_sample"}
    for field in fields:
        values = [r[field] for r in rows if r.get(field) is not None]
        result[field] = float(np.mean(values)) if values else None
        result[field + "_defined_samples"] = len(values)
    height_errors = [r["height_z_error"] for r in rows if r.get("height_z_error") is not None]
    height_mae = float(np.mean(height_errors)) if height_errors else None
    height_rmse = float(np.sqrt(np.mean(np.square(height_errors)))) if height_errors else None
    result.update(height_z_error=height_mae, height_z_error_defined_samples=len(height_errors),
                  height_z_mae=height_mae, height_z_rmse=height_rmse)
    result.update(centroid_undefined_samples=sum(not r["centroid_defined"] for r in rows),
                  both_empty_samples=sum(r["prediction_empty"] and r["target_empty"] for r in rows),
                  prediction_empty_samples=sum(r["prediction_empty"] for r in rows),
                  target_empty_samples=sum(r["target_empty"] for r in rows),
                  position_unit=rows[0]["position_unit"])
    return result
