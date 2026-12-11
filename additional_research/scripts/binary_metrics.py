"""Binary raster metrics with explicit availability and lesion matches."""
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

CROSS = ndi.generate_binary_structure(2, 1)
FULL = ndi.generate_binary_structure(2, 2)


def evaluate(reference, prediction):
    ref, pred = np.asarray(reference, dtype=bool), np.asarray(prediction, dtype=bool)
    if ref.ndim != 2 or ref.shape != pred.shape or not ref.size:
        raise ValueError("Expected nonempty, identically shaped 2-D masks")
    tp = int((ref & pred).sum())
    fp, fn = int(pred.sum()) - tp, int(ref.sum()) - tp
    tn = ref.size - tp - fp - fn
    divide = lambda numerator, denominator: numerator / denominator if denominator else None
    result = dict(tp=tp, fp=fp, fn=fn, tn=tn,
                  iou=tp / (tp + fp + fn) if tp + fp + fn else 1.,
                  dice=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.,
                  precision=divide(tp, tp + fp), recall=divide(tp, tp + fn),
                  specificity=divide(tn, tn + fp))
    both = ref.any() and pred.any()
    one = bool(ref.any() != pred.any())
    result.update(hd95_px=None, boundary_status="defined" if both else "one_empty" if one else "both_empty",
                  normal_false_positive=int(pred.any()) if not ref.any() else None)
    tolerances = (1, 2, 4)
    if both:
        a = ref & ~ndi.binary_erosion(ref, structure=CROSS)
        b = pred & ~ndi.binary_erosion(pred, structure=CROSS)
        ab, ba = ndi.distance_transform_edt(~b)[a], ndi.distance_transform_edt(~a)[b]
        result["hd95_px"] = float(max(np.percentile(ab, 95), np.percentile(ba, 95)))
        for tau in tolerances:
            result[f"nsd_{tau}px"] = float(((ab <= tau).sum() + (ba <= tau).sum()) / (ab.size + ba.size))
    else:
        for tau in tolerances:
            result[f"nsd_{tau}px"] = float(not one)

    ref_labels, nr = ndi.label(ref, structure=FULL)
    pred_labels, npred = ndi.label(pred, structure=FULL)
    matches = []
    if tp:
        shared = ref & pred
        pairs, intersection = np.unique(
            ref_labels[shared].astype(np.int64) * (npred + 1) + pred_labels[shared],
            return_counts=True)
        left, right = pairs // (npred + 1), pairs % (npred + 1)
        ref_area, pred_area = np.bincount(ref_labels.ravel()), np.bincount(pred_labels.ravel())
        scores = intersection / (ref_area[left] + pred_area[right] - intersection)
        eligible = scores >= 0.5
        left, right, scores = left[eligible] - 1, right[eligible] - 1, scores[eligible]
        dummy = np.arange(nr)
        graph = coo_matrix(
            (np.r_[2 - scores, np.full(nr, min(nr, npred) + 3)],
             (np.r_[left, dummy], np.r_[right, npred + dummy])),
            shape=(nr, npred + nr)).tocsr()
        rows, cols = min_weight_full_bipartite_matching(graph)
        ious = dict(zip(zip(left, right), scores))
        matches = [(int(i + 1), int(j + 1), float(ious[i, j]))
                   for i, j in zip(rows, cols) if j < npred]
    count = len(matches)
    result.update(lesion_tp=count, lesion_fp=npred - count, lesion_fn=nr - count,
                  lesion_precision=divide(count, npred), lesion_recall=divide(count, nr),
                  lesion_f1=divide(2 * count, nr + npred), matches=matches)
    return result
