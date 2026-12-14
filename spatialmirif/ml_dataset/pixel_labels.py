"""Conservative IF supervision on the existing MIR grid (no resampling)."""
import numpy as np


def build_pixel_labels(index, accepted, patch_shape):
    """Return final unique targets and counts; trust upstream patch eligibility/QC."""
    accepted = np.asarray(accepted)
    if accepted.ndim != 2 or accepted.dtype.kind not in 'iu' or (accepted < 0).any():
        raise ValueError('Expected a nonnegative integer 2D plaque-ID mask')
    H, W = accepted.shape
    h, w = patch_shape
    unique = np.full((len(index), h, w), -1, dtype=np.int8)
    owned = np.zeros((H, W), dtype=bool)
    before = {0: 0, 1: 0}
    for label in (1, 0):
        for i in np.flatnonzero(index.label.to_numpy() == label):
            row = index.iloc[i]
            x0,y0,x1,y1 = map(int,(row.x0,row.y0,row.x1,row.y1))
            if not (0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H and x1-x0 == w and y1-y0 == h):
                raise ValueError(f'Out-of-grid patch: {row.patch_id}')
            ys,xs = slice(y0,y1),slice(x0,x1)
            ids = accepted[ys,xs]
            if label == 1:
                if not np.any(ids == int(row.plaque_id)):
                    raise ValueError(f'Positive patch lacks target plaque ID: {row.patch_id}')
                candidate = ids > 0  # accepted plaque pixels only; surrounding tissue ignored
            else:
                if np.any(ids > 0):
                    raise ValueError(f'Negative patch overlaps accepted plaque: {row.patch_id}')
                # Final candidate-negative patches already passed eligibility and spectral QC.
                candidate = np.ones((h,w), dtype=bool)
            before[label] += int(candidate.sum())
            claim = candidate & ~owned[ys,xs]
            unique[i][claim] = label
            owned[ys,xs][claim] = True
    pos, neg = int((unique==1).sum()), int((unique==0).sum())
    if not pos or not neg:
        raise ValueError('Both supervised pixel classes required')
    counts = dict(n_patches=len(index), n_positive_pixels=pos, n_negative_pixels=neg,
                  n_ignored_patch_pixels=int((unique==-1).sum()),
                  n_overlapping_supervised_candidates_dropped=before[1]+before[0]-pos-neg,
                  positive_pixels_before=before[1], negative_pixels_before=before[0],
                  ignored_pixels_before=unique.size-before[1]-before[0],
                  positive_fraction_of_labeled_pixels=pos/(pos+neg))
    return unique, counts
