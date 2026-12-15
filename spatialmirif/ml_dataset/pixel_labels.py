"""Conservative IF supervision on the existing MIR grid; preserve all occurrences."""
import numpy as np

PIXEL_LABEL_POLICY = 'all_patch_occurrences'


def build_pixel_labels(index, accepted, patch_shape):
    """Return complete per-patch targets and counts, trusting upstream eligibility/QC.

    Overlapping windows retain their original valid supervision independently.
    No pixel ownership, deduplication, sampling or spectral processing is performed.
    """
    accepted = np.asarray(accepted)
    if accepted.ndim != 2 or accepted.dtype.kind not in 'iu' or (accepted < 0).any():
        raise ValueError('Expected a nonnegative integer 2D plaque-ID mask')
    H, W = accepted.shape
    h, w = patch_shape
    targets = np.full((len(index), h, w), -1, dtype=np.int8)
    for i, row in enumerate(index.itertuples(index=False)):
        x0,y0,x1,y1 = map(int,(row.x0,row.y0,row.x1,row.y1))
        if not (0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H and x1-x0 == w and y1-y0 == h):
            raise ValueError(f'Out-of-grid patch: {row.patch_id}')
        ids = accepted[y0:y1,x0:x1]
        if row.label == 1:
            if not np.any(ids == int(row.plaque_id)):
                raise ValueError(f'Positive patch lacks target plaque ID: {row.patch_id}')
            targets[i][ids > 0] = 1
        elif row.label == 0:
            if np.any(ids > 0):
                raise ValueError(f'Negative patch overlaps accepted plaque: {row.patch_id}')
            targets[i].fill(0)
        else:
            raise ValueError(f'Invalid patch label: {row.patch_id}')
    pos, neg = int((targets==1).sum()), int((targets==0).sum())
    if not pos or not neg:
        raise ValueError('Both supervised pixel classes required')
    counts = dict(n_patches=len(index), n_positive_pixels=pos, n_negative_pixels=neg,
                  n_ignored_patch_pixels=int((targets==-1).sum()),
                  positive_fraction_of_labeled_pixels=pos/(pos+neg))
    return targets, counts
