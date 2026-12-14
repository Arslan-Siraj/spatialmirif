"""Read and validate the standardized section-level dataset files."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

IDENTITY = ['patch_id', 'sample', 'label', 'x0', 'y0', 'x1', 'y1', 'patch_size', 'plaque_id']


def read_json(path):
    obj = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(obj, dict):
        raise ValueError(f'Expected JSON object: {path}')
    return obj


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(path, hash_contents=True):
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f'Expected a file: {path}')
    before = path.stat()
    digest = sha256_file(path) if hash_contents else None
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f'Input changed while being read: {path}')
    return dict(path=str(path), size_bytes=after.st_size, modified_ns=after.st_mtime_ns, sha256=digest)


def verify_fingerprint(record, verify_hashes=False):
    path = Path(record['path'])
    st = path.stat()
    if (st.st_size, st.st_mtime_ns) != (int(record['size_bytes']), int(record['modified_ns'])):
        raise ValueError(f'Frozen source changed: {path}')
    if verify_hashes:
        if not record.get('sha256'):
            raise ValueError(f'No frozen SHA-256 available: {path}')
        if sha256_file(path) != record['sha256']:
            raise ValueError(f'Frozen source checksum mismatch: {path}')


def integers(values, name):
    a = pd.to_numeric(values, errors='raise').to_numpy(dtype=float)
    if not np.isfinite(a).all() or not np.equal(a, np.floor(a)).all() or np.any(np.abs(a) >= 2**53):
        raise ValueError(f'Expected exact integer {name}')
    return a.astype(np.int64)


def canonical_index(path, sample, patch_shape):
    # Keep identifiers as strings, including leading zeroes.
    df = pd.read_csv(path, dtype={'patch_id': str, 'sample': str, 'sample_name': str})
    if 'sample' not in df and 'sample_name' in df:
        df['sample'] = df['sample_name']
    if 'sample_name' in df and not df['sample_name'].eq(sample).all():
        raise ValueError(f'{sample}: sample_name mismatch in {path}')
    if 'label' not in df and 'training_label' in df:
        df['label'] = df['training_label']
    if 'plaque_id' not in df and 'source_if_label' in df:
        df['plaque_id'] = df['source_if_label']
    missing = set(IDENTITY) - set(df)
    if missing:
        raise ValueError(f'{sample}: missing index columns {sorted(missing)} in {path}')
    if df.empty or df.patch_id.isna().any() or not df.patch_id.str.strip().ne('').all() or not df.patch_id.is_unique:
        raise ValueError(f'{sample}: empty/duplicate patch IDs')
    if not df['sample'].eq(sample).all():
        raise ValueError(f'{sample}: sample mismatch in {path}')
    for key in ('label', 'x0', 'y0', 'x1', 'y1', 'patch_size'):
        df[key] = integers(df[key], key)
    h, w = patch_shape
    if h != w or not ((df.x0 >= 0) & (df.y0 >= 0) & (df.x1-df.x0 == w) &
                       (df.y1-df.y0 == h) & (df.patch_size == w)).all():
        raise ValueError(f'{sample}: inconsistent patch coordinates/size')
    if set(df.label) != {0, 1}:
        raise ValueError(f'{sample}: both binary patch classes required')
    if 'training_label' in df and not np.array_equal(integers(df.training_label, 'training_label'), df.label):
        raise ValueError(f'{sample}: label columns disagree')
    pos = df.label.eq(1)
    ids = integers(df.loc[pos, 'plaque_id'], 'positive plaque_id')
    if (ids <= 0).any():
        raise ValueError(f'{sample}: positive plaque ID must be > 0')
    if 'source_if_label' in df and not np.array_equal(integers(df.loc[pos, 'source_if_label'], 'source_if_label'), ids):
        raise ValueError(f'{sample}: plaque IDs disagree')
    # Negative IDs must not identify an accepted plaque.
    neg_ids = pd.to_numeric(df.loc[~pos, 'plaque_id'], errors='raise').dropna()
    if not neg_ids.isin([0, -1]).all():
        raise ValueError(f'{sample}: unexpected negative plaque ID')
    df['plaque_id'] = pd.Series(pd.NA, index=df.index, dtype='Int64')
    df.loc[pos, 'plaque_id'] = ids
    return df


def compare_identity(a, b, context):
    try:
        pd.testing.assert_frame_equal(a[IDENTITY].reset_index(drop=True),
                                      b[IDENTITY].reset_index(drop=True), check_dtype=False)
    except AssertionError as exc:
        raise ValueError(f'Patch identity/order mismatch: {context}') from exc


def load_representation(files, sample):
    """Check only the structure and alignment of already validated source files."""
    files = {k: Path(v) for k, v in files.items()}
    X = np.load(files['cube'], mmap_mode='r', allow_pickle=False)
    axis = np.load(files['axis'], allow_pickle=False)
    y = np.load(files['labels'], allow_pickle=False)
    if X.ndim != 4 or min(X.shape) < 1 or X.dtype.kind != 'f':
        raise ValueError(f'{sample}: expected floating (N,H,W,C) cube')
    if axis.ndim != 1 or axis.dtype.kind not in 'fiu' or len(axis) != X.shape[-1] or not np.isfinite(axis).all():
        raise ValueError(f'{sample}: invalid spectral axis')
    dx = np.diff(axis.astype(float))
    if not (np.all(dx > 0) or np.all(dx < 0)):
        raise ValueError(f'{sample}: spectral axis must be strictly monotonic')
    idx = canonical_index(files['index'], sample, X.shape[1:3])
    if y.shape != (len(X),) or len(idx) != len(X) or not np.array_equal(y, idx.label.to_numpy()):
        raise ValueError(f'{sample}: labels, index and cube disagree')
    return dict(files=files, index=idx, axis=axis, shape=tuple(X.shape), dtype=str(X.dtype))


def read_positive_ids(path):
    """Read the already-projected Workflow 3 plaque-ID mask, without resampling."""
    import SimpleITK as sitk
    image = sitk.ReadImage(str(path))
    a = sitk.GetArrayFromImage(image)
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 2 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError('Expected scalar 2D/single-slice MIR plaque-ID image')
    if not np.issubdtype(a.dtype, np.integer) or (a < 0).any():
        raise ValueError('Accepted original IDs must be nonnegative integers')
    return a
