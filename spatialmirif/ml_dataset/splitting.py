"""Frozen section/group splits. No model fitting or spectral transformation."""
import numpy as np
import pandas as pd


def make_splits(index, settings, fixed=None):
    group = settings['group_by']
    if group not in ('section_id', 'slide_id'):
        raise ValueError('group_by must be section_id or slide_id')
    n = settings['n_splits']
    test_sections = set(settings['independent_test_sections'])
    sections = index[['section_id','slide_id']].drop_duplicates().reset_index(drop=True)
    if not sections.section_id.is_unique:
        raise ValueError('Section metadata is inconsistent')
    if not test_sections or not test_sections <= set(sections.section_id):
        raise ValueError('Independent test sections must be nonempty and exist in the dataset')
    if sections[group].isna().any() or sections[group].astype(str).str.strip().eq('').any():
        raise ValueError(f'All sections require {group} for grouping')
    is_test = sections.section_id.isin(test_sections)
    dev = sections.loc[~is_test]
    test = sections.loc[is_test]
    if set(dev[group]) & set(test[group]):
        raise ValueError(f'{group} crosses development and independent test')
    if dev[group].nunique() < n:
        raise ValueError(f'Only {dev[group].nunique()} development groups for {n} folds')
    mask = ~index.section_id.isin(test_sections)
    di = index.loc[mask]
    if fixed is None:
        from sklearn.model_selection import StratifiedGroupKFold
        cv = StratifiedGroupKFold(n_splits=n, shuffle=settings['shuffle'],
                                  random_state=settings['random_seed'] if settings['shuffle'] else None)
        fixed = {str(fold): sorted(di.iloc[v].section_id.unique()) for fold,(_,v) in enumerate(
            cv.split(np.zeros(len(di), dtype=np.int8), di.label, di[group]), 1)}
    if set(fixed) != {str(f) for f in range(1,n+1)}:
        raise ValueError('Fixed fold keys must be 1 through n_splits')
    fold_map = {}
    for f, members in fixed.items():
        if not isinstance(members,list) or not members:
            raise ValueError(f'Empty or invalid validation fold {f}')
        for s in members:
            if s in fold_map or s not in set(dev.section_id):
                raise ValueError(f'Duplicate or nondevelopment section in fixed folds: {s}')
            fold_map[s] = int(f)
    if set(fold_map) != set(dev.section_id):
        raise ValueError('Fixed folds must cover every development section exactly once')
    sections['role'] = np.where(is_test, 'independent_test', 'development')
    sections['cv_fold'] = sections.section_id.map(fold_map).astype('Int64')
    index = index.copy()
    index['role'] = np.where(mask, 'development', 'independent_test')
    index['cv_fold'] = index.section_id.map(fold_map).astype('Int64')
    ti = np.flatnonzero(~mask.to_numpy())
    def check_classes(ids, context):
        if set(index.iloc[ids].label) != {0,1}:
            raise ValueError(f'Both classes required: {context}')
    check_classes(ti,'independent test')
    folds = {}
    summaries = []
    for f in range(1,n+1):
        vm = index.cv_fold.eq(f).fillna(False).to_numpy(dtype=bool)
        v = np.flatnonzero(vm)
        t = np.flatnonzero(mask.to_numpy() & ~vm)
        a,b = index.iloc[t],index.iloc[v]
        if set(a[group]) & set(b[group]):
            raise ValueError(f'Fold {f}: {group} overlap')
        check_classes(t,f'fold {f} train'); check_classes(v,f'fold {f} validation')
        folds[f] = (t,v)
        summaries.append(dict(fold=f, train_sections=';'.join(sorted(a.section_id.unique())),
                              validation_sections=';'.join(sorted(b.section_id.unique())),
                              train_patches=len(t), validation_patches=len(v),
                              train_positive_patches=int(a.label.sum()), validation_positive_patches=int(b.label.sum()),
                              validation_positive_fraction=float(b.label.mean())))
    if not np.array_equal(np.sort(np.concatenate([v for _,v in folds.values()])), np.flatnonzero(mask.to_numpy())):
        raise AssertionError('Development validation coverage is not exactly once')
    return index,sections,ti,folds,pd.DataFrame(summaries)
