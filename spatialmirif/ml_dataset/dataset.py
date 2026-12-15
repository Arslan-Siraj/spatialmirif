"""Model-independent, memory-mapped access to a frozen referenced dataset."""
from pathlib import Path
import numpy as np
import pandas as pd
from .validation import read_json, verify_fingerprint, sha256_file


class MIRDataset:
    """Load referenced section-level cubes without materializing a combined cube.

    ``get_split`` returns a sequence of (spectrum/patch, target) pairs. The
    default target is the patch label. ``pixel_mask`` returns a per-patch target mask; ``pixel`` returns each
    supervised pixel occurrence, including overlapping coordinates in new datasets.
    Legacy schema-v3 datasets retain their stored masks until regenerated.
    No training framework is required. Source files must be kept unchanged.
    """
    def __init__(self, dataset_dir, representation=None, *, verify_hashes=False):
        self.root = Path(dataset_dir).expanduser().resolve()
        if read_json(self.root/'run_status.json').get('status') != 'success':
            raise ValueError('Dataset is not complete')
        self.metadata = read_json(self.root/'dataset_metadata.json')
        if self.metadata.get('schema_version')!=3:
            raise ValueError('Expected compact Workflow 6 schema version 3 dataset')
        if representation is None: representation=self.metadata['representation']
        if representation != self.metadata['representation']:
            raise ValueError(f'Unknown representation: {representation}')
        self.representation = representation
        # All frozen output indices/targets and source identities are checked.
        frozen = read_json(self.root/'run_status.json')['frozen_files']
        for rec in frozen:
            p = (self.root/rec['relative_path']).resolve()
            if self.root not in p.parents:
                raise ValueError('Invalid frozen path')
            if p.stat().st_size != int(rec['size_bytes']) or sha256_file(p) != rec['sha256']:
                raise ValueError(f'Frozen source/output changed: {p}')
        self.index = pd.read_csv(self.root/'patch_index.csv', dtype={'section_id':str, 'patch_id':str})
        self.labels = self.index.label.to_numpy(dtype=np.int8)
        self.wavenumbers = np.load(self.root/'wavenumbers_cm1.npy', allow_pickle=False)
        if not np.array_equal(self.index.global_index.to_numpy(), np.arange(len(self.index))) or not np.array_equal(self.labels,self.index.label):
            raise ValueError('Frozen dataset index/labels disagree')
        sources = pd.DataFrame(self.metadata['sections'])
        src = sources.loc[sources.representation.eq(representation)]
        if not src.section_id.is_unique or set(src.section_id) != set(self.index.section_id):
            raise ValueError('Source table/section index mismatch')
        self._sources = src.set_index('section_id').to_dict('index')
        provenance = self.metadata['source_provenance']
        # Only selected representation source records are needed for access.
        self._cube_records = {}
        for s,record in self._sources.items():
            matches = [r for r in provenance if r['path']==record['cube_path'] and r['kind']=='cube']
            if not matches:
                raise ValueError(f'Missing source cube fingerprint: {s}')
            rec = matches[0]
            verify_fingerprint(rec, verify_hashes=verify_hashes)
            self._cube_records[s] = rec
        self._cubes = {}
        self._masks = {}

    def __len__(self):
        return len(self.index)

    def _cube(self, section):
        if section not in self._cubes:
            verify_fingerprint(self._cube_records[section])
            x = np.load(self._sources[section]['cube_path'],mmap_mode='r',allow_pickle=False)
            n = int(self._sources[section]['n_patches'])
            if x.shape != (n,*self.metadata['patch_shape'],len(self.wavenumbers)):
                raise ValueError(f'Frozen cube shape changed: {section}')
            self._cubes[section] = x
        return self._cubes[section]

    def _mask(self, section):
        if section not in self._masks:
            self._masks[section] = np.load(self.root/'pixel_labels'/f'{section}.npy',mmap_mode='r',allow_pickle=False)
        return self._masks[section]

    def __getitem__(self, i):
        row = self.index.iloc[int(i)]
        return self._cube(row.section_id)[int(row.local_index)], int(row.label)

    def __getstate__(self):
        # Reopen mappings in worker processes instead of serializing cube values.
        return {**self.__dict__, '_cubes':{}, '_masks':{}}

    def get_split(self, fold=None, split='train', target='patch'):
        if target not in ('patch','pixel_mask','pixel'):
            raise ValueError('target must be patch, pixel_mask or pixel')
        if target != 'patch' and not self.metadata['pixel_supervision']:
            raise ValueError('Pixel supervision was disabled')
        if split == 'independent_test':
            if fold is not None:
                raise ValueError('Independent test is not part of any fold')
            key = 'independent_test'
        elif split == 'development':
            if fold is not None:
                raise ValueError('Full development split does not take a fold')
            key = 'development'
        elif split in ('train','validation'):
            if type(fold) is not int or not 1 <= fold <= self.metadata['n_splits']:
                raise ValueError('Specify a valid fold')
            key = f'fold_{fold:02d}_{split}'
        else:
            raise ValueError(f'Unknown split: {split}')
        with np.load(self.root/'splits.npz',allow_pickle=False) as splits: idx = splits[key]
        return MIRDatasetSplit(self,idx,target)


class MIRDatasetSplit:
    """Read-only sequence for a particular frozen split and target type."""
    def __init__(self, dataset, indices, target):
        self.dataset = dataset
        self.indices = indices
        self.target = target
        self._pixels = None
        if target == 'pixel':
            blocks = []
            rows = dataset.index.iloc[indices]
            for s,sub in rows.groupby('section_id',sort=False):
                # Splits comprise entire sections, not subsets of a section.
                mapping = sub.set_index('local_index').global_index
                mask=dataset._mask(s)
                p,y,x=np.where(mask>=0);labels=mask[p,y,x]
                g=mapping.reindex(p)
                if g.isna().any(): raise ValueError('Pixel split does not include the full section')
                blocks.append(np.column_stack([g.to_numpy(dtype=np.int64),y,x,labels]))
            self._pixels = np.concatenate(blocks,axis=0) if blocks else np.empty((0,4),dtype=np.int64)

    @property
    def pixel_index(self):
        """For target='pixel', columns are global patch index, local y, local x, label."""
        if self._pixels is None:
            raise ValueError('pixel_index is available only for target=pixel')
        view = self._pixels.view()
        view.flags.writeable = False
        return view

    def __len__(self):
        return len(self._pixels) if self._pixels is not None else len(self.indices)

    def __getitem__(self, i):
        if self.target == 'pixel':
            g,y,x,label = self._pixels[i]
            row = self.dataset.index.iloc[g]
            return self.dataset._cube(row.section_id)[int(row.local_index),y,x,:], int(label)
        g = int(self.indices[i])
        patch,label = self.dataset[g]
        if self.target == 'pixel_mask':
            row = self.dataset.index.iloc[g]
            return patch,self.dataset._mask(row.section_id)[int(row.local_index)]
        return patch,label
