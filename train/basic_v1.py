"""Name-based data access only. All blocks share RawPanel's dates and codes."""
import json

import numpy as np

from train.raw_v4 import RawPanel


class BasicPanel(RawPanel):
    def __init__(self, end='2025-12-31', start='2021-01-01', root=None):
        super().__init__(end=end, start=start, root=root)
        self.basic_root = self.root.parent / 'basic_v1'
        meta = json.loads((self.basic_root / 'axes.json').read_text(encoding='utf8'))
        master = json.loads((self.root / 'axes.json').read_text(encoding='utf8'))
        if any(meta[k] != master[k] for k in ('dates', 'codes', 'in_sample_end')):
            raise ValueError('Rebuild basic_v1 against the current raw_v4 snapshot')
        self.extra = {k: tuple(v) for k, v in meta['columns'].items()}
        self.columns.update(self.extra)
        self.groups = {k: tuple(v) for k, v in meta['groups'].items()}
        self.float_share_discrepancy = self._sidecar('float_share_discrepancy')

    def _sidecar(self, key):
        return np.load(self.basic_root / (key + '.npy'), mmap_mode='r', allow_pickle=False)[self.rows]

    def block(self, name):
        if name in self.extra:
            return self._sidecar(name), self._sidecar(name + '_valid')
        return super().block(name)

    def select(self, names):
        """Return [T,N,K] values and masks for an ordered list of manual indicators."""
        names = tuple(names)
        if not names or len(set(names)) != len(names):
            raise ValueError('Specify one or more unique feature names')
        columns = [self.extra['features'].index(k) for k in names]
        x, mask = self.block('features')
        return x[:, :, columns], mask[:, :, columns]
