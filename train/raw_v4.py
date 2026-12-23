"""Read-only raw blocks. Default view stops at the in-sample boundary."""
import json
from pathlib import Path

import numpy as np


class RawPanel:
    def __init__(self, end='2025-12-31', start='2021-01-01', root=None):
        self.root = Path(root) if root else Path(__file__).resolve().parents[1] / 'data/raw_v4'
        axes = json.loads((self.root / 'axes.json').read_text(encoding='utf8'))
        self.codes = tuple(axes['codes'])
        self.columns = {k: tuple(v) for k, v in axes['columns'].items()}
        dates = np.array(axes['dates'], dtype='datetime64[D]')
        self.rows = slice(dates.searchsorted(np.datetime64(start)),
                          dates.searchsorted(np.datetime64(end), side='right') if end else None)
        self.dates = dates[self.rows]
        if not len(self.dates):
            raise ValueError('No trading dates in requested interval')
        self.listed = self._read('listed')
        self.tradable = self._read('tradable')

    def _read(self, name):
        return np.load(self.root / (name + '.npy'), mmap_mode='r', allow_pickle=False)[self.rows]

    def block(self, name):
        """Values and observed mask. Macro is [T,F], all other blocks [T,N,F]."""
        if name not in self.columns:
            raise KeyError(name)
        return self._read(name), self._read(name + '_valid')

    def field(self, name, field):
        i = self.columns[name].index(field)
        x, mask = self.block(name)
        return x[..., i], mask[..., i]

    def annual_field(self, name, field):
        """Optional last annual filing, kept separate from the latest-period block."""
        if name not in ('balance', 'profit', 'cashflow') or field not in self.columns[name]:
            raise KeyError((name, field))
        import pandas as pd
        events = pd.read_parquet(self.root / (name + '_events.parquet'), columns=['id', field])
        values = np.empty(len(events) + 1, dtype='float64')
        values[0] = np.nan
        values[events.id.to_numpy()] = events[field].to_numpy(dtype='float64', na_value=np.nan)
        x = values[self._read(name + '_annual_id')]
        return x, ~np.isnan(x)

    def observed_columns(self, name):
        """Restrict to columns observed within THIS training window, retaining actual zeros."""
        _, valid = self.block(name)
        if name == 'macro':
            return valid.any(axis=0)
        seen = np.zeros(valid.shape[-1], dtype=bool)
        for t in range(0, len(valid), 32):
            s = slice(t, t+32)
            seen |= valid[s][self.tradable[s]].any(axis=0)
        return seen
