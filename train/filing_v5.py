"""Read the audited subset of CNINFO filings, without mutating the V4 arrays."""
import numpy as np
import pandas as pd
from train.raw_v4 import RawPanel


class FilingSample:
    """Sparse audit sample only. Sampling was retrospective. Do not use it as a training universe."""

    def __init__(self, start='2021-01-01', end='2025-12-31'):
        self.panel = RawPanel(start=start, end=end)
        self.dates = self.panel.dates
        self.codes = self.panel.codes
        self.records = pd.read_parquet(self.panel.root.parent/'filings_v5'/'versions.parquet')
        self.records = self.records[self.records.known < pd.Timestamp(self.dates[-1])].copy()
        self.records.sort_values('known', inplace=True)
        for t, group in self.records.groupby('table'):
            events = pd.read_parquet(self.panel.root/(t+'_events.parquet'),
                                     columns=['id','code','REPORT_DATE','known_actual']).set_index('id')
            f = events.loc[group.event_id]
            if not (np.array_equal(f.code, group.code) and np.array_equal(f.REPORT_DATE,group.period)
                    and (f.known_actual.to_numpy() <= group.known.to_numpy()).all()):
                raise ValueError('V4 ledger changed. Recheck filings before use.')

    def field(self, table, field, *, annual=False, original_only=False):
        """Return [date,code] values and validity. An unaudited entry stays NaN.

        By default include explicit reissues strictly after their publication dates.
        Comparison columns of later statements are never used to rewrite the past.
        """
        if table not in ('balance','profit','cashflow') or field not in self.panel.columns[table]:
            raise KeyError((table,field))
        ptr = self.panel._read(table + ('_annual_id' if annual else '_id'))
        result = np.full(ptr.shape, np.nan)
        subset = self.records[(self.records.table == table) & (self.records.field == field)]
        for row in subset.itertuples():
            if original_only and row.version != '首次披露':
                continue
            col = self.codes.index(row.code)
            active = (ptr[:,col] == row.event_id) & (self.dates > np.datetime64(row.known))
            result[active, col] = row.value
        return result, np.isfinite(result)

    def by_period(self, code, period, table, field, date):
        """Retrieve a historical period as known on a specified trading day in the view."""
        date = np.datetime64(date,'D')
        t = self.dates.searchsorted(date)
        if t >= len(self.dates) or self.dates[t] != date:
            raise ValueError('Not a trading date in this view')
        if not self.panel.listed[t, self.codes.index(code)]:
            return np.nan
        x = self.records
        q = x[(x.code==code) & (x.period==pd.Timestamp(period)) & (x.table==table) &
              (x.field==field) & (x.known < pd.Timestamp(date))]
        return np.nan if q.empty else float(q.iloc[-1].value)
