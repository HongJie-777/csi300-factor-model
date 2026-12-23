"""Integrity tests for the raw V4 files, including direct source and strict timing checks."""
import json
import unittest

import numpy as np
import pandas as pd

from scripts.raw_panel_v4 import (CUTOFF, DATA, OUT, PIT, ROOT, SHEETS, asof, load_source, save_csv,
                                  save_json)
from train.raw_v4 import RawPanel


class PanelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = RawPanel(end=None)
        cls.train = RawPanel()
        cls.dates = pd.DatetimeIndex(cls.p.dates)
        cls.data = {}

    def test_date_rules(self):
        fake = pd.DataFrame({
            'code': ['X']*5,
            'id': [10, 20, 30, 40, 50],
            'REPORT_DATE': pd.to_datetime(['2020-06-30', '2020-12-31', '2021-03-31',
                                           '2020-09-30', '2021-06-30']),
            'known_actual': pd.to_datetime(['2021-04-06', '2021-04-09', '2021-04-09',
                                            '2021-04-12', None])})
        test_dates = pd.bdate_range('2021-04-06', '2021-04-13')
        result = asof(fake, test_dates, pd.Index(['X', 'Y']))
        np.testing.assert_array_equal(result[:, 0], [0, 10, 10, 10, 30, 30])
        self.assertFalse(result[:, 1].any())

    def test_inputs(self):
        p = self.p
        self.assertTrue((self.train.dates <= np.datetime64(CUTOFF)).all())
        self.assertEqual(self.train.dates[-1], np.datetime64(CUTOFF))
        self.assertTrue((p.dates[1:] > p.dates[:-1]).all())
        self.assertFalse((p.tradable & ~p.listed).any())
        price, pmask = p.block('price')
        macro, mmask = p.block('macro')
        self.assertEqual(price.shape, (len(p.dates), len(p.codes), 11))
        self.assertEqual(macro.shape, (len(p.dates), 5))
        self.assertFalse(np.any(pmask[~p.listed]))
        np.testing.assert_array_equal(~np.isnan(price), pmask)
        np.testing.assert_array_equal(~np.isnan(macro), mmask)
        np.testing.assert_array_equal(price[:, :, -1] == 1, p.tradable)
        self.assertFalse(price.flags.writeable)
        self.assertTrue(mmask.all())
        self.assertTrue((p.listed & ~p.tradable).any())
        self.assertTrue((~p.listed).any())
        for key in SHEETS:
            for cut in ['2022-09-30', '2023-09-30', CUTOFF]:
                cols = json.loads((ROOT / ('observed_'+cut+'.json')).read_text())[key]
                observed = RawPanel(end=cut).observed_columns(key)
                self.assertEqual(np.array(p.columns[key])[observed].tolist(), cols)

    def test_daily_values_and_source(self):
        p = self.p
        publish = pd.read_parquet(PIT / 'actual_publish.parquet').set_index(['code','REPORT_DATE'])
        for key in SHEETS:
            source, fields, schema = load_source(key, p.codes)
            self.assertEqual(fields, list(p.columns[key]))
            np.testing.assert_array_equal(schema, np.load(ROOT/(key+'_schema.npy')))
            f = pd.read_parquet(ROOT / (key + '_events.parquet'))
            checkcols = ['code', 'source_row']
            s = source.set_index(checkcols).loc[pd.MultiIndex.from_frame(f[checkcols])]
            for c in ['REPORT_DATE', 'NOTICE_DATE', 'UPDATE_DATE', 'CURRENCY', 'ORG_TYPE', 'REPORT_TYPE']:
                pd.testing.assert_series_equal(s[c].reset_index(drop=True), f[c], check_dtype=False)
            values = s[fields].to_numpy(dtype='float64', na_value=np.nan)
            np.testing.assert_equal(values, f[fields].to_numpy(dtype='float64', na_value=np.nan))
            raw = np.vstack([np.full(len(fields), np.nan), values])
            public = publish.reindex(pd.MultiIndex.from_frame(f[['code', 'REPORT_DATE']]))
            known = np.maximum(f.NOTICE_DATE.to_numpy('datetime64[ns]'),
                               public.ACTUAL_PUBLISH_DATE.to_numpy('datetime64[ns]'))
            known[f.CURRENCY.ne('CNY').to_numpy()] = np.datetime64('NaT')
            np.testing.assert_equal(known, f.known_actual.to_numpy('datetime64[ns]'))
            ptr = np.load(ROOT / (key + '_id.npy'))
            ay = np.load(ROOT / (key + '_annual_id.npy'))
            np.testing.assert_equal(f.id.to_numpy(), np.arange(1, len(f)+1))
            # Independent check against every original report for each issuer/day.
            for code, g in f.groupby('code'):
                col = p.codes.index(code)
                periods = g.REPORT_DATE.to_numpy('datetime64[D]')
                order = periods.argsort()
                ids = g.id.to_numpy()[order]
                prior = known[ids-1][None, :] < self.dates.to_numpy('datetime64[ns]')[:, None]
                prior &= p.listed[:, col, None]
                for expected, cond in [(ptr, prior), (ay, prior & (periods[order].astype('datetime64[M]')
                                       .astype(int) % 12 == 11)[None, :])]:
                    rank = np.where(cond, np.arange(1, len(ids)+1), 0).max(axis=1)
                    np.testing.assert_array_equal(expected[:, col], np.r_[0, ids][rank])
            data, mask = p.block(key)
            self.assertEqual(data.shape, ptr.shape + (len(fields),))
            self.assertEqual(data.dtype, np.float64)
            self.assertEqual(mask.dtype, np.bool_)
            losses = 0
            for i in range(0, len(ptr), 32):
                sl = slice(i, i+32)
                original = raw[ptr[sl]]
                np.testing.assert_equal(original, data[sl])
                np.testing.assert_array_equal(mask[sl], ~np.isnan(original))
                # A field present in a previous report can disappear in the next one.
                a = max(1, i)
                b = min(i+32, len(ptr))
                losses += int((mask[a-1:b-1] & ~mask[a:b] & (ptr[a:b, :, None] > 0)).sum())
            self.assertGreater(losses, 0)
            self.assertTrue((ptr[p.listed & ~p.tradable] > 0).any())
            use = ptr[:len(self.train.dates)][self.train.tradable]
            self.data[key] = dict(核对原始行=len(source), 核对面板单元=int(data.size),
                                  样本内有报告股日=int((use>0).sum()), 全期更替后有值变空单元=losses)
            if key == 'balance':
                z = f[f.id.isin(np.unique(use))]
                err = (z.TOTAL_ASSETS - z.TOTAL_LIABILITIES - z.TOTAL_EQUITY).abs() / z.TOTAL_ASSETS.abs()
                self.assertTrue(err.notna().all() and (err < 1e-6).all())
                self.data[key]['样本内最大相对恒等式误差'] = float(err.max())
        save_json(OUT / '逐值核验.json', self.data)
        print(self.data)

    def test_example(self):
        p = self.train
        col = p.codes.index('300750')
        sample = np.array(['2025-03-14', '2025-03-17', '2025-04-15', '2025-04-16'], dtype='datetime64[D]')
        t = p.dates.searchsorted(sample)
        np.testing.assert_array_equal(p.dates[t], sample)
        rows = pd.DataFrame({'交易日': sample, '股票代码': '300750'})
        for name, lab in [('MONETARYFUNDS', '货币资金'), ('ACCOUNTS_RECE', '应收账款'),
                          ('INVENTORY', '存货'), ('ACCOUNTS_PAYABLE','应付账款'),
                          ('DIVIDEND_PAYABLE', '应付股利')]:
            rows[lab+'元'] = p.field('balance', name)[0][t, col]
        rows['独立年报应付股利元'] = p.annual_field('balance','DIVIDEND_PAYABLE')[0][t, col]
        pointer = np.load(ROOT/'balance_id.npy')[t, col]
        f = pd.read_parquet(ROOT/'balance_events.parquet').set_index('id').loc[pointer]
        rows['报告期'] = f.REPORT_DATE.to_numpy()
        rows['可知日'] = f.known_actual.to_numpy()
        self.assertEqual(rows.报告期.dt.strftime('%Y-%m-%d').tolist(),
                         ['2024-09-30', '2024-12-31', '2024-12-31', '2025-03-31'])
        self.assertTrue(pd.notna(rows.应付股利元.iloc[2]) and pd.isna(rows.应付股利元.iloc[3]))
        self.assertEqual(rows.独立年报应付股利元.iloc[3], rows.应付股利元.iloc[2])
        save_csv('宁德时代换报示例', rows)

    def test_no_future_field(self):
        p = self.train
        _, known = p.field('profit', 'PARENT_OCI_OTHER')
        self.assertFalse(known.any())
        self.assertFalse(p.observed_columns('profit')[p.columns['profit'].index('PARENT_OCI_OTHER')])


if __name__ == '__main__':
    unittest.main()
