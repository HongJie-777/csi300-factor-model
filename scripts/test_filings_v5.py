"""Test the archived V5 study, including period-specific replay and a strict disclosure cutoff."""
import unittest
import numpy as np
import pandas as pd

from scripts.filing_sources_v5 import OUT,ROOT
from train.filing_v5 import FilingSample


class FilingValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = FilingSample()
        cls.f = pd.read_parquet(ROOT/'audit.parquet')

    def test_original_overlay(self):
        # Confirm every sampled original figure is actually returned on its first day.
        p = self.api
        for (table,field), group in self.f.groupby(['table','field']):
            vals,mask = p.field(table,field)
            self.assertTrue(np.array_equal(mask,np.isfinite(vals)))
            for r in group.itertuples():
                c = p.codes.index(r.code)
                i = p.dates.searchsorted(np.datetime64(r.first_used))
                self.assertEqual(vals[i,c],r.original,(r.code,r.period,field))
            # A different stock with no audit history must never pick up a V4 value.
            self.assertFalse(mask[:,p.codes.index('600519')].any())

    def test_known_amendment(self):
        p = self.api
        def get(date):
            return p.by_period('300442','2024-03-31','profit','OPERATE_INCOME',date)
        self.assertTrue(np.isnan(get('2024-04-26')))
        self.assertEqual(get('2024-04-29'),1242260262.53)
        self.assertEqual(get('2025-04-24'),1242260262.53)
        self.assertEqual(get('2025-04-25'),986822300.97)
        # Releasing old corrected quarters together with the annual report never
        # displaces the newer report, which is outside the audited sample.
        i=p.dates.searchsorted(np.datetime64('2025-04-25'))
        self.assertFalse(p.field('profit','OPERATE_INCOME')[1][i,p.codes.index('300442')])

    def test_out_of_sample_revision(self):
        p = self.api
        self.assertEqual(str(p.dates[-1]),'2025-12-31')
        self.assertFalse((p.records.known.dt.year > 2025).any())
        with self.assertRaises(ValueError):
            p.by_period('000858','2025-03-31','balance','TOTAL_ASSETS','2026-05-06')
        ext=FilingSample(end=None)
        def get(date):
            return ext.by_period('000858','2025-03-31','balance','TOTAL_ASSETS',date)
        self.assertEqual(get('2026-04-30'),197980160530.01)
        self.assertEqual(get('2026-05-06'),202449964854.81)
        self.assertEqual(p.by_period('000858','2025-03-31','profit','PARENT_NETPROFIT','2025-12-31'),
                         14860265752.48)

    def test_annual_and_comparatives(self):
        p = self.api
        vals,mask = p.field('profit','PARENT_NETPROFIT',annual=True)
        col=p.codes.index('601628')
        i=p.dates.searchsorted(np.datetime64('2023-04-03'))
        self.assertTrue(mask[i,col])
        self.assertEqual(vals[i,col],32082000000)
        self.assertEqual(p.by_period('601628','2022-12-31','profit','PARENT_NETPROFIT','2025-12-31'),
                         32082000000)
        self.assertEqual(p.by_period('000001','2024-09-30','profit','NETPROFIT','2024-10-22'),
                         39729000000)

    def test_comparison_and_reconciliation(self):
        f=self.f
        self.assertEqual(f.original_doc.nunique(),29)
        self.assertEqual(f.code.nunique(),8)
        self.assertEqual(f.template.nunique(),4)
        self.assertFalse(f.duplicated(['code','period','table','field']).any())
        self.assertEqual(f.status.value_counts().to_dict(),
                         {'原值一致':214,'命中后续更正或重述':144,'后表精度内':17})
        affected=f[f.status.eq('命中后续更正或重述')]
        self.assertEqual(affected.original_doc.nunique(),11)
        self.assertEqual(affected.code.nunique(),5)
        self.assertTrue((affected.last_used <= affected.later_date).all())
        close=np.isclose(affected.snapshot,affected.later,rtol=0,atol=.00001)
        self.assertEqual(int(close.sum()),142)
        self.assertEqual(set(affected.loc[~close,'field']),{'BASIC_EPS','DILUTED_EPS'})
        self.assertTrue((affected.loc[~close,'snapshot'].round(3)==affected.loc[~close,'later']).all())
        self.assertTrue((f[f.code=='002463'].status=='原值一致').all())
        d=pd.read_csv(OUT/'抽查股日.csv')
        self.assertFalse(d.duplicated(['date','code']).any())
        self.assertEqual(int(d.changed.sum()),int(affected.different_days.sum()))
        self.assertEqual(int((d.changed>0).sum()),623)
        self.assertEqual(int(d.v3_changed.sum()),2516)
        self.assertEqual(int((d.later_2026>0).sum()),216)


if __name__=='__main__':
    unittest.main()
