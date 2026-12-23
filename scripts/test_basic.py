"""Run after scripts.build_basic. Tests do not touch labels or modify the data."""
import unittest
import numpy as np
import pandas as pd

from scripts.basic_features import Reports, market_features, ratio, trailing_dividends
from scripts.fetch_market_value import BASE, V4
from train.basic_v1 import BasicPanel


class FormulaTests(unittest.TestCase):
    def test_denom_and_sign(self):
        np.testing.assert_allclose(ratio([-3, 0, 4, 5, 1], np.array([2, 5, -1, 0, np.nan])),
                                   [-1.5, 0, np.nan, np.nan, np.nan])

    def test_ttm_same_day_missing_quarter_and_visibility(self):
        # Annual and Q1 released together. Last year's Q1 is delayed in this synthetic fixture.
        f = pd.DataFrame({'REPORT_DATE':pd.to_datetime(['2022-03-31','2022-12-31','2023-03-31']),
                          'known_actual':pd.to_datetime(['2023-04-17','2023-04-14','2023-04-14']),
                          'code':'X', 'net':[10, 60, 12]})
        r = Reports(f, np.array([[3],[3],[3]]), ['2023-04-14','2023-04-17','2023-04-18'])
        np.testing.assert_allclose(r.ttm('net')[:,0], [np.nan, np.nan, 62])
        np.testing.assert_allclose(r.single('net')[:,0], [np.nan, 12, 12])
        annual = Reports(f, np.array([[2]]), ['2023-04-18'])
        self.assertTrue(np.isnan(annual.single('net')[0,0]))
        self.assertEqual(annual.ttm('net')[0,0], 60)

    def test_no_future_price_or_suspension_fill(self):
        n = np.arange(150)
        p = pd.DataFrame(100 + n + np.sin(n))
        t = pd.DataFrame(.05 + .01 * np.cos(n))
        a = p * 1000
        baseline = market_features(p, t, a)
        p.iloc[140:] = np.nan
        changed = market_features(p, t, a)
        for k in baseline:
            np.testing.assert_allclose(baseline[k].iloc[:140], changed[k].iloc[:140], err_msg=k)
        self.assertTrue(np.isnan(changed['REV_1'].iloc[140,0]))

    def test_dividend_boundary(self):
        months = pd.to_datetime(['2023-06-30','2024-06-28','2024-06-28','2024-07-01'])
        e = pd.DataFrame(dict(代码='A',除权除息日=months,estimated_cash=[3,4,5,6]))
        days = pd.to_datetime(['2024-06-27','2024-06-28','2024-06-30','2024-07-01'])
        np.testing.assert_equal(trailing_dividends(e, days, pd.Index(['A']))[:,0], [3,12,9,15])


class PanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = BasicPanel(end=None)

    def test_axes_masks_and_raw(self):
        p = self.panel
        for k in p.extra:
            x, valid = p.block(k)
            self.assertEqual(x.shape, (*p.listed.shape,len(p.columns[k])))
            np.testing.assert_array_equal(valid, np.isfinite(x))
            self.assertFalse(valid[~p.listed].any())
            self.assertFalse(np.isinf(x).any())
        self.assertEqual(len(p.columns['features']),34)
        self.assertEqual(str(BasicPanel().dates[-1]),'2025-12-31')
        self.assertFalse(p.field('features','GROSS_MARGIN_TTM')[1][:,p.codes.index('000001')].any())
        expected = p.field('price','close')[0] * p.field('market','TOTAL_SHARES')[0]
        cap = p.field('market','TOTAL_MARKET_CAP')[0]
        np.testing.assert_allclose(cap[p.tradable],expected[p.tradable],rtol=1e-7,atol=1.)
        x,ok = p.select(['BP_LF','EP_TTM'])
        np.testing.assert_allclose(x[:,:,0],p.field('balance','TOTAL_PARENT_EQUITY')[0]/cap)
        self.assertTrue((x[:,:,1][ok[:,:,1]] < 0).any())

    def test_real_financial_filing_and_event_windows(self):
        p = self.panel
        j = p.codes.index('300750')
        i = p.dates.searchsorted(np.datetime64('2025-04-16'))
        def val(k):
            return p.field('features',k)[0][:,j]
        f = pd.read_parquet(V4/'profit_events.parquet')
        current = f[f.code.eq('300750')].set_index('REPORT_DATE')
        parent = current.PARENT_NETPROFIT
        expected = parent['2024-12-31'] + parent['2025-03-31'] - parent['2024-03-31']
        cap = p.field('market','TOTAL_MARKET_CAP')[0][:,j]
        self.assertAlmostEqual(val('EP_TTM')[i], expected / cap[i])
        self.assertAlmostEqual(val('EP_TTM')[i-1], parent['2024-12-31'] / cap[i-1])
        self.assertEqual(val('REPORT_AGE')[i], 0)
        self.assertEqual(val('REPORT_AGE')[i+1], 1)
        self.assertGreater(val('REPORT_AGE')[i-1], 0)
        a = p.field('price','close')[0][:,j] * p.field('price','hfq_factor')[0][:,j]
        self.assertAlmostEqual(val('RETURN_BEFORE_REPORT')[i], a[i-1]/a[i-21]-1)
        self.assertAlmostEqual(val('RETURN_SINCE_REPORT')[i+1], a[i+1]/a[i-1]-1)
        self.assertAlmostEqual(val('REV_5')[i], 1-a[i]/a[i-5])
        self.assertAlmostEqual(val('MOM_120_20')[i], a[i-20]/a[i-120]-1)
        u = p.field('price','turnover')[0][:,j]
        self.assertAlmostEqual(val('TURN_RATIO_20_120')[i],u[i-19:i+1].mean()/u[i-119:i+1].mean()-1)
        self.assertAlmostEqual(val('VOLATILITY_20')[i],np.std(a[i-19:i+1]/a[i-20:i]-1,ddof=1))

    def test_full_asof_ttm_independent(self):
        # Reconstruct the complete daily TTM by exact period joins, independent of Reports.ids.
        p = self.panel
        daily = pd.read_parquet(V4/'profit_asof.parquet').sort_values(['date','code'])
        dates = daily.date.to_numpy()
        period = daily.REPORT_DATE
        prior = period - pd.DateOffset(years=1)
        annual = period.dt.to_period('Y').dt.start_time - pd.Timedelta(days=1)
        for sheet, field, comp in [('profit','PARENT_NETPROFIT','PARENT_NETPROFIT_TTM'),
                                    ('profit','OPERATE_INCOME','OPERATE_INCOME_TTM'),
                                    ('cashflow','NETCASH_OPERATE','NETCASH_OPERATE_TTM')]:
            rows = pd.read_parquet(V4/(sheet+'_events.parquet'), columns=['code','REPORT_DATE','known_actual',field])
            keyed = rows.set_index(['code','REPORT_DATE'])
            def read(periods):
                aligned = keyed.reindex(pd.MultiIndex.from_arrays([daily.code,periods]))
                return np.where(aligned.known_actual.to_numpy() < dates, aligned[field].to_numpy(), np.nan)
            result = read(period) + np.where(period.dt.month == 12, 0, read(annual) - read(prior))
            np.testing.assert_allclose(result, p.field('components',comp)[0].ravel(), rtol=1e-10,atol=1e-4)

    def test_warmup_and_daily_shares(self):
        p = self.panel
        j = p.codes.index('300750')
        d = pd.read_csv(BASE/'data/daily/stocks/300750.csv').set_index('date').loc[:'2021-01-04']
        self.assertAlmostEqual(p.field('features','TURN_20')[0][0,j], d.turnover.tail(20).mean())
        self.assertAlmostEqual(p.field('features','FLOAT_RATIO')[0][0,j], 1234637880/2329474028)
        self.assertAlmostEqual(p.field('market','TOTAL_MARKET_CAP')[0][0,j], 941340454714.8,places=2)


if __name__ == '__main__':
    unittest.main()
