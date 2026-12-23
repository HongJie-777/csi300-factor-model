"""Post-build quality checks. Outputs are audit-only and must never be used as features."""
import numpy as np
import pandas as pd

from scripts.build_basic import OUT, ROOT, V4, directory, export, check, save_json
from train.basic_v1 import BasicPanel


def main():
    panel = BasicPanel(end=None)
    dates = pd.DatetimeIndex(panel.dates)
    codes = pd.Index(panel.codes)
    src = pd.read_parquet(directory({'dates': panel.dates.astype(str)}))
    ix = pd.MultiIndex.from_product([dates, codes], names=['date', 'code'])
    market = src.set_index(['date','code']).reindex(ix)
    f = pd.read_parquet(V4 / 'balance_events.parquet',
                        columns=['code','known_actual','REPORT_DATE','TOTAL_PARENT_EQUITY'])
    f = f[f.known_actual.notna()].copy()
    q = dates.to_period('Q')
    # For diagnosis only: compare to fiscal quarter end BEFORE the announcement.
    quarter_end = q.end_time.normalize()
    last_end = quarter_end.where(quarter_end <= dates, (q-1).end_time.normalize())
    lookup = pd.MultiIndex.from_arrays([np.repeat(last_end, len(codes)), np.tile(codes, len(dates))])
    latest = f.set_index(['REPORT_DATE','code']).reindex(lookup)
    ref = (market.TOTAL_MARKET_CAP / market.PB_MRQ).to_numpy()
    after = latest.TOTAL_PARENT_EQUITY.to_numpy(dtype=float)
    actual = panel.field('components', 'PARENT_EQUITY_LF')[0].ravel()
    visible = latest.known_actual.to_numpy()
    use_date = ix.get_level_values('date').to_numpy()
    test = (panel.tradable.ravel() & (ref > 0) & np.isfinite(ref) & np.isfinite(actual)
            & np.isfinite(after) & (visible > use_date))
    different = ~np.isclose(actual, ref, rtol=.0001, atol=1)
    hit = test & different & np.isclose(after, ref, rtol=.0001, atol=1)
    stats = dict(before_release_observations=int(test.sum()), matches_future_not_current=int(hit.sum()),
                 companies=int(ix.get_level_values('code')[hit].nunique()))
    gap = pd.DataFrame(dict(date=use_date[hit], code=ix.get_level_values('code')[hit],
                       fiscal_end=lookup.get_level_values(0)[hit], announced=visible[hit],
                       known_equity=actual[hit], implied_by_pb=ref[hit], later_equity=after[hit]))
    export('仅审计_市净率提前匹配样例', gap.drop_duplicates(['code','fiscal_end'],keep='first'))
    export('仅审计_宁德时代市净率核对', gap[gap.code.eq('300750')])
    print('PB audit', stats)
    save_json(OUT / 'valuation_audit.json', stats)

    # No estimates, rankings or filtering are applied to the saved indicators.
    x, valid = panel.block('features')
    records = []
    for k, field in enumerate(panel.columns['features']):
        v = x[:,:,k]
        check(np.array_equal(np.isfinite(v), valid[:,:,k]), field)
        mask = valid[:,:,k] & panel.tradable & (dates <= '2025-12-31')[:,None]
        vals = np.where(mask, v, np.nan)
        lo = np.unravel_index(np.nanargmin(vals), mask.shape)
        hi = np.unravel_index(np.nanargmax(vals), mask.shape)
        records.append(dict(field=field, minimum=vals[lo], min_date=dates[lo[0]], min_code=codes[lo[1]],
                         maximum=vals[hi], max_date=dates[hi[0]], max_code=codes[hi[1]]))
    export('样本内取值范围', pd.DataFrame(records))
    details = []
    daily = pd.read_parquet(V4 / 'profit_asof.parquet').set_index(['date','code'])
    for code in ['300750','600519','000001']:
        j = codes.get_loc(code)
        rows = daily.xs(code, level='code').reindex(dates)[['REPORT_DATE','known_actual']].copy()
        rows.insert(0, 'code', code)
        rows['tradable'] = panel.tradable[:,j]
        for block in panel.extra:
            rows[list(panel.columns[block])] = panel.block(block)[0][:,j,:]
        details.append(rows.loc['2025-03-13':'2025-05-08'].reset_index(names='date'))
    export('三只股票换报样例',pd.concat(details, ignore_index=True))


if __name__ == '__main__':
    main()
