"""Build sidecar arrays aligned exactly to raw_v4. No labels, fitting or cross-stock operations."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.basic_features import (FIELDS, Reports, event_features, finance_features,
                                    market_features, ratio, trailing_dividends, value_features)
from scripts.fetch_market_value import BASE, V4, directory, REPORT
from scripts.raw_panel_v4 import check, save_json

DATA = BASE / 'data'
ROOT = DATA / 'basic_v1'
OUT = BASE / 'output/basic_v1'
SOURCE_COLS = ['TOTAL_MARKET_CAP', 'NOTLIMITED_MARKETCAP_A', 'TOTAL_SHARES', 'FREE_SHARES_A']


def export(name, frame):
    frame.to_csv(OUT / (name + '.csv'), index=False, encoding='utf-8-sig')


def matrix(f, ix, dims, name):
    return f[name].reindex(ix).to_numpy(dtype=float, na_value=np.nan).reshape(dims)


def read_reports(dates, codes, listed):
    ix = pd.MultiIndex.from_product([dates, codes], names=['date', 'code'])
    tables = []
    for key, cols in FIELDS.items():
        f = pd.read_parquet(V4 / (key + '_events.parquet'),
                            columns=['code', 'REPORT_DATE', 'known_actual', 'ORG_TYPE'] + cols)
        f = f[f.known_actual.notna()].set_index(['code', 'REPORT_DATE']).sort_index()
        if tables:
            check(tables[0][['known_actual','ORG_TYPE']].equals(f[['known_actual','ORG_TYPE']]),
                  key + ': report clock mismatch')
            f = f[cols]
        tables.append(f)
    reports = pd.concat(tables, axis=1).reset_index()
    asof = pd.read_parquet(V4 / 'profit_asof.parquet').set_index(['date','code']).loc[ix]
    ids = tables[0].index.get_indexer(pd.MultiIndex.from_arrays([ix.get_level_values(1),
                                                                 asof.REPORT_DATE])) + 1
    check(np.array_equal(ids > 0, asof.id > 0), 'Report mapping mismatch')
    r = Reports(reports, ids.reshape(listed.shape), dates)
    check(np.array_equal(r.current, r.ids()) and not (r.current[~listed] > 0).any(),
          'Unreleased or prelisting report')
    return r


def load_market(axes, dates, codes, listed, tradable):
    root = directory(axes)
    m = pd.read_parquet(root)
    check(set(m.code) == set(codes), 'Run scripts.fetch_market_value first')
    check(not m.duplicated(['date', 'code']).any(), 'Market duplicates')
    ix = pd.MultiIndex.from_product([dates, codes], names=['date', 'code'])
    m = m.set_index(['date', 'code'])
    check(m.index.isin(ix).all(), 'Market dates outside raw axes')
    data = {k: matrix(m, ix, listed.shape, k) for k in SOURCE_COLS + ['CLOSE_PRICE']}
    price = np.load(V4 / 'price.npy', mmap_mode='r')
    def raw(key):
        return price[:,:,axes['columns']['price'].index(key)]

    close = data.pop('CLOSE_PRICE')
    check(np.isfinite(close[tradable]).all() and np.allclose(
        close[tradable], raw('close')[tradable], atol=1e-6, rtol=0), 'Inconsistent closes')
    for key, x in data.items():
        x[~listed] = np.nan
        check(np.isfinite(x[tradable]).all() and (x[tradable] > 0).all(), key)
    for cap, shares in [('TOTAL_MARKET_CAP', 'TOTAL_SHARES'), ('NOTLIMITED_MARKETCAP_A', 'FREE_SHARES_A')]:
        check(np.allclose((close * data[shares])[listed], data[cap][listed], rtol=1e-7, atol=1,
                          equal_nan=True), cap + ' identity')
    check(not (data['FREE_SHARES_A'] > data['TOTAL_SHARES']).any(), 'Invalid share counts')
    diff = ratio(raw('outstanding_share'), data['FREE_SHARES_A']) - 1
    flag = tradable & (np.abs(diff) > .01)
    np.save(ROOT / 'float_share_discrepancy.npy', flag)
    i, j = np.where(flag)
    export('流通股本差异', pd.DataFrame(dict(date=dates[i],code=codes[j],
          sina=raw('outstanding_share')[flag], eastmoney=data['FREE_SHARES_A'][flag],relative_gap=diff[flag])))
    export('市值核验', pd.DataFrame(dict(code=codes, listed=listed.sum(0), tradable=tradable.sum(0),
           matched=np.isfinite(data['TOTAL_MARKET_CAP']).sum(0), share_discrepancy=flag.sum(0))))
    print('Market:', len(m), 'float-share differences:', flag.sum(), flag.any(0).sum(), flush=True)
    return data, m


def price_and_event(dates, codes, tradable, known):
    calendar = pd.DatetimeIndex(pd.read_csv(DATA / 'meta/trade_calendar.csv').trade_date)
    daily = pd.read_parquet(DATA / 'daily/daily_panel.parquet')
    daily.date = pd.to_datetime(daily.date)
    daily = daily[daily.tradestatus.eq(1)].set_index(['date','code'])
    def panel(key):
        return daily[key].unstack('code').reindex(index=calendar, columns=codes)
    price = panel('close') * panel('hfq_factor')
    check(np.array_equal(price.loc[dates].notna(), tradable), 'Daily axes mismatch')
    measures = market_features(price, panel('turnover'), panel('amount'))
    x = {k: v.loc[dates].to_numpy() for k, v in measures.items()}
    for v in x.values():
        v[~tradable] = np.nan
    event = event_features(calendar, dates, price.to_numpy(), known)
    return x, event

def dividends(dates, codes, listed, m):
    report = pd.read_csv(DATA / 'fin/fetch_report_dividend.csv')
    check(report.status.eq('ok').all(), 'Missing dividend files')
    cols = ['代码','总股本','股权登记日','除权除息日','方案进度','最新公告日期','现金分红-现金分红比例']
    frames = []
    for period in report.period:
        f = pd.read_csv(DATA / f'fin/dividend/{period}.csv', dtype={'代码':str}, usecols=cols)
        f = f[f.方案进度.eq('实施分配') & f['现金分红-现金分红比例'].gt(0)]
        if len(f):
            frames.append(f.assign(period=period))
    d = pd.concat(frames, ignore_index=True)
    for key in ['除权除息日','最新公告日期','股权登记日']:
        d[key] = pd.to_datetime(d[key])
    check(not d.isna().any().any() and (d.最新公告日期 < d.除权除息日).all()
          and (d.股权登记日 < d.除权除息日).all() and (d.总股本 > 0).all(), 'Dividend clocks')
    d = d[d.除权除息日.between(dates[0] - pd.DateOffset(years=1), dates[-1], inclusive='right')].copy()
    check(not d.duplicated(['代码', 'period', '除权除息日']).any(), 'Duplicate cash dividend')
    d['estimated_cash'] = d['现金分红-现金分红比例'] / 10 * d.总股本
    current = d[d.股权登记日 >= dates[0]]
    actual = m.TOTAL_SHARES.reindex(pd.MultiIndex.from_arrays([current.股权登记日, current.代码]))
    check(np.array_equal(current.总股本, actual), 'Dividend record-date shares inconsistent')
    d.sort_values(['代码','除权除息日','period']).to_parquet(ROOT / 'dividends.parquet', index=False)
    cash = trailing_dividends(d, dates, codes)
    cash[~listed] = np.nan
    print('Dividend events:', len(d), 'record days checked:', len(current), flush=True)
    return cash


def valuation_audit(m, dates, codes, features, tradable):
    ix = pd.MultiIndex.from_product([dates, codes], names=['date', 'code'])
    rows = []
    for feat, provider in [('EP_TTM','PE_TTM'), ('BP_LF','PB_MRQ'), ('SP_TTM','PS_TTM'), ('CFP_TTM','PCF_OCF_TTM')]:
        reported = matrix(m, ix, tradable.shape, provider)
        enabled = tradable & np.isfinite(features[feat]) & (reported > 0) & (features[feat] > 0)
        gap = np.abs(features[feat][enabled] * reported[enabled] - 1)
        rows.append(dict(feature=feat, source=provider, positive_pairs=len(gap),
                         median_abs_relative_gap=np.median(gap), within_1pct=(gap <= .01).mean(),
                         over_10pct=(gap > .10).sum()))
    export('估值口径对照', pd.DataFrame(rows))


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    axes = json.loads((V4 / 'axes.json').read_text(encoding='utf8'))
    dates, codes = pd.DatetimeIndex(axes['dates']), pd.Index(axes['codes'])
    listed, tradable = [np.load(V4 / (k + '.npy')) for k in ('listed','tradable')]
    market, src = load_market(axes, dates, codes, listed, tradable)
    reports = read_reports(dates, codes, listed)
    finance, components = finance_features(reports)
    known = reports.known[reports.current]
    price, event = price_and_event(dates, codes, tradable, known)
    value = value_features(market, components)
    components['CASH_DIVIDEND_TTM_EST'] = dividends(dates, codes, listed, src)
    dividend = {'DIV_YIELD_TTM_EST': ratio(components['CASH_DIVIDEND_TTM_EST'], market['TOTAL_MARKET_CAP'])}
    groups = {'price': price, 'finance': finance, 'event': event, 'value': value, 'dividend_est': dividend}
    features = {k: v for group in groups.values() for k,v in group.items()}
    check(len(features) == sum(map(len, groups.values())), 'Duplicate feature names')
    valuation_audit(src, dates, codes, features, tradable)
    registry = pd.read_csv(Path(__file__).with_name('basic_fields.csv')).set_index('field')
    blocks = {'market': market, 'components': components, 'features': features}
    keys = [k for section in blocks.values() for k in section]
    check(registry.index.is_unique and set(keys) == set(registry.index), 'Update field dictionary')
    coverage = []
    train = (dates <= axes['in_sample_end'])[:,None] & tradable
    test = (dates > axes['in_sample_end'])[:,None] & tradable
    for name, section in blocks.items():
        data = np.stack(list(section.values()), axis=-1)
        valid = np.isfinite(data)
        check(not np.isinf(data).any() and not valid[~listed].any(), name + ' invalid values')
        np.save(ROOT / (name + '.npy'), data)
        np.save(ROOT / (name + '_valid.npy'), valid)
        print(name, data.shape, flush=True)
        for i, key in enumerate(section):
            ok = valid[:,:,i]
            coverage.append(dict(field=key, block=name, column=i, train_count=int(ok[train].sum()),
                                 train_coverage=ok[train].mean(), test_count=int(ok[test].sum()),
                                 test_coverage=ok[test].mean()))
    registry = pd.DataFrame(coverage).join(registry, on='field', validate='1:1')
    export('基础字段字典及覆盖率', registry)
    meta = {k: axes[k] for k in ('dates', 'codes', 'in_sample_end')}
    meta.update(version=1, raw='../raw_v4', market_source=REPORT,
                columns={k:list(v) for k,v in blocks.items()}, groups={k:list(v) for k,v in groups.items()},
                listed=int(listed.sum()), train_tradable=int(train.sum()), test_tradable=int(test.sum()))
    save_json(ROOT / 'axes.json', meta)
    print(registry[['field','train_coverage','test_coverage']].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
