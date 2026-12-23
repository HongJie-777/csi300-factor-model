"""Rebuild the raw, as-of CSI 300 panel from local files. No targets or fitted transforms."""
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts.financial_inventory import BASE, META, SHEETS

DATA = BASE / 'data'
PIT = DATA / 'point_in_time'
ROOT = DATA / 'raw_v4'
OUT = BASE / 'output/financial_fields/v4'
START = '2021-01-01'
CUTOFF = '2025-12-31'
PRICE = 'open high low close volume amount outstanding_share turnover hfq_factor is_st tradestatus'.split()
MACRO = 'cpi_yoy ppi_yoy income_ytd lpr_1y lpr_5y'.split()
DATES = ['REPORT_DATE', 'NOTICE_DATE', 'UPDATE_DATE']


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')


def save_csv(name, frame):
    frame.to_csv(OUT / (name + '.csv'), index=False, encoding='utf-8-sig')


def get_axes():
    cons = pd.read_csv(DATA / 'meta/csi300_cons.csv', dtype={'code': str}).sort_values('code')
    codes = pd.Index(cons.code)
    calendar = pd.DatetimeIndex(pd.read_csv(DATA / 'meta/trade_calendar.csv').trade_date)
    check(len(codes) == 300 and codes.is_unique and calendar.is_unique and
          calendar.is_monotonic_increasing, 'Invalid universe or calendar')
    return calendar[calendar >= START], codes, calendar


def market(dates, codes):
    raw = pd.read_parquet(DATA / 'daily/daily_panel.parquet')
    raw['date'] = pd.to_datetime(raw.date)
    raw = raw[raw.date >= START]
    ix = pd.MultiIndex.from_product([dates, codes], names=['date', 'code'])
    aligned = raw.set_index(['date', 'code'])[PRICE].reindex(ix)
    x = aligned.to_numpy(dtype='float64', na_value=np.nan).reshape(len(dates), len(codes), -1)
    listed = ~np.isnan(x[:, :, -1])
    check(listed.sum() == len(raw) and np.all(listed[1:] >= listed[:-1]) and
          np.isin(x[:, :, -1][listed], [0, 1]).all(), 'Market calendar, gaps or status error')
    tradable = x[:, :, -1] == 1
    np.save(ROOT / 'listed.npy', listed)
    np.save(ROOT / 'tradable.npy', tradable)
    macro = pd.read_parquet(DATA / 'macro/daily.parquet').set_index('date').loc[dates]
    events = pd.read_csv(DATA / 'macro/events.csv', parse_dates=['release_date'])
    for key in MACRO:
        e = events[events.series == key].sort_values('release_date')
        i = e.release_date.searchsorted(dates, side='left') - 1
        check((i >= 0).all() and not e.release_date.duplicated().any(), key)
        check(np.array_equal(e.release_date.to_numpy()[i], macro[key + '_release'].to_numpy()) and
              np.array_equal(e.value.to_numpy()[i], macro[key].to_numpy()) and
              np.array_equal(e.period.to_numpy()[i], macro[key + '_period'].to_numpy()), key)
    macro.reset_index(names='date').to_parquet(ROOT / 'macro_asof.parquet', index=False)
    for key, arr in [('price', x), ('macro', macro[MACRO].to_numpy('float64'))]:
        check(not np.isinf(arr).any(), key)
        np.save(ROOT / (key + '.npy'), arr)
        np.save(ROOT / (key + '_valid.npy'), ~np.isnan(arr))
    return listed, tradable


def load_source(key, codes):
    rows, schema = [], []
    for code in codes:
        p = DATA / 'fin' / key / (code + '.parquet')
        f = pq.ParquetFile(p).read(use_threads=False).to_pandas()
        check(f.code.eq(code).all() and f.ORG_TYPE.nunique() == 1, str(p))
        fields = [c for c in f if c not in META and not c.endswith('_YOY')]
        schema.append(set(fields))
        f = f[['code', 'CURRENCY', 'ORG_TYPE', 'REPORT_TYPE'] + DATES + fields].copy()
        f['source_row'] = np.arange(len(f), dtype='int32')
        rows.append(f)
    all_fields = sorted(set.union(*schema))
    has_field = np.array([[c in s for c in all_fields] for s in schema])
    src = pd.concat(rows, ignore_index=True)
    for name in DATES:
        src[name] = pd.to_datetime(src[name])
    check(not src.duplicated(['code', 'REPORT_DATE']).any(), key + ': unexpected multiple vintages')
    check((src.NOTICE_DATE > src.REPORT_DATE).all(), key + ': impossible notice')
    return src, all_fields, has_field


def asof(frame, dates, codes):
    """Choose the greatest report period among strictly earlier releases, per issuer."""
    result = np.zeros((len(dates), len(codes)), dtype='int32')
    groups = frame[frame.known_actual.notna()].groupby('code')
    for code, rows in groups:
        # Two reports issued together: choose the later reporting period.
        rows = rows.sort_values(['known_actual', 'REPORT_DATE'])
        rows = rows[rows.REPORT_DATE.eq(rows.REPORT_DATE.cummax())]
        idx = rows.known_actual.searchsorted(dates, side='left')
        result[:, codes.get_loc(code)] = np.r_[np.int32(0), rows.id.to_numpy()][idx]
    return result


def events(key, codes, dates, calendar, listed, v3):
    src, fields, schema = load_source(key, codes)
    public = pd.read_parquet(PIT / 'actual_publish.parquet')
    frame = src.merge(public, on=['code', 'REPORT_DATE'], how='left', validate='1:1')
    valid = (frame.CURRENCY == 'CNY') & frame.REPORT_DATE.dt.is_quarter_end & frame.UPDATE_DATE.notna()
    frame['known_actual'] = frame[['NOTICE_DATE', 'ACTUAL_PUBLISH_DATE']].max(axis=1, skipna=False).where(valid)
    frame['status'] = np.select(
        [frame.CURRENCY.ne('CNY'), ~valid, frame.known_actual.isna()],
        ['非人民币', '报告期或更新日异常', '未匹配实际披露日'], default='可对齐')
    frame = frame.sort_values(['code', 'REPORT_DATE']).reset_index(drop=True)
    frame['id'] = np.arange(1, len(frame) + 1, dtype='int32')
    pos = calendar.searchsorted(frame.known_actual, side='right')
    frame['next_session'] = calendar.append(pd.DatetimeIndex([pd.NaT])).take(pos)
    frame.loc[frame.known_actual < calendar[0], 'next_session'] = pd.NaT  # outside calendar
    frame['updated_after_known'] = frame.UPDATE_DATE.gt(frame.known_actual)
    # Cross-check every legacy event, including the 11 old numeric features.
    old = pd.read_parquet(PIT / (key + '_events.parquet')).sort_values('id')
    matching = frame[frame.status.ne('非人民币') & frame.status.ne('报告期或更新日异常')]
    common = [k for k in old if k in matching and k != 'id']
    pd.testing.assert_frame_equal(old[common].reset_index(drop=True),
                                  matching[common].reset_index(drop=True),
                                  check_dtype=False, check_exact=True)
    ptr = asof(frame, dates, codes)
    legacy = v3[key + '_actual'].to_numpy().reshape(ptr.shape)
    check(np.array_equal(ptr, np.r_[0, matching.id.to_numpy()][legacy]), key + ': V3 date mismatch')
    ptr[~listed] = 0
    frame['days_selected'] = np.bincount(ptr.ravel(), minlength=len(frame)+1)[1:]
    frame.to_parquet(ROOT / (key + '_events.parquet'), index=False)
    np.save(ROOT / (key + '_schema.npy'), schema)
    np.save(ROOT / (key + '_id.npy'), ptr)
    # Annual view is a separate index, never an override of the latest report.
    annual = asof(frame[frame.REPORT_TYPE == '年报'], dates, codes)
    annual[~listed] = 0
    np.save(ROOT / (key + '_annual_id.npy'), annual)
    stamp = {'date': np.repeat(dates, len(codes)), 'code': np.tile(codes, len(dates)), 'id': ptr.ravel()}
    for col in ['REPORT_DATE', 'known_actual', 'next_session']:
        stamp[col] = np.r_[np.datetime64('NaT', 'ns'), frame[col].to_numpy('datetime64[ns]')][ptr.ravel()]
    meta = pd.DataFrame(stamp)
    check((meta.id.eq(0) | ((meta.known_actual < meta.date) &
                            (meta.next_session.isna() | (meta.next_session <= meta.date)))).all(), key)
    meta['age_calendar_days'] = (meta.date - meta.known_actual).dt.days.astype('Int16')
    meta['new_to_panel'] = ((ptr != np.vstack([np.zeros_like(ptr[:1]), ptr[:-1]])) & (ptr > 0)).ravel()
    meta.to_parquet(ROOT / (key + '_asof.parquet'), index=False)
    save_csv(key + '_未对齐', frame.loc[frame.status != '可对齐',
             ['code', 'source_row', 'REPORT_DATE', 'CURRENCY', 'NOTICE_DATE', 'UPDATE_DATE', 'status']])
    return frame, fields, ptr


def write_panel(key, fields, frame, ptr):
    # 0 is the only sentinel. Missing cells stay missing, even after a valid previous value.
    val = frame[fields].to_numpy('float64', na_value=np.nan)
    check(not np.isinf(val).any(), key + ': infinite values')
    data = np.vstack([np.full(len(fields), np.nan), val])
    dims = ptr.shape + (len(fields),)
    x = np.lib.format.open_memmap(ROOT / (key + '.npy'), mode='w+', dtype='float64', shape=dims)
    mask = np.lib.format.open_memmap(ROOT / (key + '_valid.npy'), mode='w+', dtype=bool, shape=dims)
    for i in range(0, len(ptr), 32):
        sl = slice(i, i + 32)
        x[sl] = data[ptr[sl]]
        mask[sl] = ~np.isnan(x[sl])
    x.flush()
    mask.flush()


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    dates, codes, cal = get_axes()
    listed, tradable = market(dates, codes)
    v3 = pd.read_parquet(PIT / 'daily_ids.parquet')
    v3 = v3[v3.date >= START].sort_values(['date', 'code'])
    check(np.array_equal(v3.code, np.tile(codes, len(dates))) and
          np.array_equal(v3.date, np.repeat(dates, len(codes))) and
          np.array_equal(v3.eligible, tradable.ravel()), 'Legacy calendar differs')
    print('Market', listed.shape, listed.sum(), tradable.sum(), flush=True)
    cols = {'price': PRICE, 'macro': MACRO}
    for key in SHEETS:
        f, cols[key], ptr = events(key, codes, dates, cal, listed, v3)
        write_panel(key, cols[key], f, ptr)
        print(key, len(cols[key]), f.status.value_counts().to_dict(), int(((ptr == 0) & tradable).sum()), flush=True)
    save_json(ROOT / 'axes.json', {'dates': dates.strftime('%Y-%m-%d').tolist(), 'codes': list(codes),
              'columns': cols, 'in_sample_end': CUTOFF, 'panel_version': 4})


if __name__ == '__main__':
    main()
