"""Archive public daily market cap and share counts for the raw_v4 universe."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import local
import time

import pandas as pd
import requests

BASE = Path(__file__).resolve().parents[1]
V4 = BASE / 'data/raw_v4'
SOURCE = 'https://datacenter-web.eastmoney.com/api/data/v1/get'
REPORT = 'RPT_VALUEANALYSIS_DET'  # same public report as AkShare stock_value_em
COLS = ('SECURITY_CODE TRADE_DATE CLOSE_PRICE TOTAL_MARKET_CAP NOTLIMITED_MARKETCAP_A '
        'TOTAL_SHARES FREE_SHARES_A PE_TTM PE_LAR PB_MRQ PEG_CAR PCF_OCF_TTM PS_TTM').split()
CLIENT = local()


def directory(axes):
    return BASE / 'data/market_value' / (axes['dates'][0] + '_' + axes['dates'][-1])


def download(code, start, end):
    if not hasattr(CLIENT, 'session'):
        CLIENT.session = requests.Session()
    params = dict(reportName=REPORT, columns=','.join(COLS), pageSize=5000, pageNumber=1,
                  sortColumns='TRADE_DATE', sortTypes='1', source='WEB', client='WEB',
                  filter=f"""(SECURITY_CODE="{code}")(TRADE_DATE>='{start}')(TRADE_DATE<='{end}')""")
    rows = []
    while True:
        r = CLIENT.session.get(SOURCE, params=params, timeout=(8, 30))
        r.raise_for_status()
        body = r.json()
        result = body.get('result')
        if not result or not result.get('data'):
            raise ValueError(str(body.get('message', 'empty response')))
        rows.extend(result['data'])
        if params['pageNumber'] >= result['pages']:
            break
        params['pageNumber'] += 1
    f = pd.DataFrame(rows)[COLS].rename(columns={'SECURITY_CODE': 'code', 'TRADE_DATE': 'date'})
    f.date = pd.to_datetime(f.date)
    if (not f.code.eq(code).all() or f.date.duplicated().any() or len(f) != result['count']
            or not f.date.between(start, end).all()):
        raise ValueError('unexpected code, dates, duplicate or incomplete response')
    for col in COLS[2:]:
        f[col] = pd.to_numeric(f[col], errors='raise').astype(float)
    f['retrieved_utc'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    return f.sort_values('date')


def fetch(root, code, start, end):
    path = root / (code + '.parquet')
    if path.exists():
        return 'cached'
    for i in range(4):
        try:
            f = download(code, start, end)
            temp = path.with_suffix('.part')
            f.to_parquet(temp, index=False)
            temp.replace(path)
            time.sleep(0.4)
            return 'ok'
        except Exception as exc:
            if i == 3:
                raise
            if i == 0:
                print('retry', code, type(exc).__name__, str(exc)[:250], flush=True)
            time.sleep(2 ** (i+1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=3, choices=[1, 2, 3, 4])
    p.add_argument('--limit', type=int)
    args = p.parse_args()
    axes = json.loads((V4 / 'axes.json').read_text(encoding='utf8'))
    codes = axes['codes'][:args.limit]
    root = directory(axes)
    root.mkdir(exist_ok=True, parents=True)
    start, end = axes['dates'][0], axes['dates'][-1]
    print(root, len(codes), flush=True)
    failures = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(fetch, root, c, start, end): c for c in codes}
        for i, job in enumerate(as_completed(jobs), 1):
            try:
                job.result()
            except Exception as exc:
                failures[jobs[job]] = str(exc)[:250]
                print('failed', jobs[job], failures[jobs[job]], flush=True)
            if i % 25 == 0 or i == len(codes) or i == 1:
                print(f'{i}/{len(codes)}, failed {len(failures)}', flush=True)
    if failures:
        raise RuntimeError(f'Rerun to resume. Missing {list(failures)}')


if __name__ == '__main__':
    main()
