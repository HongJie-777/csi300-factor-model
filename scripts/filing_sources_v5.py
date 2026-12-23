"""Cache selected publicly disclosed reports and corrections from CNINFO, never replacing snapshots."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import date
import hashlib
import json
import re
import time

import requests
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE/'data'/'filings_v5'
OUT = BASE/'output'/'filing_audit_v5'
HEAD = {'User-Agent': 'Mozilla/5.0', 'Referer': 'https://www.cninfo.com.cn/'}
QUERY = 'https://www.cninfo.com.cn/new/hisAnnouncement/query'
ORG = 'https://www.cninfo.com.cn/new/data/szse_stock.json'
STATIC = 'https://static.cninfo.com.cn/'
STUDY = {'300750': ['2312','2409','2412','2509'], '000001': ['2312','2409'],
         '600030': ['2312','2409','2509','2609'], '601318': ['2212','2312','2409'],
         '601628': ['2212','2312','2409','2412','2509'], '002463': ['2112','2212','2312','2412'],
         '300442': ['2303','2403','2406','2409','2503'], '000858': ['2403','2503','2506','2509']}
EXTRA = [('002463','2025-11-28'), ('300442','2025-04-24'), ('000858','2026-04-30')]
PATTERN = r'20\d\d年(?:半年度|年度|第?[一三]季度|[一三]季度|度)报告(?:全文)?(?:[（(].*(?:更正|更新|修订).*?[）)])?$'


def request(url, payload=None):
    for attempt in range(3):
        try:
            r = requests.request('GET' if payload is None else 'POST', url, data=payload,
                                 headers=HEAD, timeout=(8, 35))
            r.raise_for_status()
            if url.endswith('.PDF'):
                if not r.content.startswith(b'%PDF'):
                    raise ValueError('Invalid file response')
            else:
                r.json()
            return r.content
        except (ValueError, requests.RequestException):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def query(item):
    c, d, org = item
    file = ROOT/'query'/f'{c}_{d}.json'
    if not file.exists():
        payload = dict(pageNum=1, pageSize=30, column='szse', tabName='fulltext', plate='',
                       stock=c+','+org, searchkey='', secid='', category='', trade='',
                       seDate=d+'~'+d, sortName='', sortType='', isHLtitle='true')
        data = []
        for n in range(1, 10):
            payload['pageNum'] = n
            resp = json.loads(request(QUERY, payload))
            data.extend(resp['announcements'] or [])
            if len(data) >= resp['totalRecordNum']:
                break
            time.sleep(.35)
        if not data:
            print('empty', c, d, flush=True)
            return []
        if len(data) < resp['totalRecordNum']:
            raise ValueError('Missing pages')
        file.write_text(json.dumps(data, ensure_ascii=False), encoding='utf8')
        time.sleep(.35)
    results = []
    for a in json.loads(file.read_bytes()):
        name = re.sub(r'<[^>]+>|\s+', '', a['announcementTitle'])
        path = a['adjunctUrl']
        if a['secCode'] != c or not path or not re.fullmatch(r'finalpage/\d{4}-\d\d-\d\d/\d+\.PDF', path):
            continue
        if (re.search(PATTERN, name) or (any(s in name for s in ('更正','差错','追溯调整'))
            and '公告' in name)) and not any(s in name for s in ('摘要','英文','外文','H股','境外')):
            assert path.split('/')[1] == d
            results.append(dict(code=c, company=a['secName'], published=d, title=name,
                           docid=str(a['announcementId']), url=STATIC+path, org=org))
    if not results:
        print('no match', c, d, [x['announcementTitle'] for x in json.loads(file.read_bytes()) if
              '报告' in x['announcementTitle']][:10], flush=True)
    return results


def download(r):
    path = ROOT/'pdf'/(r['docid']+'.pdf')
    if not path.exists():
        try:
            data = request(r['url'])
            path.write_bytes(data)
            time.sleep(.4)
        except Exception as ex:
            print('failed', r['url'], str(ex)[:140], flush=True)
            return r
    data = path.read_bytes()
    print(r['code'], r['published'], r['docid'], r['title'], len(data), flush=True)
    return dict(**r, size=len(data), sha256=hashlib.sha256(data).hexdigest())


def main():
    (ROOT/'query').mkdir(parents=True,exist_ok=True)
    (ROOT/'pdf').mkdir(exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    org = ROOT/'orgs.json'
    if not org.exists():
        org.write_text(json.dumps({x['code']:x['orgId'] for x in json.loads(request(ORG))['stockList']
                                  if x['code'] in STUDY}), encoding='utf8')
    ids = json.loads(org.read_bytes())
    events = pd.read_parquet(BASE/'data/raw_v4/profit_events.parquet')
    wanted = list(EXTRA)
    for c, periods in STUDY.items():
        for period in periods:
            hit = events[(events.code==c) & (events.REPORT_DATE.dt.strftime('%y%m')==period)]
            wanted.append((c, hit.ACTUAL_PUBLISH_DATE.item().strftime('%Y-%m-%d')))
    jobs = [(c,d,ids[c]) for c,d in dict.fromkeys(wanted)]
    with ThreadPoolExecutor(max_workers=3) as executor:
        groups = list(executor.map(query, jobs))
        found = [a for group in groups for a in group]
        pd.DataFrame(found).to_csv(OUT/'查询.csv', index=False, encoding='utf-8-sig')
        reports = list(executor.map(download, found))
    pd.DataFrame(reports).to_csv(OUT/'来源.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
