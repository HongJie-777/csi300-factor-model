"""Build the source crosswalk from four cached public Eastmoney F10 templates."""
from collections import defaultdict
import hashlib
import html
import re

import pandas as pd

from scripts.raw_panel_v4 import ROOT, SHEETS, check, save_csv

SOURCES = {'通用': 'SZ300750', '银行': 'SH600036', '证券': 'SH600030', '保险': 'SH601318'}
URL = 'https://emweb.securities.eastmoney.com/PC_HSF10/FinanceAnalysis/Index?type=web&code='
KEYS = {'zcfzb': 'balance', 'lrb': 'profit', 'xjllb': 'cashflow'}
WARN = {'balance.INTEREST_RECE': '银行同键两种标题，含应收款项融资',
        'profit.EXCHANGE_INCOME': '不同模板分别显示收益和损失，方向待核',
        'cashflow.DT_LIAB_ADD': '证券模板条件标题有冲突',
        'balance.TRADE_FINASSET': '与TRADE_FINASSET_NOTFVTPL同名，保留原键',
        'balance.TRADE_FINASSET_NOTFVTPL': '与TRADE_FINASSET同名，保留原键',
        'balance.TRADE_FINLIAB': '与TRADE_FINLIAB_NOTFVTPL同名，保留原键',
        'balance.TRADE_FINLIAB_NOTFVTPL': '与TRADE_FINLIAB同名，保留原键'}


def source_file(code):
    dst = ROOT / 'templates' / (code + '.html')
    if not dst.exists():
        dst.parent.mkdir(exist_ok=True)
        import requests
        page = requests.get(URL + code, timeout=20, headers={'User-Agent': 'Mozilla/5.0'})
        page.raise_for_status()
        data = page.content
        check(b'text/template' in data and b'zcfzb_' in data, code)
        dst.write_bytes(data)
    return dst


def parse(doc):
    for match in re.finditer(r'<script[^>]*id="((?:zcfzb|lrb|xjllb)_[a-z]+)"[^>]*>(.*?)</script>', doc, re.S):
        name = match[1]
        key = KEYS[name.split('_')[0]]
        section = ''
        for row in re.finditer(r'<tr\b[^>]*>(.*?)</tr>', match[2], re.S):
            cols = re.findall(r'<td\b[^>]*>(.*?)</td>', row[1], re.S)
            if not cols:
                continue
            label = html.unescape(re.sub(r'<[^>]*>', '', cols[0])).strip()
            names = list(dict.fromkeys(re.findall(r'value\.([A-Z0-9_]+)', row[1])))
            if not names:
                if label != '暂无数据':
                    section = label
                continue
            check(len(names) == 1, name + ' ' + label)
            k = names[0]
            if key == 'profit' and 'font-bold' in row[0]:
                section = label.splitlines()[0]
            if key == 'cashflow' and k == 'RATE_CHANGE_EFFECT':
                section = '现金及现金等价物变动'
            if key == 'balance' and k in ('ASSET_OTHER', 'ASSET_BALANCE', 'TOTAL_ASSETS'):
                section = '资产'
            if key == 'balance' and k in ('LIAB_OTHER', 'LIAB_BALANCE', 'TOTAL_LIABILITIES'):
                section = '负债'
            if key == 'balance' and k in ('LIAB_EQUITY_OTHER', 'LIAB_EQUITY_BALANCE', 'TOTAL_LIAB_EQUITY'):
                section = '负债和所有者权益'
            clean = re.sub(r'^(?:加|减|其中)[：:]\s*', '', label.splitlines()[0]).strip()
            yield dict(标识=key+'.'+k, 模板名=name, 分区=section, 标题=' / '.join(s.strip() for s in
                       label.splitlines() if s.strip()), 简称=clean,
                       起始行=doc.count('\n', 0, match.start(2) + row.start()) + 1)


def crosswalk():
    result, sources = [], []
    for org, code in SOURCES.items():
        p = source_file(code)
        rows = list(parse(p.read_text(encoding='utf8')))
        check(len({r['模板名'] for r in rows}) == 3, code)
        sources.append(dict(模板=org, 路径='templates/' + p.name, 网址=URL+code,
                            SHA256=hashlib.sha256(p.read_bytes()).hexdigest()))
        result.extend([dict(模板=org, **r, 网址=URL+code) for r in rows])
    save_csv('网页来源', pd.DataFrame(sources))
    save_csv('模板标题与行号', pd.DataFrame(result))
    links = defaultdict(list)
    for r in result:
        links[r['标识']].append(r)
    return links


def period(key, k):
    if key == 'balance':
        return '期末时点'
    if k in ('BASIC_EPS', 'DILUTED_EPS'):
        return '报告期每股收益'
    if key == 'cashflow' and k in ('BEGIN_CCE', 'BEGIN_CASH', 'BEGIN_CASH_EQUIVALENTS'):
        return '期初余额'
    if key == 'cashflow' and k in ('END_CCE', 'END_CASH', 'END_CASH_EQUIVALENTS'):
        return '期末余额'
    if key == 'cashflow' and k.startswith('END_CCE_'):
        return '期末调节项'
    return '报告期原值（通常年初累计）'


def describe(links, key, k, label, group):
    uid = key + '.' + k
    matches = links.get(uid, [])
    labels = list(dict.fromkeys(r['简称'] for r in matches))
    display = labels[0] if labels else label or k
    regions = {r['模板']: r['分区'] for r in matches}
    if key == 'profit':
        category = group or regions.get('通用') or '待核'
    else:
        category = next((v for v in regions.values() if v), group or '待核')
    path = [SHEETS[key]]
    if category in ('流动资产', '非流动资产'):
        path.append('资产')
    elif category in ('流动负债', '非流动负债'):
        path.append('负债')
    path.extend([category, display])
    status = '模板有对应键' if matches else '参考译名待核' if label else '无映射'
    return dict(标识=uid, 中文显示名=display, 科目路径=' / '.join(path), 匹配状态=status,
                疑点=WARN.get(uid, ''), 单位='元/股' if k in ('BASIC_EPS', 'DILUTED_EPS') else '元',
                时间口径=period(key, k), 平衡项目='_BALANCE' in k or '平衡项目' in display,
                补充资料=category == '补充资料', 模板标题变体=' | '.join(labels),
                **{org+'分区': regions.get(org, '') for org in SOURCES},
                原参考名=label, 参考分组=group)
