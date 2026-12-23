"""Source-first test of selected consolidated items, plus explicit CNINFO corrections.
Fixed document/page references are a reviewed sample, not a general-purpose PDF parser.
"""
from decimal import Decimal
from functools import lru_cache
import hashlib
import re

import numpy as np
import pandas as pd
import pypdfium2 as pdf

from scripts.filing_sources_v5 import BASE, ROOT, OUT
from train.raw_v4 import RawPanel

# Published PDF page numbers, including covers. Group columns only. Report unit in CNY.
# First three ranges are balance, profit (YTD), cash flow. 1-based and inclusive.
# For quarterly filings containing a single-quarter column, explicitly select YTD.
M = 1_000_000
PAGES = {
    1224721971: ('2509',1000,5,8,8,10,11,12),
    1225625003: ('2609',1,9,10,11,12,13,14),
    1219313047: ('2312',10000,115,117,120,121,124,125),
    1221432744: ('2409',10000,6,9,9,11,12,13),
    1222806982: ('2412',1000,114,116,119,120,123,124),
    1219306493: ('2312',M,122,123,126,127,134,135),
    1221432574: ('2409',M,29,29,31,31,33,33),
    1219411922: ('2312',1,172,174,178,179,189,191),
    1221555199: ('2409',1,8,9,10,11,12,13),
    1224735112: ('2509',1,9,10,11,12,13,14),
    1216129433: ('2212',M,150,152,153,154,157,158),
    1219376072: ('2312',M,145,147,148,149,152,153),
    1221451424: ('2409',M,23,24,25,26,27,28),
    1216260028: ('2212',M,109,110,113,113,117,118),
    1219426152: ('2312',M,104,105,108,108,112,113),
    1222910598: ('2412',M,96,97,100,100,108,109),
    1221577046: ('2409',M,9,10,11,12,13,15),
    1224773689: ('2509',M,6,7,8,9,10,12),
    1212643055: ('2112',1,79,80,81,81,82,82),
    1216203572: ('2212',1,79,80,81,81,82,82),
    1219407512: ('2312',1,86,87,88,88,89,89),
    1222896592: ('2412',1,88,89,92,92,94,94),
    1216525919: ('2303',1,7,9,9,11,12,13),
    1219862740: ('2403',1,7,9,9,11,12,13),
    1220949276: ('2406',1,48,50,53,54,56,57),
    1221560740: ('2409',1,8,10,10,12,13,14),
    1223374679: ('2503',1,6,8,8,10,11,12),
    1219873652: ('2403',1,3,6,6,8,9,10),
    1223311586: ('2503',1,3,6,6,8,8,9),
    1224596951: ('2506',1,31,33,36,38,40,41),
    1224774300: ('2509',1,4,6,6,8,9,10),
}
# Original and reissued filings. A second publication does not imply the statements changed.
REISSUE = {1216203572:1224831827, 1219407512:1224831829, 1222896592:1224831828,
           1219862740:1223249781, 1220949276:1223249764, 1221560740:1223249786,
           1223311586:1225273125, 1224596951:1225273126, 1224774300:1225273123}
for src, dst in REISSUE.items():
    PAGES[dst] = PAGES[src]
PAGES[1225273126] = ('2506',1,31,33,35,37,39,40)
PAGES[1225273125] = ('2503',1,4,6,6,8,9,10)

# Only take fields with comparable printed captions. No matching by vendor values.
PATTERNS = {
    'balance': {'TOTAL_ASSETS': '资产总计', 'TOTAL_LIABILITIES':'负债合计',
                'TOTAL_EQUITY':'(?:所有者|股东)权益(?:（或股东权益）)?合计'},
    'profit': {'OPERATE_INCOME':'(?:一、|其中[:：])?营业收入(?:合计)?',
               'OPERATE_PROFIT':'[二三四]、营业利润', 'NETPROFIT':'[四五六]、净利润',
               'PARENT_NETPROFIT':r'(?:[12][.．、])?归属于?母公司(?:所有者|股东)的?净利润'},
    'cashflow':{'NETCASH_'+k: v+r'活动.{0,14}现金流量净额' for k,v in
                [('OPERATE','经营'),('INVEST','投资'),('FINANCE','筹资')]}}
NUMBER = re.compile(r'(?<![\d,])(?:[-−－]|\()?[\d]{1,3}(?:,\d{3})+(?:\.\d+)?\)?')
NOTICE_NUM = re.compile(r'-?(?:\d+,)*\d+\.\d{2,4}')
OUT.mkdir(exist_ok=True, parents=True)


def check(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def csv(key, frame):
    frame.to_csv(OUT / (key+'.csv'), index=False, encoding='utf-8-sig')


def parse(s):
    return Decimal(s.replace(',','').replace('(','-').replace(')','').replace('−','-').replace('－','-'))


@lru_cache(maxsize=None)
def pages(docid):
    path = ROOT/'pdf'/f'{docid}.pdf'
    result = []
    with pdf.PdfDocument(path) as doc:
        for j,page in enumerate(doc,1):
            if docid in PAGES and j > max(PAGES[docid][2:]):
                page.close()
                break
            text = page.get_textpage()
            result.append(text.get_text_bounded().replace('\r',''))
            text.close()
            page.close()
    return result


def lines(docid, start, end):
    for n in range(start, end+1):
        for line in pages(docid)[n-1].splitlines():
            yield n, line.strip()


def fields(docid):
    period, mult, *bounds = PAGES[docid]
    for j,(table, items) in enumerate(PATTERNS.items()):
        start, end = bounds[j*2:j*2+2]
        data = list(lines(docid, start, end))
        for key, regex in items.items():
            if key == 'OPERATE_INCOME' and docid in (1221555199,1224735112,1225625003):
                regex = '一、营业总收入'
            if key == 'PARENT_NETPROFIT' and docid in (1219306493,1221432574):
                continue  # no separate parent line in this table
            if docid == 1219411922 and key == 'NETCASH_FINANCE':
                regex = r'䶠૏ࡴԈфࣿ'  # embedded font; manually checked page 191
            if docid == 1219411922 and key == 'TOTAL_EQUITY':
                regex = r'ਁБߓञՠઋ'
            for i,(n,line) in enumerate(data):
                # PDF text runs occasionally join successive rows.
                if docid in (1219407512,1224831827,1224831828,1224831829):
                    if key == 'PARENT_NETPROFIT' and '归属于母公司股东的净利润' in line:
                        line = line[line.index('归属于母公司股东的净利润'):]
                    if key == 'TOTAL_EQUITY' and ' - 股东权益合计' in line:
                        line = line[line.index(' - 股东权益合计')+3:]
                    if docid == 1224831828:
                        for token in ('三、营业利润','五、净利润'):
                            if token in line and token[2:] in regex:
                                line = line[line.index(token):]
                caption = re.sub(r'\s+', '',line).replace('(已重述)','').replace('（1-9月已重述）','')
                if key=='PARENT_NETPROFIT' and caption:
                    caption += ''.join(s.replace(' ','') for _,s in data[i+1:i+3])
                if not re.match(regex, caption):
                    continue
                nums = NUMBER.findall(line)
                if not nums and key == 'OPERATE_INCOME' and caption == '一、营业收入':
                    continue
                for step in (1, 2, 3):
                    if nums or i+step >= len(data):
                        break
                    line += ' '+data[i+step][1]
                    nums = NUMBER.findall(line)
                if not nums:
                    continue
                offset = 2 if (docid == 1221432574 and table == 'profit') else 0
                yield table, key, n, line, offset, nums, mult
                break
            else:
                raise ValueError((docid, table, key, 'missing caption'))


def ranges(docid, table):
    bounds = PAGES[docid][2:]
    j = list(PATTERNS).index(table)*2
    return bounds[j], bounds[j+1]

# The order was read from the three sets of amendment tables. Require both layouts,
# arithmetic, labels, and confirmation in the original and reissued report.
BALANCE = """OTHER_CURRENT_ASSET 其他流动资产
TOTAL_CURRENT_ASSETS 流动资产合计
DEFER_TAX_ASSET 递延所得税资产
TOTAL_NONCURRENT_ASSETS 非流动资产合计
TOTAL_ASSETS 资产总计
TAX_PAYABLE 应交税费
TOTAL_OTHER_PAYABLE 其他应付款
OTHER_CURRENT_LIAB 其他流动负债
TOTAL_CURRENT_LIAB 流动负债合计
TOTAL_LIABILITIES 负债合计
UNASSIGN_RPOFIT 未分配利润
TOTAL_PARENT_EQUITY 归属于母公司所有者权益合计
MINORITY_EQUITY 少数股东权益
TOTAL_EQUITY 所有者权益合计
TOTAL_LIAB_EQUITY 负债和所有者权益总计"""
PROFIT = """TOTAL_OPERATE_INCOME 营业总收入
OPERATE_INCOME 营业收入
TOTAL_OPERATE_COST 营业总成本
OPERATE_COST 营业成本
SALE_EXPENSE 销售费用
OPERATE_PROFIT 营业利润
TOTAL_PROFIT 利润总额
INCOME_TAX 所得税费用
NETPROFIT 净利润
CONTINUED_NETPROFIT 持续经营净利润
PARENT_NETPROFIT 归属于母公司股东的净利润
MINORITY_INTEREST 少数股东损益
TOTAL_COMPRE_INCOME 综合收益总额
PARENT_TCI 归属于母公司所有者的综合收益总额
MINORITY_TCI 归属于少数股东的综合收益总额
BASIC_EPS 基本每股收益
DILUTED_EPS 稀释每股收益"""


def notice_rows(docid):
    is_w = docid == 1225273122
    expected = [('balance', *x.split()) for x in BALANCE.splitlines()] if is_w else []
    expected += [('profit', *x.split()) for x in PROFIT.splitlines()[:17 if is_w else 4]]
    ids = [1223311586,1224596951,1224774300] if is_w else [1219862740,1220949276,1221560740]
    rows = []
    label = ''
    for n, line in lines(docid, 2, 5 if is_w else 3):
        nums = NOTICE_NUM.findall(line)
        if len(nums) != 3:
            label += line
            continue
        table, key, name = expected[len(rows) % len(expected)]
        src = ids[len(rows) // len(expected)]
        label += line.split(nums[0])[0]
        check(name in re.sub(r'\s+', '',label), (docid,n,key,name,label[-60:]))
        a,b,c = map(parse, nums)
        old, new, change = (a,c,b) if is_w else (a,b,c)
        check(abs(old+change-new) <= Decimal('0.000001'),(src,key,old,change,new))
        orig, rev = [], []
        for srcfile, x, dest in [(src,old,orig),(REISSUE[src],new,rev)]:
            for page, txt in lines(srcfile, *ranges(srcfile, table)):
                if x in [parse(s) for s in NOTICE_NUM.findall(txt)]:
                    dest.append(page)
            check(dest, (srcfile,key,x,'not found'))
        rows.append((src, table, key, name, old,new,n,min(orig),min(rev),line))
        label = ''
    check(len(rows) == len(expected)*3, (docid,len(rows)))
    return rows


def deduction():
    # Non-recurring-item-adjusted attributable profit is a separate issuer-provided KPI.
    for i,j,n,m,k in [(1223311586,1225273125,1,1,0),(1224596951,1225273126,7,6,0),
                      (1224774300,1225273123,1,1,1)]:
        def find(doc,page):
            s = re.sub(r'\s+', ' ',pages(doc)[page-1])
            start = re.search(r'\s*'.join('归属于上市公司股东的扣除非经常性损益的净利润'),s)
            check(start,doc)
            return parse(NUMBER.findall(s[start.end():])[k])
        yield i, 'profit', 'DEDUCT_PARENT_NETPROFIT','扣非归母净利润',find(i,n),find(j,m),None,n,m,'主要会计数据和财务指标'

# Later columns are evidence only. A comparative amount must not replace a historical print.
# (later doc, zero-based group column, include year-end balance, type)
COMPARE = {
    1219313047: (1222806982,1,True,'单位变化'),
    1221432744: (1224721971,1,False,'单位变化'),
    1216129433: (1219376072,1,True,'保险准则重述'),
    1216260028: (1222910598,2,True,'保险准则重述'),
    1219426152: (1222910598,1,True,'保险准则重述'),
    1221555199: (1224735112,1,False,'标准仓单重述'),
    1224735112: (1225625003,1,False,'标准仓单重述'),
    1221577046: (1224773689,1,False,'同期比较'),
    1216525919: (1219862740,1,False,'同期比较'),
    1219873652: (1223311586,1,False,'同期比较'),
}
for a,b in REISSUE.items():
    COMPARE[a] = (b,0,True,'更正后全文')


def val_at(info, column=None):
    n, raw, offset, nums, mult = info
    col = offset if column is None else column
    x = parse(nums[col])
    return n, x*mult, Decimal(10)**x.as_tuple().exponent*mult, raw


def audit():
    meta = pd.read_csv(OUT/'来源.csv',dtype={'code':str}).set_index('docid',verify_integrity=True)
    data = {}
    for i in set(PAGES) | {1224831826,1223249748,1225273122}:
        check(hashlib.sha256((ROOT/'pdf'/f'{i}.pdf').read_bytes()).hexdigest()==meta.loc[i,'sha256'], i)
    for i in PAGES:
        data[i] = {(t,k):info for t,k,*info in fields(i)}
        check(len(data[i]) == (9 if i in (1219306493,1221432574) else 10), (i,'missing cells'))
        v = lambda name: val_at(data[i]['balance',name])[1]
        check(abs(v('TOTAL_ASSETS')-v('TOTAL_LIABILITIES')-v('TOTAL_EQUITY')) <= PAGES[i][1],
              (i,'balance identity'))
    # Core: selected initial reports in sample. Comparative documents from 2026 are
    # strictly for provenance; no return data are read or used.
    events = {t:pd.read_parquet(BASE/'data/raw_v4'/(t+'_events.parquet')).set_index(
              ['code','REPORT_DATE'],verify_integrity=True) for t in PATTERNS}
    rows = {}
    def add(i,t,k,old,n,precision,raw,src2=None,new=None,n2=None,unit2=None,reason='',
            notice=None,noticepage=None):
        c = meta.loc[i,'code']
        period = pd.Period('20'+PAGES[i][0][:2]+'-'+PAGES[i][0][2:],freq='M').end_time.normalize()
        r = events[t].loc[(c,period)]
        check(pd.Timestamp(meta.loc[i,'published'])==r.ACTUAL_PUBLISH_DATE, (i,r.ACTUAL_PUBLISH_DATE))
        check(r.known_actual >= r.ACTUAL_PUBLISH_DATE, i)
        if src2:
            check(meta.loc[src2,'code']==c and meta.loc[src2,'published']>meta.loc[i,'published'],src2)
        value = Decimal(str(r[k]))
        check(value.is_finite(), (i,t,k,value))
        diff = value - old
        tol = Decimal('0.00001')
        same = abs(diff) <= tol
        revised = new is not None and abs(value-new) <= max(tol,unit2/2)
        if same:
            state = '原值一致'
        elif abs(diff) <= precision/2:
            state = '原表精度内'
        elif reason == '单位变化' and revised and abs(diff) <= (precision+unit2)/2:
            state = '后表精度内'
        elif revised and reason in ('更正后全文','保险准则重述','标准仓单重述'):
            state = '命中后续更正或重述'
        else:
            state = '差异待查'
        row = dict(code=c,company=meta.loc[i,'company'],template=r.ORG_TYPE,period=period,
                   table=t,field=k,event_id=int(r.id),original_date=r.ACTUAL_PUBLISH_DATE,
                   known_date=r.known_actual,updated=r.UPDATE_DATE,original=float(old),snapshot=float(value),
                   difference=float(diff),precision=float(precision),status=state,
                   later=float(new) if new is not None else None,later_type=reason,
                   later_date=meta.loc[src2,'published'] if src2 else None,
                   original_doc=str(i),page=n,original_url=meta.loc[i,'url'],
                   later_doc=str(src2) if src2 else '',later_page=n2,later_url=meta.loc[src2,'url'] if src2 else '',
                   notice_doc=str(notice) if notice else '',notice_page=noticepage,source_line=raw)
        idkey=(i,t,k)
        if idkey in rows:
            check(all(rows[idkey][key] == row[key] for key in ['original','later']),idkey)
            row.update(page=rows[idkey]['page'], later_page=rows[idkey]['later_page'])
        rows[idkey]=row

    for i,entries in data.items():
        if i in REISSUE.values() or i in [1224721971,1225625003]:
            continue
        for (t,k),info in entries.items():
            n,old,unit,line = val_at(info)
            other = {}
            if i in COMPARE:
                j,col,balance,typ = COMPARE[i]
                if t != 'balance' or balance:
                    n2,new,unit2,_ = val_at(data[j][t,k],col)
                    other = dict(src2=j,new=new,n2=n2,unit2=unit2,reason=typ)
            add(i,t,k,old,n,unit,line,**other)
    for notice in (1223249748,1225273122,None):
        for i,t,k,label,old,new,pg,n,n2,line in notice_rows(notice) if notice else deduction():
            add(i,t,k,old,n,Decimal(10)**old.as_tuple().exponent, label+' '+line,REISSUE[i],new,n2,
                Decimal(10)**new.as_tuple().exponent, '更正后全文',notice,pg)
    frame = pd.DataFrame(rows.values()).sort_values(['code','period','table','field'])
    check(not frame.duplicated(['code','period','table','field']).any(),'duplicate')
    for col in ['notice_page','later_page']:
        frame[col] = frame[col].astype('Int64')
    return frame



CROSS = '命中后续更正或重述'
LEGACY = {'balance':{'TOTAL_ASSETS','TOTAL_LIABILITIES','TOTAL_EQUITY','TOTAL_PARENT_EQUITY'},
          'profit':{'OPERATE_INCOME','OPERATE_PROFIT','NETPROFIT','PARENT_NETPROFIT'},
          'cashflow':{'NETCASH_OPERATE','NETCASH_INVEST','NETCASH_FINANCE'}}


def impacts(frame):
    panel = RawPanel()
    dates = panel.dates
    ptr = {t:panel._read(t+'_id') for t in PATTERNS}
    changed = np.zeros(panel.tradable.shape, dtype=int)
    legacy = np.zeros_like(changed)
    boundary = np.zeros_like(changed)
    reviewed = np.zeros_like(changed)
    exposures = []
    for r in frame.itertuples():
        c = panel.codes.index(r.code)
        current = (ptr[r.table][:,c] == r.event_id) & panel.tradable[:,c]
        check(current.any(),(r.code,r.period,'no active trading day'))
        x,ok = panel.field(r.table,r.field)
        check((x[current,c]==r.snapshot).all() and ok[current,c].all(),r)
        check((dates[current] > np.datetime64(r.known_date)).all(),r)
        reviewed[current,c] += 1
        active = np.zeros(len(dates), dtype=bool)
        if r.status == CROSS:
            active = current & (dates <= np.datetime64(r.later_date))
            changed[active,c] += 1
            if r.field in LEGACY[r.table]:
                legacy[active,c] += 1
            if r.later_date > '2025-12-31':
                boundary[active,c] += 1
        exposures.append((str(dates[current][0]),str(dates[current][-1]),int(current.sum()),int(active.sum())))
    for name,values in zip(['first_used','last_used','trading_days','different_days'], zip(*exposures)):
        frame[name] = values
    frame['v3_member'] = [r.field in LEGACY[r.table] for r in frame.itertuples()]
    ids,cols = np.where(reviewed)
    days = pd.DataFrame(dict(date=dates[ids],code=np.array(panel.codes)[cols],reviewed=reviewed[ids,cols],
                        changed=changed[ids,cols],v3_changed=legacy[ids,cols],later_2026=boundary[ids,cols]))
    csv('抽查股日',days)
    totals = {}
    for k,arr in [('抽查',reviewed),('更正或重述',changed),('其中旧11列',legacy),('后续证据在2026年',boundary)]:
        totals[k] = {'股日':int((arr>0).sum()), '单元':int(arr.sum()),
                     '公司':int((arr>0).any(0).sum()),'日期':int((arr>0).any(1).sum())}
    stats = pd.DataFrame(totals).T.rename_axis('范围').reset_index()
    csv('影响汇总',stats)
    print(stats.to_string(index=False))
    return frame


def save(frame):
    frame.to_parquet(ROOT/'audit.parquet', index=False)
    # Keep date layers separate. Only actual, explicitly reissued reports replace
    # the original for a given period. Later comparative columns remain audit-only.
    ledger = []
    for r in frame.itertuples():
        first = dict(code=r.code, period=r.period, table=r.table, field=r.field,
                     event_id=r.event_id, value=r.original, published=r.original_date,
                     known=r.known_date, doc=r.original_doc, page=r.page, version='首次披露')
        ledger.append(first)
        if r.later_type=='更正后全文':
            ledger.append(dict(first,value=r.later,published=pd.Timestamp(r.later_date),
                               known=pd.Timestamp(r.later_date),doc=r.later_doc,
                               page=r.later_page,version='更正后全文'))
    versions = pd.DataFrame(ledger).sort_values(['table','event_id','field','known'])
    check(not versions.duplicated(['table','event_id','field','known']).any(),'conflicting versions')
    versions.to_parquet(ROOT/'versions.parquet',index=False)
    csv('已核字段版本',versions)
    cols = {'company':'公司','code':'股票代码','template':'模板','period':'报告期','table':'报表',
            'field':'字段','original_date':'原公告日','known_date':'保守可知日','updated':'供应商更新日',
            'original':'原报值','snapshot':'V4快照','difference':'快照减原报','precision':'原报最小单位',
            'status':'核查结论','later':'后续披露值','later_type':'证据类型','later_date':'后续证据公告日',
            'original_doc':'原公告编号','page':'原文PDF页','original_url':'原文链接','later_doc':'后续公告编号',
            'later_page':'后续PDF页','later_url':'后续链接','notice_doc':'更正公告编号','notice_page':'更正公告PDF页',
            'source_line':'核对行','first_used':'样本内首日','last_used':'样本内末日','trading_days':'可交易股日',
            'different_days':'影响股日','v3_member':'属于V3列','event_id':'表内事件ID'}
    display = frame.rename(columns=cols)
    csv('原报逐项比对',display)
    csv('命中后续更正或重述',display[frame.status.eq(CROSS)])
    summary = frame.assign(hit=frame.status.eq(CROSS),exact=frame.status.eq('原值一致'),
                           precision_only=frame.status.eq('后表精度内')).groupby(
                           ['company','code','template','period'],as_index=False).agg(
            抽查项=('field','size'),原值一致=('exact','sum'),后表精度内=('precision_only','sum'),
            命中后续修订=('hit','sum'),首次使用=('first_used','min'),最后使用=('last_used','max'),
            影响股日=('different_days','max'),影响单元=('different_days','sum'))
    csv('分报告核查',summary.rename(columns=cols))
    print(summary[summary.影响股日>0].to_string(index=False))


if __name__=='__main__':
    frame = impacts(audit())
    print(frame.status.value_counts())
    save(frame)
