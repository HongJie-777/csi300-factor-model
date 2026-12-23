"""Point-in-time alignment of Chinese macro announcements. Cached replay by default."""
import argparse
import json
import re
import time
from urllib.parse import urljoin
from bs4 import BeautifulSoup
import pandas as pd
import requests
from scripts.raw_panel_v4 import DATA, get_axes

ROOT=DATA/'macro'
D=ROOT/'source'
NBS='https://www.stats.gov.cn/sj/zxfb/'
CM='https://www.chinamoney.com.cn/ags/ms/cm-u-bk-currency/LprHis'
SERIES=['cpi_yoy','ppi_yoy','income_ytd','lpr_1y','lpr_5y']
# The public NBS news listing starts in Dec 2021 for this snapshot.
CALENDAR=['2020-12-09','2021-01-11','2021-02-10','2021-03-10','2021-04-09','2021-05-11',
          '2021-06-09','2021-07-09','2021-08-09','2021-09-09','2021-10-14','2021-11-10']
EARLY=[1900876,1900970,1901052,1901160,1901246,1901296,1901297]

def cached(key,url,refresh=False):
    p=D/key
    if refresh or not p.exists():
        for attempt in range(3):
            try:
                r=requests.get(url,timeout=18,headers={'User-Agent':'Mozilla/5.0'})
                r.raise_for_status()
                if 'Please enable JavaScript' in r.text:
                    raise ValueError('no article in response')
                p.write_bytes(r.content)
                time.sleep(.3)
                break
            except (requests.RequestException,ValueError):
                if attempt==2:raise
                time.sleep(attempt+1)
    return p.read_text('utf-8-sig')

def article(u):
    h=BeautifulSoup(cached(u.split('/')[-1],u),'lxml')
    return re.sub(r'\s+','',' '.join(h.stripped_strings))

def catalog(refresh):
    frozen=D/'nbs_releases.csv'
    if frozen.exists() and not refresh:
        return pd.read_csv(frozen).values.tolist()
    records=set()
    for n in range(67):
        page=NBS+(f'index_{n}.html' if n else '')
        h=BeautifulSoup(cached(f'nbs_{n}.html',page,refresh),'lxml')
        for a in h.select('li a.pc_1600[href]'):
            title=a.get('title',a.get_text(strip=True))
            span=a.find_next_sibling('span')
            if span and re.search('居民消费价格|工业生产者出厂价格|居民收入和消费支出',title):
                records.add((span.get_text(strip=True),title,urljoin(NBS,a['href'])))
    if frozen.exists():
        records.update(map(tuple,pd.read_csv(frozen).values.tolist()))
    for n in EARLY:
        u=NBS+f'202302/t20230203_{n}.html'
        s=article(u)
        date=re.search(r'20\d\d/\d\d/\d\d',s).group().replace('/','-')
        records.add((date,s.split('-国家统计局')[0],u))
    pd.DataFrame(sorted(records),columns=['release_date','title','url']).to_csv(frozen,index=False)
    return sorted(records)

def events(last,refresh=False):
    data=[]
    def record(k,p,d,v,src,url,quality):
        data.append((k,str(p),pd.Timestamp(d),float(v),src,url,quality))
    em={}
    for i,(key,col) in enumerate([('cpi','全国-同比增长'),('ppi','当月同比增长')]):
        p=D/(key+'.csv')
        if not p.exists() or refresh:
            import akshare as ak
            getattr(ak,'macro_china_'+key)().to_csv(p,index=False)
        df=pd.read_csv(p)
        em[key]=dict(zip(df['月份'],df[col]))
        for d in CALENDAR:
            period=pd.Period(d,'M')-1
            val=em[key][period.strftime('%Y年%m月份')]
            record(SERIES[i],period,d,round(val,1),'Eastmoney/AkShare','https://data.eastmoney.com/cjsj/'+key+'.html','manual_calendar')
    for d,t,u in catalog(refresh):
        if pd.Timestamp(d)>last:continue
        if '居民收入和消费支出' in t:
            s=article(u)
            income=re.search(r'全国居民人均可支配收入([\d,]+)元',s)
            assert income and d.replace('-','/') in s[:200]
            record('income_ytd',pd.Period(d,'Q')-1,d,income[1].replace(',',''),'NBS',u,'article')
            continue
        key='cpi' if '居民消费价格' in t else 'ppi'
        p=pd.Period(d,'M')-1
        assert f'{p.year}年{p.month}月份' in t
        expected=round(em[key][p.strftime('%Y年%m月份')],1)
        src='NBS'
        how='headline'
        rx=r'同比(?:均)?(?:(上涨|下降)([\d.]+)%|持平)'
        match=re.search(rx,t)
        if match is None:
            how='article'
            try:
                body=article(u).split('分享到：')[-1][:220]
                match=re.search(rx,body)
            except (requests.RequestException,ValueError):
                pass
        if match:
            v=float(match[2] or 0)*(-1 if match[1]=='下降' else 1)
            assert abs(v-expected)<.11,(d,t,v,expected)
        else:
            src='Eastmoney/AkShare + NBS date'
            how='secondary_value'
            v=expected
        record(key+'_yoy',p,d,v,src,u,how)
    for yr in range(2020,last.year+1):
        u=f'{CM}?lang=CN&strStartDate={yr}-01-01&strEndDate={yr}-12-31'
        rows=json.loads(cached(f'cm_{yr}.json',u,refresh))['records']
        for r in rows:
            d=r['showDateCN']
            if pd.Timestamp(d)>last:continue
            for term in ['1Y','5Y']:
                record('lpr_'+term.lower(),pd.Period(d,'M'),d,r[term],'ChinaMoney',u,'quoted')
    e=pd.DataFrame(data,columns=['series','period','release_date','value','source','url','quality'])
    e=e.sort_values(['series','release_date']).reset_index(drop=True)
    assert not e.duplicated(['series','period']).any() and e.value.notna().all()
    for k,g in e.groupby('series'):
        freq='Q' if k=='income_ytd' else 'M'
        assert list(pd.period_range(g.period.iloc[0],g.period.iloc[-1],freq=freq).astype(str))==g.period.tolist()
    return e

def align(e,dates):
    z=pd.DataFrame(dict(date=pd.DatetimeIndex(dates).astype('datetime64[ns]')))
    for k in SERIES:
        a=e[e.series==k][['release_date','value','period']].sort_values('release_date')
        z=pd.merge_asof(z,a,left_on='date',right_on='release_date',allow_exact_matches=False)
        assert (z.release_date<z.date).all() and z.value.notna().all(),k
        z[k+'_age']=(z.date-z.release_date).dt.days
        z=z.rename(columns={'value':k,'release_date':k+'_release','period':k+'_period'})
    return z

if __name__=='__main__':
    D.mkdir(parents=True,exist_ok=True)
    parser=argparse.ArgumentParser()
    parser.add_argument('--refresh',action='store_true')
    dates, _, _ = get_axes()
    e=events(dates[-1],parser.parse_args().refresh)
    daily=align(e,dates)
    e.to_csv(ROOT/'events.csv',index=False)
    daily.to_parquet(ROOT/'daily.parquet',index=False)
    print(e.groupby(['series','quality']).size())
    print(daily.loc[[0,len(daily)-1],['date']+SERIES],len(daily))
