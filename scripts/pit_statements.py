"""Build per-table filing ledger and daily as-of pointers, no overwriting source rows.
Pointers refer to version snapshots, not proof of an original historical vintage.
"""
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scripts.raw_panel_v4 import BASE, DATA as RAW, get_axes

DEST=RAW/'point_in_time'
REPORT=BASE/'output/financial_fields/disclosures'
FIELDS={'balance':['TOTAL_ASSETS','TOTAL_LIABILITIES','TOTAL_EQUITY','TOTAL_PARENT_EQUITY'],
        'profit':['OPERATE_INCOME','OPERATE_PROFIT','NETPROFIT','PARENT_NETPROFIT'],
        'cashflow':['NETCASH_OPERATE','NETCASH_INVEST','NETCASH_FINANCE']}
KEY=['REPORT_DATE','NOTICE_DATE','UPDATE_DATE']
def source(k,codes):
    rows=[]
    for c in codes:
        file=RAW/'fin'/k/(c+'.parquet')
        p=pq.ParquetFile(file)
        cols=['code','CURRENCY']+KEY+[x for x in FIELDS[k] if x in p.schema_arrow.names]
        df=p.read(columns=cols,use_threads=False).to_pandas()
        assert df.code.eq(c).all()
        df['source_row']=np.arange(len(df),dtype='int16')
        rows.append(df)
    return pd.concat(rows,ignore_index=True)

def pointers(ledger,key,dates,codes):
    # Resolve late revisions by report period first. Never roll back to an older period.
    start=dates.searchsorted(ledger[key],side='right')
    col=pd.Index(codes).get_indexer(ledger.code)
    ptr=np.zeros((len(dates)+1,len(codes)),dtype='int32')
    np.maximum.at(ptr,(start,col),ledger.id.to_numpy())
    np.maximum.accumulate(ptr,axis=0,out=ptr)
    ptr=ptr[:-1]
    known=np.r_[np.datetime64('1900-01-01'),ledger[key].to_numpy()]
    assert (known[ptr]<dates.to_numpy()[:,None]).all()
    return ptr

def build(k,dates,codes,eligible):
    df=source(k,codes)
    for col in KEY:df[col]=pd.to_datetime(df[col],errors='coerce')
    assert (df.NOTICE_DATE>df.REPORT_DATE).all()
    # Same issuer and statement. A match is only a heuristic, not a revision flag.
    df['routine']=pd.MultiIndex.from_frame(df[['code','UPDATE_DATE']]).isin(pd.MultiIndex.from_frame(df[['code','NOTICE_DATE']]))
    df['updated']=df.UPDATE_DATE>df.NOTICE_DATE
    df['late_nonroutine']=df.updated & ~df.routine
    df['known_proxy']=df.NOTICE_DATE.where(~df.late_nonroutine,df.UPDATE_DATE)
    df['known_safe']=df[['NOTICE_DATE','UPDATE_DATE']].max(axis=1)
    df['currency']=df.CURRENCY.fillna('unknown')
    keep=(df.currency=='CNY')&df.UPDATE_DATE.notna()&df.REPORT_DATE.dt.is_quarter_end
    info={'table':k,'rows':len(df),'duplicates':int(df.duplicated(['code','REPORT_DATE']).sum()),'excluded':int((~keep).sum()),
          'nonroutine':int((~df.routine).sum()),'updated_later':int(df.updated.sum()),'heuristic_routine_later':int((df.updated&df.routine).sum())}
    if k=='balance':
        check=(df.TOTAL_ASSETS-df.TOTAL_LIABILITIES-df.TOTAL_EQUITY).abs()/df.TOTAL_ASSETS.abs().clip(lower=1.)
        info['identity_rows']=int(check.count())
        info['identity_max_error']=float(check.max())
    df=df[keep].sort_values(['code','REPORT_DATE','UPDATE_DATE']).drop_duplicates(['code','REPORT_DATE'],keep='last').reset_index(drop=True)
    public=pd.read_parquet(DEST/'actual_publish.parquet')
    df=df.merge(public,on=['code','REPORT_DATE'],how='left',validate='1:1',sort=False)
    # No schedule inferred from this vendor's last update. Missing actual reports stay unavailable.
    df['known_actual']=df[['NOTICE_DATE','ACTUAL_PUBLISH_DATE']].max(axis=1,skipna=False)
    df['id']=np.arange(1,len(df)+1,dtype='int32')
    info['actual_matched']=int(df.known_actual.notna().sum())
    info['notice_early']=int((df.NOTICE_DATE<df.ACTUAL_PUBLISH_DATE).sum())
    info['notice_late']=int((df.NOTICE_DATE>df.ACTUAL_PUBLISH_DATE).sum())
    df.loc[df.NOTICE_DATE!=df.ACTUAL_PUBLISH_DATE,['code']+KEY+['ACTUAL_PUBLISH_DATE']].to_csv(REPORT/(k+'_check.csv'),index=False)
    df.to_parquet(DEST/(k+'_events.parquet'),index=False)
    panel={}
    for name,key in [('proxy','known_proxy'),('safe','known_safe'),('notice','NOTICE_DATE'),('actual','known_actual')]:
        ptr=pointers(df,key,dates,codes)
        panel[k+'_'+name]=ptr.flatten()
        info['coverage_'+name]=float((ptr[eligible]>0).mean())
    use=eligible.flatten()
    p=panel[k+'_proxy'][use]
    s=panel[k+'_safe'][use]
    info['older_or_missing_safe']=float((p!=s).mean())
    act=panel[k+'_actual'][use]
    info['actual_diff_notice']=float((act!=panel[k+'_notice'][use]).mean())
    info['actual_diff_safe']=float((act!=s).mean())
    valid=(p!=0)&(s!=0)&(p!=s)
    period=np.r_[0,df.REPORT_DATE.dt.to_period('Q').astype('int64').to_numpy()]
    info['median_gap_quarters_when_both_differ']=float(np.median(period[p[valid]]-period[s[valid]])) if valid.any() else 0
    print(info,flush=True)
    return panel,info,df.set_index(['code','REPORT_DATE']).NOTICE_DATE.rename(k)

def trading_axes():
    """Use the raw exchange calendar including warmup. No trained-model cache is needed."""
    _, codes, dates = get_axes()
    raw = pd.read_parquet(RAW/'daily/daily_panel.parquet')
    raw['date'] = pd.to_datetime(raw.date)
    daily = raw.pivot(index='date', columns='code', values='tradestatus')
    if not daily.columns.equals(codes) or not daily.index.equals(dates):
        raise ValueError('Stock universe or daily calendar differs from the metadata')
    active = raw.loc[raw.tradestatus == 1]
    if not (active[['open', 'hfq_factor']] > 0).all().all():
        raise ValueError('Invalid open price or adjustment factor on a trading day')
    return dates, codes.to_numpy(), daily.eq(1).fillna(False).to_numpy(dtype=bool), raw


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    REPORT.mkdir(parents=True,exist_ok=True)
    dates,codes,ok,raw=trading_axes()
    use=ok&(dates.year>=2021)[:,None]&(dates.year<=2025)[:,None]
    info=[]; nots=[]
    panel={'date':np.repeat(dates,len(codes)),'code':np.tile(codes,len(dates)),'eligible':ok.flatten()}
    for k in FIELDS:
        z,stats,n=build(k,dates,codes,use)
        panel.update(z); info.append(stats);nots.append(n)
    a=raw[raw.tradestatus==1]
    invalid=((a.high<a[['open','low','close']].max(axis=1))|(a.low>a[['open','high','close']].min(axis=1))|(a.hfq_factor<=0)|(a.volume<=0)|(a.amount<=0))
    grouped=pd.concat(nots,axis=1)
    diff=grouped.nunique(axis=1)>1
    grouped[diff].to_csv(REPORT/'different_notices.csv')
    pd.DataFrame(panel).to_parquet(DEST/'daily_ids.parquet',index=False)
    pd.DataFrame(info).to_csv(REPORT/'filing_audit.csv',index=False)
    rpt=dict(ohlc_or_activity_issues=int(invalid.sum()),rows=len(raw),suspensions=int((raw.tradestatus==0).sum()),
             different_notice_dates=int(diff.sum()),sample_eligible_stock_days=int(use.sum()),duplicates=0)
    print(rpt)
    (REPORT/'panel_checks.json').write_text(json.dumps(rpt,indent=2))
if __name__=='__main__':
    main()
