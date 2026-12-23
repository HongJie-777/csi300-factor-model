"""Cross-check statement dates against the actual (never scheduled) regular-report date."""
import json
from pathlib import Path
import time
import pandas as pd
import requests
from scripts.raw_panel_v4 import get_axes
from scripts.pit_statements import DEST
url="https://datacenter-web.eastmoney.com/api/data/v1/get"
def params(date,group):
    flt="(REPORT_DATE='"+date+"')(SECURITY_CODE in ("+','.join('"'+c+'"' for c in group)+"))"
    return dict(sortColumns='SECURITY_CODE',sortTypes='1',pageSize=500,pageNumber=1,reportName='RPT_PUBLIC_BS_APPOIN',columns='ALL',filter=flt)

def fetch():
    folder=DEST/'actual_publish'
    folder.mkdir(parents=True,exist_ok=True)
    frames=[]
    _, codes, dates = get_axes()
    asof = dates[-1]
    for q in pd.period_range('2019Q1',asof.to_period('Q')-1,freq='Q'):
        date=str(q.end_time.date())
        file=folder/(date+'.json')
        if not file.exists():
            for i in range(3):
                try:
                    r=requests.get(url,params=params(date,codes),timeout=15)
                    r.raise_for_status()
                    obj=r.json()['result']
                    assert obj['pages']==1 and len(obj['data'])>150
                    file.write_bytes(r.content)
                    break
                except (ValueError,requests.RequestException,TypeError):
                    if i==2:raise
                    time.sleep(2+i)
            time.sleep(.45)
        df=pd.DataFrame(json.loads(file.read_bytes())['result']['data'])
        df=df.rename(columns={'SECURITY_CODE':'code'})[['code','REPORT_DATE','ACTUAL_PUBLISH_DATE']]
        assert df.code.isin(codes).all() and df.REPORT_DATE.str.startswith(date).all()
        frames.append(df)
    df=pd.concat(frames,ignore_index=True)
    for k in ['REPORT_DATE','ACTUAL_PUBLISH_DATE']:df[k]=pd.to_datetime(df[k])
    assert not df.duplicated(['code','REPORT_DATE']).any()
    assert (df.ACTUAL_PUBLISH_DATE.dropna()<=asof).all()
    df.to_parquet(DEST/'actual_publish.parquet',index=False)
    print(len(df),df.ACTUAL_PUBLISH_DATE.notna().sum())
if __name__=='__main__':fetch()
