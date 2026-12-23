"""Recheck a small number of visually inspected original statement rows, not a full restatement history."""
import hashlib
import pandas as pd
import requests
from scripts.pit_statements import DEST,FIELDS,REPORT

# code, period, publication, PDF id, field, PDF page, unit, signed consolidated value
def collect():
    examples=[]
    for k,values,pages in [
        ('balance',[183993400,122069942,61923458,61166176],[6,7,7,7]),
        ('profit',[29142882,3112584,2613789,2642269],[8]*4),
        ('cashflow',[2325584,-5084123,5516541],[9]*3)
    ]:
        for field,val,page in zip(FIELDS[k],values,pages,strict=True):
            examples.append(('000063','2023-03-31','2023-04-22','AN202304211585685731',k,field,page,1000,val))
    examples.extend([
        ('600018','2021-12-31','2022-01-14','AN202201131540182886','balance','TOTAL_ASSETS',1,100000000,1702.4),
        ('600018','2021-12-31','2022-03-30','AN202203291555799092','balance','TOTAL_ASSETS',10,1,170787478512.86)])
    rows=[]
    folder=DEST/'samples'
    folder.mkdir(parents=True,exist_ok=True)
    for code,period,release,a,k,field,page,unit,value in examples:
        url=f'https://pdf.dfcfw.com/pdf/H2_{a}_1.pdf'
        file=folder/(a+'.pdf')
        if not file.exists():
            r=requests.get(url,timeout=30)
            r.raise_for_status()
            assert r.content.startswith(b'%PDF')
            file.write_bytes(r.content)
        df=pd.read_parquet(DEST/(k+'_events.parquet'))
        item=df.loc[(df.code==code)&(df.REPORT_DATE==period)].iloc[0]
        rows.append(dict(code=code,period=period,release_date=release,field=field,page=page,
            unit_yuan=unit,value=value,vendor_yuan=item[field],difference_yuan=item[field]-unit*value,
            source_date=item.NOTICE_DATE,full_release=item.ACTUAL_PUBLISH_DATE,update=item.UPDATE_DATE,
            pdf_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),url=url))
    result=pd.DataFrame(rows)
    result.to_csv(REPORT/'filing_samples.csv',index=False)
    print(result[['code','period','field','difference_yuan']])
if __name__=='__main__':collect()
