"""Inventory original Eastmoney columns across the local CSI300 files. No model changes."""
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

BASE=Path(__file__).resolve().parents[1]
SRC=BASE/'data'/'fin'
OUT=BASE/'output'/'financial_fields'
SHEETS={'balance':'资产负债表','profit':'利润表','cashflow':'现金流量表'}
META=set('code SECUCODE SECURITY_CODE SECURITY_NAME_ABBR ORG_CODE ORG_TYPE REPORT_DATE REPORT_TYPE REPORT_DATE_NAME SECURITY_TYPE_CODE NOTICE_DATE UPDATE_DATE CURRENCY OPINION_TYPE OSOPINION_TYPE OSOOPINION_TYPE LISTING_STATE'.split())
TYPES=['通用','银行','证券','保险']

def inventory(sheet):
    pieces=[]
    schema={}
    for f in sorted((SRC/sheet).glob('*.parquet')):
        df=pq.read_table(f,use_threads=False).to_pandas()
        assert df.code.eq(f.stem).all() and df.ORG_TYPE.isin(TYPES).all()
        for org in df.ORG_TYPE.unique():
            schema.setdefault(org,set()).update(df.columns)
        pieces.append(df)
    assert len(pieces)==300
    src=pd.concat(pieces,ignore_index=True)
    assert not src.duplicated(['code','REPORT_DATE']).any()
    valid=src.notna()
    numeric_fields=[k for k in src if k not in META and not k.endswith('_YOY')]
    for k in numeric_fields:
        assert pd.to_numeric(src[k],errors='coerce').notna().equals(valid[k]),k
    tags=['元数据' if k in META else '供应商同比' if k.endswith('_YOY') else '非同比数值列' for k in src]
    meta=pd.DataFrame({'报表':SHEETS[sheet],'来源目录':sheet,'字段':src.columns,'字段类别':tags},index=src.columns)
    meta['非空报告数']=valid.sum()
    meta['有值公司数']=valid.groupby(src.code).any().sum()
    meta['报告期2019至2025非空数']=valid.loc[src.REPORT_DATE<'2026-01-01'].sum()
    meta['非零报告数']=pd.Series({k:int(src[k].dropna().ne(0).sum()) for k in numeric_fields},dtype='Int64')
    meta['宁德时代2024年报原值']=src.loc[src.code.eq('300750')&src.REPORT_DATE.eq('2024-12-31')].iloc[0]
    summary=[]
    for org in ['全部']+TYPES:
        s=src if org=='全部' else src[src.ORG_TYPE==org]
        cols=src.columns if org=='全部' else [c for c in src if c in schema[org]]
        obs=valid.loc[s.index,cols]
        present=obs.any()
        fields=[c for c in cols if c in numeric_fields]
        if org!='全部':
            meta[org+'模板有此列']=meta.index.isin(cols)
            meta[org+'有值公司数']=obs.groupby(s.code).any().sum().astype('Int64')
            meta[org+'报告非空率(%)']=(100*obs.mean()).round(2)
        summary.append(dict(报表=SHEETS[sheet],模板=org,公司数=s.code.nunique(),报告数=len(s),原始列数=len(cols),
            元数据列=len(set(cols)&META),同比列=sum(c.endswith('_YOY') for c in cols),
            非同比数值列=len(fields),有值非同比数值列=int(present[fields].sum()),
            有非零数值列=int(meta.loc[fields,'非零报告数'].gt(0).sum()) if org=='全部' else int(s[fields].fillna(0).ne(0).any().sum())))
    return meta.reset_index(drop=True),pd.DataFrame(summary)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    catalog=[]; counts=[]
    for sheet in SHEETS:
        df,stats=inventory(sheet)
        catalog.append(df)
        counts.append(stats)
    df=pd.concat(catalog,ignore_index=True)
    counts=pd.concat(counts,ignore_index=True)
    path=Path(__file__).with_name('financial_labels.csv')
    if path.exists():
        labels=pd.read_csv(path)
        assert not labels.duplicated(['来源目录','字段']).any()
        assert labels.merge(df,on=['来源目录','字段']).shape[0]==len(labels)
        df=df.merge(labels,how='left',on=['来源目录','字段'],validate='1:1')
        df=df[['报表','字段','中文参考名','科目分组']+[c for c in df if c not in ['报表','字段','中文参考名','科目分组']]]
    active=df[(df.字段类别=='非同比数值列')&(df.非空报告数>0)].copy()
    for name,tab in [('全部字段',df),('分表统计',counts),('有值非同比字段',active)]:
        tab.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
    print(counts.to_string(index=False))
    for key,g in active.groupby('来源目录'):
        print(key,len(g),' '.join(g.loc[g.中文参考名.isna(),'字段'] if '中文参考名' in g else g.字段))
if __name__=='__main__':main()
