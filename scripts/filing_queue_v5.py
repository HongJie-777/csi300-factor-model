"""Inventory pending source verification for V4 latest-period and annual views separately."""
import numpy as np
import pandas as pd
from scripts.audit_filings_v5 import OUT, ROOT, BASE, PATTERNS, CROSS, LEGACY, csv, check
from train.raw_v4 import RawPanel


def main():
    panel = RawPanel()
    sample = pd.read_parquet(ROOT/'audit.parquet')
    results = []
    names = pd.read_csv(BASE/'data/meta/csi300_cons.csv',dtype={'code':str}).set_index('code').name
    for table in PATTERNS:
        src = pd.read_parquet(BASE/'data/raw_v4'/(table+'_events.parquet'))
        active = panel._read(table+'_id')
        annual = panel._read(table+'_annual_id')
        def count(ids):
            return np.bincount(ids[panel.tradable],minlength=len(src)+1)[1:]
        src['主表股日'] = count(active)
        src['独立年报股日'] = count(annual)
        src = src.loc[(src.主表股日+src.独立年报股日)>0].copy()
        src['原值非空项'] = src[list(panel.columns[table])].notna().sum(axis=1)
        src['旧版非空项'] = src[list(LEGACY[table])].notna().sum(axis=1)
        s = sample[sample.table.eq(table)].copy()
        s['hit'] = s.status.eq(CROSS)
        verified = s.groupby('event_id').agg(已对照项=('field','size'),命中更正或重述项=('hit','sum'),
                                          旧版已对照项=('v3_member','sum'))
        for key in verified:
            src[key] = src.id.map(verified[key]).fillna(0).astype(int)
        check((src.已对照项<=src.原值非空项).all(),table)
        src['未对照非空项'] = src.原值非空项 - src.已对照项
        src['旧版未对照项'] = src.旧版非空项 - src.旧版已对照项
        src['报表'] = table
        src['公司'] = src.code.map(names)
        results.append(src[['code','公司','ORG_TYPE','REPORT_DATE','REPORT_TYPE','报表','id','known_actual',
                            'UPDATE_DATE','主表股日','独立年报股日','原值非空项','已对照项','未对照非空项',
                            '命中更正或重述项','旧版非空项','旧版已对照项','旧版未对照项']])
    frame = pd.concat(results, ignore_index=True).sort_values(['code','REPORT_DATE','报表'])
    rows = []
    for name,scope in [('主表',frame.主表股日>0), ('仅独立年报新增',frame.主表股日==0)]:
        g=frame[scope]
        rows.append(dict(范围=name,公司报告期=len(g[['code','REPORT_DATE']].drop_duplicates()),
                         已抽查报告期=len(g[g.已对照项>0][['code','REPORT_DATE']].drop_duplicates()),
                         报表行=len(g),非空项=g.原值非空项.sum(),已对照项=g.已对照项.sum(),
                         未对照非空项=g.未对照非空项.sum(),旧版非空项=g.旧版非空项.sum(),
                         旧版未对照项=g.旧版未对照项.sum()))
    csv('全池核查范围',pd.DataFrame(rows))
    print(pd.DataFrame(rows).to_string(index=False))
    csv('全池待核清单',frame)


if __name__ == '__main__':
    main()
