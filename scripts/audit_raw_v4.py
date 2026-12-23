"""Generate the V4 field dictionary, coverage by disclosure date and data checks."""
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

from scripts.raw_panel_v4 import BASE, SHEETS, ROOT, CUTOFF, check, save_csv, save_json
from scripts.statement_labels_v4 import SOURCES, describe, crosswalk
from train.raw_v4 import RawPanel


def count_by_event(ptr, where, n):
    return np.bincount(ptr[where], minlength=n+1)[1:]


def date_string(d):
    return pd.Timestamp(d).strftime('%Y-%m-%d') if pd.notna(d) else ''


def stats(panel, key, names, labels):
    f = pd.read_parquet(ROOT / (key + '_events.parquet'))
    fields = list(panel.columns[key])
    schema = np.load(ROOT / (key + '_schema.npy'))
    ptr = np.load(ROOT / (key + '_id.npy'))
    tr = panel.tradable
    dates = panel.dates
    in_sample = dates <= np.datetime64(CUTOFF)
    train = tr & in_sample[:, None]
    weight = count_by_event(ptr, train, len(f))
    used = weight > 0
    is_known = f.known_actual.le(CUTOFF)
    val = f[fields].to_numpy(dtype=float)
    present = ~np.isnan(val)
    nz = present & (val != 0)
    def counts(w):
        return np.sum(w[:, None] * present, axis=0)
    days = counts(weight)
    nonzero = (nz * weight[:, None]).sum(0)
    selected = counts(count_by_event(ptr, in_sample[:, None] & panel.listed, len(f)))
    firms = f.loc[used, fields].notna().groupby(f.code[used]).any().sum()
    years = {}
    for y in range(2021, 2026):
        years[y] = counts(count_by_event(ptr, train & (dates.astype('datetime64[Y]') ==
                            np.datetime64(str(y)))[:, None], len(f)))
    org_codes = f.drop_duplicates('code').set_index('code').loc[list(panel.codes), 'ORG_TYPE'].to_numpy()
    template = {}
    for org in SOURCES:
        region = org_codes == org
        q = train & region[None, :]
        wt = count_by_event(ptr, q, len(f))
        template[org] = (schema[region].sum(0), counts(wt), int(q.sum()))
    first = np.full(len(f)+1, len(dates), dtype=int)
    r, c = np.where(train)
    np.minimum.at(first, ptr[r, c], r)
    annual = np.load(ROOT / (key + '_annual_id.npy'))
    ay = counts(count_by_event(annual, train, len(f)))
    active = f[f.known_actual.between(str(dates[0]), CUTOFF)]
    earlier = active[active.duplicated(['code','known_actual'], keep='last')]
    later = active[active.duplicated(['code','known_actual'], keep='first')]
    check(earlier.REPORT_TYPE.eq('年报').all() and later.REPORT_TYPE.eq('一季报').all() and
          np.array_equal(earlier.code, later.code) and
          np.array_equal(earlier.known_actual, later.known_actual), 'Review simultaneous releases')
    gap = earlier[fields].notna().to_numpy() & later[fields].isna().to_numpy()
    cols = []
    for i, k in enumerate(fields):
        label, group = labels.get((key, k), ('', ''))
        desc = describe(names, key, k, label, group)
        active = present[:, i]
        z = int(active.sum())
        actual = int((active & is_known).sum())
        first_day = first[1:][active].min(initial=len(dates))
        reason = ('源文件全空' if not z else '截至样本末无匹配披露' if not actual else
                  '未进入样本内日面板' if not selected[i] else '仅停牌日可见' if not days[i] else
                  '样本内仅零' if not nonzero[i] else '样本内有非零')
        row = dict(表=SHEETS[key], 目录=key, 列号=i, 字段=k, **desc, 判定=reason,
                   原文件有列公司数=int(schema[:, i].sum()), 原文件有值报告数=z,
                   截至2025可见非空报告数含预热=actual, 样本内上市股日数=int(selected[i]),
                   样本内有值可交易股日=int(days[i]), 样本内非零可交易股日=int(nonzero[i]),
                   样本内有值公司数=int(firms[k]), 样本内可交易覆盖率=round(days[i]/train.sum(), 7),
                   样本内首个可交易日=date_string(dates[first_day]) if first_day < len(dates) else '',
                   样本内首次匹配披露含预热=date_string(f.loc[active & is_known, 'known_actual'].min()),
                   样本内有值独立报告数=int((active & used).sum()),
                   同日年报有而一季报缺的次数=int(gap[:, i].sum()),
                   独立年报视图样本内有值股日=int(ay[i]),
                   **{str(y)+'有值可交易股日': int(v[i]) for y,v in years.items()})
        for org, (files, obs, denom) in template.items():
            row[org+'原文件有列公司数'] = int(files[i])
            row[org+'样本内可交易覆盖率'] = round(obs[i] / denom, 7)
        cols.append(row)
    active = f.known_actual.between(str(dates[0]), CUTOFF)
    coincident = f[active].duplicated(['code', 'known_actual'], keep='last')
    save_csv(key + '_同日披露较早报告期', f[active].loc[coincident, [
        'code', 'REPORT_DATE', 'known_actual', 'REPORT_TYPE', 'id', 'days_selected']])
    # For this panel the three ledgers have the same sequence of selected issuer-period pairs.
    comparable = f.loc[used, ['code', 'REPORT_DATE']+fields].set_index(['code', 'REPORT_DATE'])
    comparable.columns = [key+'.'+k for k in fields]
    last_update = np.r_[np.datetime64('NaT','D'), f.UPDATE_DATE.to_numpy('datetime64[D]')][ptr]
    updated_after_day = (last_update > dates[:, None]) & train
    summary = dict(表=SHEETS[key], 归档列=len(fields), 原文件有值列=int(present.any(0).sum()),
                   截止日含预热有值列=int(present[is_known].any(0).sum()),
                   样本内有值列=int((days > 0).sum()), 样本内非零列=int((nonzero > 0).sum()),
                   样本内可交易股日=int(train.sum()), 样本内有报告股日=int(weight.sum()),
                   样本内独立入选报告=int(used.sum()), 样本内同日被覆盖年报=int(
                       (f[active].REPORT_TYPE.eq('年报') & coincident).sum()),
                   同日年报存在独有字段次数=int(gap.any(1).sum()),
                   同日年报独有字段个数=int(gap.any(0).sum()),
                   入选报告更新日较晚=int((f.updated_after_known & used).sum()),
                   最后更新在交易日之后的股日=int(updated_after_day.sum()),
                   样本内报告因实际公告推迟=int((used & (f.known_actual > f.NOTICE_DATE)).sum()))
    for cutoff in ['2022-09-30', '2023-09-30', CUTOFF]:
        eligible = count_by_event(ptr, tr & (dates <= np.datetime64(cutoff))[:, None], len(f)) > 0
        avail = present[eligible].any(axis=0)
        # Supply evidence of observability only. No value or coverage thresholds for inclusion.
        for i, row in enumerate(cols):
            row['截至'+cutoff+'有值'] = bool(avail[i])
    return pd.DataFrame(cols), summary, comparable


def compare_columns(allvalues, catalog):
    # Keep even exact matches separate. Identical labels need not denote identical concepts.
    columns = defaultdict(set)
    for r in catalog.itertuples():
        if r.样本内有值可交易股日:
            columns[('原键', r.字段)].add(r.标识)
            columns[('显示名', r.中文显示名)].add(r.标识)
    for k in allvalues:
        s = allvalues[k].dropna()
        if not s.empty and s.ne(0).any():
            columns[('相同非空数与首个值', (len(s), s.iloc[0]))].add(k)
    result = []
    for (kind, _), keys in columns.items():
        for a, b in combinations(sorted(keys), 2):
            x, y = allvalues[a], allvalues[b]
            both = x.notna() & y.notna()
            same = x.equals(y)
            if kind == '相同非空数与首个值':
                if not same:
                    continue
                kind_out = '数值和空值完全一致且有非零'
            else:
                kind_out = kind
            result.append(dict(类型=kind_out, 甲=a, 乙=b, 共同非空报告数=int(both.sum()),
                               共同非空数值不同数=int((both & x.ne(y)).sum()),
                               缺失不同报告数=int(x.isna().ne(y.isna()).sum()), 全部一致=same))
    save_csv('同名和重复检查', pd.DataFrame(result))


def main():
    panel = RawPanel(end=None)
    names = crosswalk()
    lab = pd.read_csv(BASE/'scripts/financial_labels.csv').fillna('')
    labels = {(r.来源目录, r.字段): (r.中文参考名, r.科目分组) for r in lab.itertuples()}
    tables, totals, frames = [], [], []
    for key in SHEETS:
        info, summary, values = stats(panel, key, names, labels)
        tables.append(info)
        totals.append(summary)
        frames.append(values)
    catalog = pd.concat(tables, ignore_index=True)
    check(catalog.标识.is_unique, 'Duplicate names')
    used = catalog[catalog.原文件有值报告数 > 0]
    for file, table in [('财务字段字典', catalog), ('有值科目', used),
                        ('需复核科目', used[(used.疑点 != '') | (used.匹配状态 != '模板有对应键')]),
                        ('样本内未见或全零', used[used.样本内非零可交易股日 == 0]),
                        ('分表核查', pd.DataFrame(totals))]:
        save_csv(file, table)
    for k in [s for s in catalog if s.startswith('截至') and s.endswith('有值')]:
        observed = catalog[catalog[k]]
        save_json(ROOT / ('observed_' + k[2:12] + '.json'),
                  {key: observed[observed.目录 == key].字段.tolist() for key in SHEETS})
    compare_columns(pd.concat(frames, axis=1), catalog)
    print(pd.DataFrame(totals).to_string(index=False))
    print(used.groupby(['匹配状态', '判定']).size())
    print(catalog[catalog.字段.isin(['MONETARYFUNDS','INVENTORY','ACCOUNTS_PAYABLE',
          'ACCOUNTS_RECE','FIXED_ASSET','TOTAL_ASSETS','NETCASH_OPERATE','NETPROFIT'])][
          ['标识','科目路径','样本内有值公司数','样本内可交易覆盖率','通用样本内可交易覆盖率','银行样本内可交易覆盖率']].to_string(index=False))


if __name__ == '__main__':
    main()
