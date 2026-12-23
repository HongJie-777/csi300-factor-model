# -*- coding: utf-8 -*-
"""
拉取沪深300成分股的财报数据到 ./data/fin

运行环境: conda activate minimind
依赖: akshare, pandas, pyarrow

用法:
    python scripts/fetch_financials.py                      # 全量
    python scripts/fetch_financials.py --limit 10           # 试跑前10只
    python scripts/fetch_financials.py --stage statements   # 只拉三大报表
    python scripts/fetch_financials.py --stage indicator    # 只拉新浪财务指标
    python scripts/fetch_financials.py --stage forecast     # 只拉业绩预告
    python scripts/fetch_financials.py --stage dividend     # 只拉分红送转
    python scripts/fetch_financials.py --force              # 单股文件也重拉(按报告期的表每次都重拉)

输出:
    data/fin/balance/{code}.parquet    东财单股资产负债表
    data/fin/profit/{code}.parquet     东财单股利润表
    data/fin/cashflow/{code}.parquet   东财单股现金流量表
    data/fin/indicator/{code}.parquet  新浪财务指标
    data/fin/forecast/{报告期}.csv      东财业绩预告(已过滤到成分股)
    data/fin/dividend/{报告期}.csv      东财分红送转(已过滤到成分股)
    data/fin/fetch_report_{阶段}.csv    各阶段的拉取与校验结果

说明:
    三大报表每个报告期一行(最新版本), 字段为东财的英文名, 不适用的为空。
    NOTICE_DATE 是首次公告日, 用它做时点对齐。
    UPDATE_DATE 是东财最近一次刷新该行的日期, 不能用来判断是否更正: 利润表和现金流量表
    每年都会被例行刷新(次年同期报告更新对比数), UPDATE_DATE 晚于 NOTICE_DATE 是常态。
    报告里的 nonroutine_update 统计的是 UPDATE_DATE 不落在该股任何公告日上的行, 这类多半是更正。
    利润表和现金流量表是年初至今累计数, 资产负债表是时点数。
    新浪财务指标没有公告日, 按报告期与三大报表的公告日对齐。
    报告期早于 --start 的行不落盘(默认 2019-01-01, 给同比和 TTM 留一年)。
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIN = DATA / "fin"
CONS_FILE = DATA / "meta" / "csi300_cons.csv"


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def retry(fn, tries=3, wait=2.0):
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # 网络抖动时重试
            last = e
            time.sleep(wait * (i + 1))
    raise last


def em_symbol(code):
    if code.startswith("6"):
        return "SH" + code
    if code.startswith(("0", "3")):
        return "SZ" + code
    return "BJ" + code


def norm_date(s):
    return pd.to_datetime(s, errors="coerce").dt.strftime("%Y-%m-%d")


def quarter_ends(start, today=None):
    today = pd.Timestamp.today() if today is None else pd.Timestamp(today)
    return [p.end_time.strftime("%Y%m%d") for p in pd.period_range(start, today, freq="Q") if p.end_time <= today]


def notice_deadline(rd):
    """定期报告的法定披露截止日: 一季报4/30, 中报8/31, 三季报10/31, 年报次年4/30。"""
    y, m = rd.year, rd.month
    if m == 3:
        return pd.Timestamp(year=y, month=4, day=30)
    if m == 6:
        return pd.Timestamp(year=y, month=8, day=31)
    if m == 9:
        return pd.Timestamp(year=y, month=10, day=31)
    if m == 12:
        return pd.Timestamp(year=y + 1, month=4, day=30)
    return pd.NaT


def statement_stats(df):
    rd = pd.to_datetime(df["REPORT_DATE"], errors="coerce")
    nd = pd.to_datetime(df["NOTICE_DATE"], errors="coerce")
    ud = pd.to_datetime(df["UPDATE_DATE"], errors="coerce")
    dl = rd.map(notice_deadline)
    # 例行刷新: UPDATE_DATE 正好是该股某个报告期的公告日(次年同期报告更新对比数时会发生)。
    # 不落在公告日集合里的刷新不是例行的, 多半是更正公告, 报告里单列出来。
    routine = df["NOTICE_DATE"].dropna().unique()
    return {
        "rows": len(df),
        "first_period": df["REPORT_DATE"].min(),
        "last_period": df["REPORT_DATE"].max(),
        "notice_missing": int(nd.isna().sum()),
        "notice_not_after_period": int((nd <= rd).sum()),
        "notice_after_deadline": int((nd > dl).sum()),
        "nonroutine_update": int((~df["UPDATE_DATE"].isin(routine)).sum()),
    }


def save_report(stage, rows):
    rep = pd.DataFrame(rows)
    p = FIN / f"fetch_report_{stage}.csv"
    rep.to_csv(p, index=False)
    log(f"报告 -> {p} ({len(rep)} 行)")
    return rep


# --------------------------------------------------------------------------
# 三大报表(东财, 单股)
# --------------------------------------------------------------------------
def fetch_statements(codes, start, force=False, sleep=0.1):
    import akshare as ak

    tables = {
        "balance": ("资产负债表", ak.stock_balance_sheet_by_report_em),
        "profit": ("利润表", ak.stock_profit_sheet_by_report_em),
        "cashflow": ("现金流量表", ak.stock_cash_flow_sheet_by_report_em),
    }
    for key in tables:
        (FIN / key).mkdir(parents=True, exist_ok=True)

    report, failed = [], []
    t0 = time.time()
    for i, code in enumerate(codes, 1):
        for key, (cn, fn) in tables.items():
            p = FIN / key / f"{code}.parquet"
            row = {"table": key, "code": code}
            if p.exists() and not force:
                df = pd.read_parquet(p)
                row["status"] = "ok"
            else:
                try:
                    df = retry(lambda: fn(symbol=em_symbol(code)))
                    df.columns = [str(c) for c in df.columns]
                    df = df.loc[:, ~df.columns.duplicated()]
                    for c in ["REPORT_DATE", "NOTICE_DATE", "UPDATE_DATE"]:
                        df[c] = norm_date(df[c])
                    df = df[df["REPORT_DATE"] >= start].sort_values("REPORT_DATE").reset_index(drop=True)
                    df.insert(0, "code", code)
                    if df.empty:
                        raise ValueError(f"{start} 之后没有报告期")
                    df.to_parquet(p, index=False)
                    row["status"] = "ok"
                except Exception as e:
                    failed.append((key, code, f"{type(e).__name__}: {e}"))
                    row["status"] = "failed"
                    log(f"[{i}/{len(codes)}] {code} {cn} 失败: {type(e).__name__}: {str(e)[:120]}")
                    continue
                time.sleep(sleep)
            row.update(statement_stats(df))
            report.append(row)
        if i % 10 == 0 or i == len(codes):
            log(f"[{i}/{len(codes)}] 三表已处理到 {code}, 已用 {time.time() - t0:.0f}s")
    save_report("statements", report)
    return failed


# --------------------------------------------------------------------------
# 财务指标(新浪, 单股)
# --------------------------------------------------------------------------
def fetch_indicator(codes, start, force=False, sleep=0.1):
    import akshare as ak

    out = FIN / "indicator"
    out.mkdir(parents=True, exist_ok=True)
    start_year = str(pd.Timestamp(start).year)
    report, failed = [], []
    t0 = time.time()
    for i, code in enumerate(codes, 1):
        p = out / f"{code}.parquet"
        row = {"table": "indicator", "code": code}
        if p.exists() and not force:
            df = pd.read_parquet(p)
            row["status"] = "ok"
        else:
            try:
                # 新浪对上市晚于 start_year 的股票会返回空表, 逐年往后试到有数据为止
                df = None
                for year in range(int(start_year), pd.Timestamp.today().year + 1):
                    d = retry(lambda: ak.stock_financial_analysis_indicator(symbol=code, start_year=str(year)))
                    if "日期" in getattr(d, "columns", []):
                        df = d
                        break
                if df is None:
                    raise ValueError("新浪财务指标返回空表")
                df.columns = [str(c) for c in df.columns]
                df["日期"] = norm_date(df["日期"])
                df = df[df["日期"] >= start].sort_values("日期").reset_index(drop=True)
                df.insert(0, "code", code)
                if df.empty:
                    raise ValueError(f"{start} 之后没有报告期")
                df.to_parquet(p, index=False)
                row["status"] = "ok"
            except Exception as e:
                failed.append(("indicator", code, f"{type(e).__name__}: {e}"))
                row["status"] = "failed"
                log(f"[{i}/{len(codes)}] {code} 财务指标 失败: {type(e).__name__}: {str(e)[:120]}")
                continue
            time.sleep(sleep)
        row.update(
            {
                "rows": len(df),
                "first_period": df["日期"].min(),
                "last_period": df["日期"].max(),
                "dup_period": int(df["日期"].duplicated().sum()),
            }
        )
        report.append(row)
        if i % 50 == 0 or i == len(codes):
            log(f"[{i}/{len(codes)}] 财务指标已处理到 {code}, 已用 {time.time() - t0:.0f}s")
    save_report("indicator", report)
    return failed


# --------------------------------------------------------------------------
# 业绩预告 / 分红送转(东财, 按报告期全市场, 过滤到成分股; 每次都重拉)
# --------------------------------------------------------------------------
def fetch_periodic(key, cn, fn, code_col, codes, start, sleep=0.1):
    out = FIN / key
    out.mkdir(parents=True, exist_ok=True)
    code_set = set(codes)
    report, failed = [], []
    for period in quarter_ends(start):
        row = {"table": key, "period": period}
        try:
            df = retry(lambda: fn(date=period))
            df[code_col] = df[code_col].astype(str).str.zfill(6)
            df = df[df[code_col].isin(code_set)].reset_index(drop=True)
            df.to_csv(out / f"{period}.csv", index=False)
            row["status"] = "ok"
            row["rows"] = len(df)
            row["stocks"] = df[code_col].nunique()
        except Exception as e:
            failed.append((key, period, f"{type(e).__name__}: {e}"))
            row["status"] = "failed"
            log(f"{cn} {period} 失败: {type(e).__name__}: {str(e)[:120]}")
        report.append(row)
        time.sleep(sleep)
    save_report(key, report)
    return failed


def main():
    ap = argparse.ArgumentParser(description="拉取沪深300成分股财报数据")
    ap.add_argument("--stage", default="all", choices=["all", "statements", "indicator", "forecast", "dividend"])
    ap.add_argument("--start", default="2019-01-01", help="只保留该日期之后的报告期 (默认 2019-01-01)")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 只股票(试跑)")
    ap.add_argument("--force", action="store_true", help="已存在的单股文件也重拉")
    ap.add_argument("--sleep", type=float, default=0.1, help="每次请求后的等待秒数")
    args = ap.parse_args()

    if not CONS_FILE.exists():
        log(f"缺少 {CONS_FILE}, 请先跑 scripts/fetch_price_index.py --stage meta")
        sys.exit(1)
    all_codes = pd.read_csv(CONS_FILE, dtype={"code": str})["code"].tolist()
    codes = all_codes[: args.limit] if args.limit else all_codes
    start = pd.Timestamp(args.start).strftime("%Y-%m-%d")
    FIN.mkdir(parents=True, exist_ok=True)
    log(f"股票数 {len(codes)}, 报告期起点 {start}")

    import akshare as ak

    failed = []
    if args.stage in ("all", "statements"):
        failed += fetch_statements(codes, start, force=args.force, sleep=args.sleep)
    if args.stage in ("all", "indicator"):
        failed += fetch_indicator(codes, start, force=args.force, sleep=args.sleep)
    if args.stage in ("all", "forecast"):
        failed += fetch_periodic("forecast", "业绩预告", ak.stock_yjyg_em, "股票代码", codes, start, sleep=args.sleep)
    if args.stage in ("all", "dividend"):
        failed += fetch_periodic("dividend", "分红送转", ak.stock_fhps_em, "代码", codes, start, sleep=args.sleep)

    if failed:
        log(f"{len(failed)} 项失败: " + "; ".join(f"{t}/{c}({e[:60]})" for t, c, e in failed[:10]))
        sys.exit(2)
    log("完成")


if __name__ == "__main__":
    main()
