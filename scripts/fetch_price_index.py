# -*- coding: utf-8 -*-
"""
拉取沪深300「量价 + 指数」基础数据到 ./data

运行环境: conda activate minimind
依赖: akshare, baostock, pandas, pyarrow

用法:
    python scripts/fetch_price_index.py                    # 全流程
    python scripts/fetch_price_index.py --stage meta       # 只拉交易日历 + 成分股
    python scripts/fetch_price_index.py --stage index      # 只拉沪深300指数
    python scripts/fetch_price_index.py --stage daily      # 只拉个股日线(已存在的跳过)
    python scripts/fetch_price_index.py --stage merge      # 只把单股文件合并成面板
    python scripts/fetch_price_index.py --limit 5          # 只处理前5只(试跑)
    python scripts/fetch_price_index.py --force            # 已存在的单股文件也重拉

输出:
    data/meta/trade_calendar.csv       交易日历
    data/meta/csi300_cons.csv          当前300只成分: code/name/exchange/add_date/weight
    data/meta/daily_fetch_report.csv   每只股票的拉取与校验结果
    data/index/000300_daily.csv        沪深300指数日线
    data/daily/stocks/{code}.csv       单股日线(不复权 + 后复权因子 + ST/停牌标记)
    data/daily/daily_panel.parquet     全部个股合并面板

字段单位:
    volume 股; amount 元; outstanding_share 流通股本(股); turnover 换手率(小数)
    is_st 0/1; tradestatus 1=正常交易 0=停牌
    open/high/low/close 不复权; 后复权价 = 不复权价 × hfq_factor

数据源分工:
    akshare(新浪)  日线行情、指数、交易日历、成分股名单与权重、纳入日期
    baostock       每日 ST 标记与停牌标记; 补新浪缺失的纳入日期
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
META = DATA / "meta"
INDEX = DATA / "index"
STOCKS = DATA / "daily" / "stocks"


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


def sina_symbol(code):
    if code.startswith("6"):
        return "sh" + code
    if code.startswith(("0", "3")):
        return "sz" + code
    return "bj" + code


def bs_symbol(code):
    return sina_symbol(code)[:2] + "." + code


def norm_date(s):
    return pd.to_datetime(s).dt.strftime("%Y-%m-%d")


# --------------------------------------------------------------------------
# baostock 会话(需要全局 login; 查询失败时重新登录再试)
# --------------------------------------------------------------------------
class BaostockSession:
    def __init__(self):
        import baostock as bs

        self.bs = bs
        self.ok = False

    def login(self):
        lg = self.bs.login()
        self.ok = lg.error_code == "0"
        if not self.ok:
            raise RuntimeError(f"baostock login failed: {lg.error_msg}")

    def logout(self):
        if self.ok:
            self.bs.logout()
            self.ok = False

    def _query(self, run):
        last = None
        for attempt in range(3):
            if not self.ok:
                self.login()
            rs = run()
            if rs.error_code == "0":
                rows = []
                while rs.error_code == "0" and rs.next():
                    rows.append(rs.get_row_data())
                return pd.DataFrame(rows, columns=rs.fields)
            last = f"{rs.error_code}: {rs.error_msg}"
            self.ok = False
            time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"baostock query failed: {last}")

    def kline(self, code, start, end):
        """不复权日线, 只取 close/isST/tradestatus(字段越少越快)。"""
        df = self._query(
            lambda: self.bs.query_history_k_data_plus(
                bs_symbol(code), "date,close,isST,tradestatus", start, end, frequency="d", adjustflag="3"
            )
        )
        if df.empty:
            return df
        df["date"] = norm_date(df["date"])
        for c in ["close", "isST", "tradestatus"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        return df.rename(columns={"close": "close_bs", "isST": "is_st"})

    def hs300_members(self, date):
        """某日的沪深300成分, 返回 (6位代码集合, updateDate)。"""
        df = self._query(lambda: self.bs.query_hs300_stocks(date))
        if df.empty:
            return set(), None
        return set(df["code"].str[-6:]), df["updateDate"].iloc[0]


# --------------------------------------------------------------------------
# meta: 交易日历 + 成分股
# --------------------------------------------------------------------------
def fetch_calendar(start, end):
    import akshare as ak

    cal = retry(lambda: ak.tool_trade_date_hist_sina())
    cal["trade_date"] = norm_date(cal["trade_date"])
    cal = (
        cal[(cal["trade_date"] >= start) & (cal["trade_date"] <= end)]
        .drop_duplicates()
        .sort_values("trade_date")
        .reset_index(drop=True)
    )
    cal.to_csv(META / "trade_calendar.csv", index=False)
    log(f"交易日历 {len(cal)} 个交易日, {cal['trade_date'].iloc[0]} ~ {cal['trade_date'].iloc[-1]}")
    return cal


def resolve_add_dates(codes, sina):
    """确定每只当前成分股的纳入日期。

    1. 新浪 index_stock_cons 的「纳入日期」为主(实测覆盖 290/300, 且与已知调仓日吻合)。
    2. 新浪缺失的: 用 baostock 历史成分二分定位「连续在榜起点」的月末 M,
       再用同一次调仓中其他股票的新浪纳入日期补齐。
       注意 baostock 的历史成分在个别调仓期滞后(如 2021-12-31、2022-12-31 缺新纳入的股票),
       所以当 M 所在窗口没有同日股票时, 回看上一期是否滞后。
    """
    known = dict(zip(sina["code"], sina["add_date_sina"]))
    out = {c: (known[c], "sina") for c in codes if c in known}
    missing = [c for c in codes if c not in known]
    if not missing:
        return pd.DataFrame([(c, d, s) for c, (d, s) in out.items()], columns=["code", "add_date", "add_source"])

    today = pd.Timestamp.today().strftime("%Y-%m-%d")
    pts = list(pd.date_range("2006-01-01", pd.Timestamp.today(), freq="ME").strftime("%Y-%m-%d"))
    if pts[-1] < today:
        pts.append(today)

    session = BaostockSession()
    session.login()
    cache = {}

    def members(d):
        if d not in cache:
            cache[d] = session.hs300_members(d)
        return cache[d][0]

    try:
        for c in missing:
            if c not in members(pts[-1]):
                out[c] = (None, "baostock最新一期无此股")
                continue
            lo, hi = 0, len(pts) - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if c in members(pts[mid]):
                    hi = mid
                else:
                    lo = mid + 1
            m = pts[lo]
            if lo == 0:
                base = sina[sina["add_date_sina"] <= pts[0]]["add_date_sina"]
                out[c] = (base.mode().iloc[0], "baostock最早一期(2006-01)即在榜, 按指数发布日")
                continue
            p = pts[lo - 1]
            peers = sina[(sina["add_date_sina"] > p) & (sina["add_date_sina"] <= m)]["add_date_sina"]
            if len(peers):
                out[c] = (peers.mode().iloc[0], "baostock调仓月+新浪同日")
                continue
            if lo >= 2:
                pp = pts[lo - 2]
                earlier = sina[(sina["add_date_sina"] > pp) & (sina["add_date_sina"] <= p)]
                stale = [x for x in earlier["code"] if x not in members(p)]
                if stale and c not in members(pp):
                    out[c] = (earlier["add_date_sina"].mode().iloc[0], "baostock该期滞后+新浪同日")
                    continue
            out[c] = (m, "baostock调仓月(仅到月)")
    finally:
        session.logout()

    log(f"纳入日期: 新浪 {len(codes) - len(missing)} 只, baostock 补 {len(missing)} 只, 共查询 {len(cache)} 期")
    return pd.DataFrame([(c, d, s) for c, (d, s) in out.items()], columns=["code", "add_date", "add_source"])


def fetch_cons():
    import akshare as ak

    cs = retry(lambda: ak.index_stock_cons_csindex(symbol="000300"))
    wt = retry(lambda: ak.index_stock_cons_weight_csindex(symbol="000300"))
    cons = cs[["成分券代码", "成分券名称", "交易所", "日期"]].rename(
        columns={"成分券代码": "code", "成分券名称": "name", "交易所": "exchange", "日期": "cons_date"}
    )
    w = wt[["成分券代码", "权重", "日期"]].rename(
        columns={"成分券代码": "code", "权重": "weight", "日期": "weight_date"}
    )
    cons = cons.merge(w, on="code", how="left")
    cons["code"] = cons["code"].astype(str).str.zfill(6)

    sina = retry(lambda: ak.index_stock_cons(symbol="000300"))[["品种代码", "纳入日期"]]
    sina = sina.drop_duplicates(subset=["品种代码"]).rename(
        columns={"品种代码": "code", "纳入日期": "add_date_sina"}
    )
    sina["code"] = sina["code"].astype(str).str.zfill(6)

    add = resolve_add_dates(cons["code"].tolist(), sina)
    cons = cons.merge(add, on="code", how="left")
    cons = cons.sort_values("code").reset_index(drop=True)
    cons.to_csv(META / "csi300_cons.csv", index=False)

    log(f"成分股 {len(cons)} 只 (名单日期 {cons['cons_date'].iloc[0]}), "
        f"纳入日期缺失 {cons['add_date'].isna().sum()} 只")
    log("纳入日期来源: " + ", ".join(f"{k}={v}" for k, v in cons["add_source"].value_counts().items()))
    if cons["weight"].isna().any():
        log(f"权重文件日期 {cons['weight_date'].dropna().iloc[0]}, 晚于该日调入的 {int(cons['weight'].isna().sum())} 只无权重")
    return cons


# --------------------------------------------------------------------------
# index: 沪深300指数
# --------------------------------------------------------------------------
def fetch_index(start, end):
    import akshare as ak

    idx = retry(lambda: ak.stock_zh_index_daily(symbol="sh000300"))
    idx["date"] = norm_date(idx["date"])
    idx = idx[(idx["date"] >= start) & (idx["date"] <= end)].sort_values("date").reset_index(drop=True)
    idx.to_csv(INDEX / "000300_daily.csv", index=False)
    log(f"沪深300指数 {len(idx)} 行, {idx['date'].iloc[0]} ~ {idx['date'].iloc[-1]}")

    # 与 baostock 指数收盘价交叉核对
    try:
        session = BaostockSession()
        session.login()
        try:
            b = session._query(
                lambda: session.bs.query_history_k_data_plus(
                    "sh.000300", "date,close", start, end, frequency="d", adjustflag="3"
                )
            )
        finally:
            session.logout()
        b["date"] = norm_date(b["date"])
        b["close"] = pd.to_numeric(b["close"], errors="coerce")
        m = idx[["date", "close"]].merge(b, on="date", suffixes=("_sina", "_bs"))
        d = (m["close_sina"] - m["close_bs"]).abs()
        log(f"指数收盘价核对(新浪 vs baostock): {len(m)} 个共同交易日, 最大差 {d.max():.4f}, "
            f"差>0.01 的天数 {(d > 0.01).sum()}")
    except Exception as e:
        log(f"指数交叉核对失败(不影响结果): {type(e).__name__}: {e}")
    return idx


# --------------------------------------------------------------------------
# daily: 个股日线
# --------------------------------------------------------------------------
def fetch_one(code, start, end, session):
    import akshare as ak

    s8, e8 = start.replace("-", ""), end.replace("-", "")
    sym = sina_symbol(code)
    raw = retry(lambda: ak.stock_zh_a_daily(symbol=sym, start_date=s8, end_date=e8, adjust=""))
    fac = retry(lambda: ak.stock_zh_a_daily(symbol=sym, adjust="hfq-factor"))
    raw["date"] = norm_date(raw["date"])
    fac["date"] = norm_date(fac["date"])
    fac["hfq_factor"] = pd.to_numeric(fac["hfq_factor"], errors="coerce")
    fac = fac.dropna(subset=["hfq_factor"]).drop_duplicates(subset=["date"]).sort_values("date")
    if fac.empty:
        panel = raw.copy()
        panel["hfq_factor"] = pd.NA
    else:
        # 新浪的复权因子只在除权日变化(16位精度), 向后填充到每个交易日。
        # 不用 akshare 的 adjust='hfq': 它的后复权价四舍五入到分, 低价股的日收益率会有最高约0.5%的舍入噪声。
        panel = raw.copy()
        panel["_d"] = pd.to_datetime(panel["date"])
        fac["_d"] = pd.to_datetime(fac["date"])
        panel = pd.merge_asof(
            panel.sort_values("_d"), fac[["_d", "hfq_factor"]], on="_d", direction="backward"
        ).drop(columns=["_d"])

    stats = {"code": code}
    b = session.kline(code, start, end)
    if not b.empty:
        panel = panel.merge(b, on="date", how="outer")
        both = panel.dropna(subset=["close", "close_bs"])
        diff = (both["close"] - both["close_bs"]).abs()
        stats["close_diff_max"] = round(float(diff.max()), 4) if len(diff) else None
        stats["close_mismatch_n"] = int((diff > 0.01).sum())
        panel = panel.drop(columns=["close_bs"])
    else:
        stats["close_diff_max"] = None
        stats["close_mismatch_n"] = None

    panel.insert(1, "code", code)
    panel = panel.sort_values("date").reset_index(drop=True)
    return panel, stats


def file_stats(code):
    p = STOCKS / f"{code}.csv"
    if not p.exists():
        return {"code": code, "status": "missing"}
    df = pd.read_csv(p, dtype={"code": str})
    return {
        "code": code,
        "status": "ok",
        "rows": len(df),
        "first_date": df["date"].iloc[0],
        "last_date": df["date"].iloc[-1],
        "n_suspended": int((df["tradestatus"] == 0).sum()),
        "n_st": int((df["is_st"] == 1).sum()),
        "n_no_price": int(df["close"].isna().sum()),
    }


def last_date_of(path):
    """单股文件(按日期升序)的最后日期; 文件缺失、为空或损坏时返回 None。"""
    try:
        df = pd.read_csv(path, usecols=["date"])
        return df["date"].iloc[-1] if len(df) else None
    except Exception:
        return None


def latest_trading_day(end):
    cal_file = META / "trade_calendar.csv"
    if not cal_file.exists():
        fetch_calendar("1990-01-01", end)
    cal = pd.read_csv(cal_file)
    cal = cal[cal["trade_date"] <= end]
    if not len(cal):
        raise RuntimeError(f"交易日历 {cal_file} 中没有 {end} 之前的交易日, 请先跑 --stage meta")
    return cal["trade_date"].max()


def fetch_daily(codes, start, end, force=False, sleep=0.1):
    latest = latest_trading_day(end)
    log(f"最新交易日 {latest}; 单股文件已到该日的跳过, 其余重拉")
    session = BaostockSession()
    session.login()
    inline = {}
    failed = []
    skipped = 0
    t0 = time.time()
    try:
        for i, code in enumerate(codes, 1):
            p = STOCKS / f"{code}.csv"
            last = None if force else last_date_of(p)
            if last is not None and last >= latest:
                skipped += 1
                continue
            try:
                panel, st = fetch_one(code, start, end, session)
                if panel.empty:
                    failed.append((code, "empty"))
                    log(f"[{i}/{len(codes)}] {code} 无数据")
                    continue
                panel.to_csv(p, index=False)
                inline[code] = st
                if i % 10 == 0 or i == len(codes):
                    log(f"[{i}/{len(codes)}] {code} {len(panel)} 行 {panel['date'].iloc[0]}~{panel['date'].iloc[-1]} "
                        f"已用 {time.time() - t0:.0f}s")
            except Exception as e:
                failed.append((code, f"{type(e).__name__}: {e}"))
                log(f"[{i}/{len(codes)}] {code} 失败: {type(e).__name__}: {str(e)[:120]}")
            time.sleep(sleep)
    finally:
        session.logout()

    # 汇总报告: 本次拉取的用实测值; 跳过的用文件统计, 收盘价核对沿用上次报告里的值
    rep_file = META / "daily_fetch_report.csv"
    old = pd.read_csv(rep_file, dtype={"code": str}) if rep_file.exists() else None
    if old is not None:
        old = old.set_index("code")
    rep = []
    for code in codes:
        st = file_stats(code)
        if code in inline:
            st.update(inline[code])
        elif old is not None and code in old.index:
            for c in ("close_diff_max", "close_mismatch_n"):
                if c in old.columns:
                    st[c] = old.at[code, c]
        rep.append(st)
    rep = pd.DataFrame(rep)
    rep.to_csv(rep_file, index=False)

    ok = rep[rep["status"] == "ok"]
    log(f"个股日线: {len(ok)}/{len(codes)} 只成功, {len(failed)} 只失败, {skipped} 只已是最新跳过")
    if failed:
        log("失败清单: " + ", ".join(f"{c}({r})" for c, r in failed[:20]))
    if len(ok):
        log(f"日期范围 {ok['first_date'].min()} ~ {ok['last_date'].max()}, 总行数 {int(ok['rows'].sum())}")
        if "close_mismatch_n" in rep and rep["close_mismatch_n"].notna().any():
            log(f"收盘价核对(新浪 vs baostock): 本次核对 {int(rep['close_mismatch_n'].notna().sum())} 只, "
                f"有不一致日的股票 {int((rep['close_mismatch_n'] > 0).sum())} 只, "
                f"最大差 {rep['close_diff_max'].max()}")
    return failed


# --------------------------------------------------------------------------
# merge: 合并成面板
# --------------------------------------------------------------------------
def merge_panel(codes):
    frames, missing = [], []
    for code in codes:
        p = STOCKS / f"{code}.csv"
        if not p.exists():
            missing.append(code)
            continue
        frames.append(pd.read_csv(p, dtype={"code": str}))
    if not frames:
        log("没有可合并的单股文件")
        return None
    panel = pd.concat(frames, ignore_index=True)
    panel["code"] = panel["code"].astype(str).str.zfill(6)
    panel = panel.sort_values(["code", "date"]).reset_index(drop=True)
    for c in ["is_st", "tradestatus"]:
        panel[c] = panel[c].astype("Int8")
    out = DATA / "daily" / "daily_panel.parquet"
    panel.to_parquet(out, index=False)
    log(f"面板 {len(panel)} 行 x {panel.shape[1]} 列, {panel['code'].nunique()} 只股票 -> {out}")
    log(f"日期 {panel['date'].min()} ~ {panel['date'].max()}, "
        f"停牌日 {int((panel['tradestatus'] == 0).sum())}, ST日 {int((panel['is_st'] == 1).sum())}, "
        f"缺价格行 {int(panel['close'].isna().sum())}")
    if missing:
        log(f"缺少单股文件的代码: {', '.join(missing[:20])}")
    extra = sorted(set(p.stem for p in STOCKS.glob("*.csv")) - set(codes))
    if extra:
        log(f"目录里有不在当前成分股名单中的文件(未合并): {', '.join(extra[:20])}")
    return panel


def main():
    ap = argparse.ArgumentParser(description="拉取沪深300量价+指数基础数据")
    ap.add_argument("--stage", default="all", choices=["all", "meta", "index", "daily", "merge"])
    ap.add_argument("--start", default="20200101", help="起始日期 YYYYMMDD (默认20200101, 样本起点前留一年预热期)")
    ap.add_argument("--end", default=pd.Timestamp.today().strftime("%Y%m%d"), help="结束日期 YYYYMMDD (默认今天)")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 只股票(试跑)")
    ap.add_argument("--force", action="store_true", help="已存在的单股文件也重拉")
    ap.add_argument("--sleep", type=float, default=0.1, help="每次请求后的等待秒数")
    args = ap.parse_args()

    start = pd.to_datetime(args.start).strftime("%Y-%m-%d")
    end = pd.to_datetime(args.end).strftime("%Y-%m-%d")
    for d in (META, INDEX, STOCKS):
        d.mkdir(parents=True, exist_ok=True)

    cons_file = META / "csi300_cons.csv"
    if args.stage in ("all", "meta"):
        fetch_calendar(start, end)
        fetch_cons()
    if args.stage in ("all", "index"):
        fetch_index(start, end)

    codes = None
    if args.stage in ("all", "daily", "merge"):
        if not cons_file.exists():
            log(f"缺少 {cons_file}, 请先跑 --stage meta")
            sys.exit(1)
        codes = pd.read_csv(cons_file, dtype={"code": str})["code"].tolist()
        if args.limit:
            codes = codes[: args.limit]

    failed = []
    if args.stage in ("all", "daily"):
        failed = fetch_daily(codes, start, end, force=args.force, sleep=args.sleep)
    if args.stage in ("all", "merge"):
        merge_panel(codes)

    if failed:
        sys.exit(2)


if __name__ == "__main__":
    main()
