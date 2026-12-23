"""Point-in-time base indicators. Raw inputs stay unchanged, including missing values."""
import numpy as np
import pandas as pd


def ratio(a, b):
    """Positive denominators only. Zero and negative numerators are meaningful."""
    out = np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan)
    return np.divide(a, b, out=out, where=np.isfinite(b) & (b > 0))


def market_features(close, turnover, amount):
    """Inputs are aligned DataFrames on the full exchange calendar, including warmup."""
    def mean(x, n):
        return x.rolling(n, min_periods=n).mean()

    ret = close / close.shift(1) - 1
    turn20 = mean(turnover, 20)
    corr = ret.rolling(20).corr(turnover)
    corr = corr.where((ret.rolling(20).std() > 0) & (turnover.rolling(20).std() > 0))
    return {
        **{f'REV_{n}': 1 - close / close.shift(n) for n in (1, 5, 20)},
        'MOM_120_20': close.shift(20) / close.shift(120) - 1,
        'TURN_20': turn20,
        'TURN_RATIO_5_20': mean(turnover, 5) / turn20.where(turn20 > 0) - 1,
        'TURN_RATIO_20_120': turn20 / mean(turnover, 120).where(lambda x: x > 0) - 1,
        'TURN_STD_20': turnover.rolling(20).std(),
        'VOLATILITY_20': ret.rolling(20).std(),
        'AMOUNT_20': mean(amount, 20),
        'ILLIQ_20': mean(ret.abs() / amount.where(amount > 0), 20),
        'CORR_RET_TURN_20': corr.clip(-1, 1),
    }


def event_features(calendar, dates, price, known):
    """Use the profit statement's first eligible trading session as day zero."""
    calendar = np.asarray(calendar, dtype='datetime64[D]')
    t = calendar.searchsorted(np.asarray(dates, dtype='datetime64[D]'))[:, None]
    start = calendar.searchsorted(known, side='right')
    ok = ~np.isnat(known) & (known >= calendar[0]) & (start <= t)
    stocks = np.arange(price.shape[1])

    def earlier(days):
        pos = start - days
        return np.where(ok & (pos >= 0), price[np.maximum(pos, 0), stocks], np.nan)

    before = earlier(1)
    return {
        'REPORT_AGE': np.where(ok, t - start, np.nan),
        'RETURN_SINCE_REPORT': ratio(price[t, stocks], before) - 1,
        'RETURN_BEFORE_REPORT': ratio(before, earlier(21)) - 1,
    }


FIELDS = {
    'profit': ['OPERATE_INCOME', 'OPERATE_COST', 'NETPROFIT', 'PARENT_NETPROFIT', 'RESEARCH_EXPENSE'],
    'balance': ['TOTAL_ASSETS', 'TOTAL_LIABILITIES', 'TOTAL_PARENT_EQUITY', 'INVENTORY', 'ACCOUNTS_RECE'],
    'cashflow': ['NETCASH_OPERATE'],
}


class Reports:
    """Link each current report to exact fiscal quarters, never to the preceding row."""
    def __init__(self, reports, current, dates):
        self.current = current
        self.dates = np.asarray(dates, dtype='datetime64[D]')[:, None]
        self.reports = reports
        self.known = np.r_[np.datetime64('NaT', 'D'), reports.known_actual.to_numpy('datetime64[D]')]
        self.q = reports.REPORT_DATE.dt.quarter.to_numpy()
        self.period = reports.REPORT_DATE.dt.year.to_numpy() * 4 + self.q
        self.idx = pd.MultiIndex.from_arrays([reports.code, self.period])
        if not self.idx.is_unique or current.max() > len(reports):
            raise ValueError('Invalid report keys')
        self.links = {}

    def ids(self, lag=0, annual=False):
        key = lag, annual
        if key not in self.links:
            target = self.period - lag
            if annual:
                # For a non-annual report this is the prior fiscal year end.
                target = target - ((target - 1) % 4 + 1)
            keys = pd.MultiIndex.from_arrays([self.reports.code, target])
            link = np.r_[0, self.idx.get_indexer(keys) + 1].astype('int32')
            ids = link[self.current]
            self.links[key] = np.where(self.known[ids] < self.dates, ids, 0)
        return self.links[key]

    def field(self, name, lag=0, annual=False):
        vals = self.reports[name].to_numpy(dtype=float, na_value=np.nan)
        return np.r_[np.nan, vals][self.ids(lag, annual)]

    def quarter(self, lag):
        return np.r_[0, self.q][self.ids(lag)]

    def ttm(self, name, lag=0):
        ytd = self.field(name, lag)
        return np.where(self.quarter(lag) == 4, ytd,
                        ytd + self.field(name, lag, True) - self.field(name, lag + 4))

    def single(self, name, lag=0):
        ytd = self.field(name, lag)
        return np.where(self.quarter(lag) == 1, ytd, ytd - self.field(name, lag + 1))


def finance_features(r):
    general = np.r_[False, r.reports.ORG_TYPE.eq('通用').to_numpy()][r.ids()]
    asset, prior_asset = r.field('TOTAL_ASSETS'), r.field('TOTAL_ASSETS', 4)
    mean_asset = (asset + prior_asset) / 2
    equity = r.field('TOTAL_PARENT_EQUITY')
    income = r.ttm('PARENT_NETPROFIT')
    sales = r.ttm('OPERATE_INCOME')
    cfo = r.ttm('NETCASH_OPERATE')
    sq = r.single('PARENT_NETPROFIT')

    def roe(lag):
        start, end = r.field('TOTAL_PARENT_EQUITY', lag + 4), r.field('TOTAL_PARENT_EQUITY', lag)
        mean = np.where((start > 0) & (end > 0), (start + end) / 2, np.nan)
        return ratio(r.ttm('PARENT_NETPROFIT', lag), mean)

    cur_roe = roe(0)
    shared = {
        'ROE_TTM': cur_roe,
        'ROA_TTM': ratio(r.ttm('NETPROFIT'), mean_asset),
        'DEBT_RATIO': ratio(r.field('TOTAL_LIABILITIES'), asset),
        'REVENUE_GROWTH_TTM': ratio(sales, r.ttm('OPERATE_INCOME', 4)) - 1,
        'ASSET_GROWTH_YOY': ratio(asset, prior_asset) - 1,
        'PROFIT_CHANGE_SQ': ratio(sq - r.single('PARENT_NETPROFIT', 4), prior_asset),
        'ROE_CHANGE_YOY': cur_roe - roe(4),
    }
    specific = {
        'GROSS_MARGIN_TTM': ratio(sales - r.ttm('OPERATE_COST'), sales),
        'CFO_ASSET_TTM': ratio(cfo, mean_asset),
        'INVENTORY_RATIO': ratio(r.field('INVENTORY'), asset),
        'RECEIVABLE_RATIO': ratio(r.field('ACCOUNTS_RECE'), asset),
        'RD_RATIO_TTM': ratio(r.ttm('RESEARCH_EXPENSE'), sales),
    }
    shared.update({name: np.where(general, x, np.nan) for name, x in specific.items()})
    components = dict(PARENT_NETPROFIT_TTM=income, PARENT_EQUITY_LF=equity, OPERATE_INCOME_TTM=sales,
                      NETCASH_OPERATE_TTM=cfo, PARENT_NETPROFIT_SQ=sq)
    return shared, components


def value_features(market, components):
    cap = market['TOTAL_MARKET_CAP']
    return {
        'EP_TTM': ratio(components['PARENT_NETPROFIT_TTM'], cap),
        'BP_LF': ratio(components['PARENT_EQUITY_LF'], cap),
        'SP_TTM': ratio(components['OPERATE_INCOME_TTM'], cap),
        'CFP_TTM': ratio(components['NETCASH_OPERATE_TTM'], cap),
        'SIZE': np.log(np.where(cap > 0, cap, np.nan)),
        'FLOAT_RATIO': ratio(market['FREE_SHARES_A'], market['TOTAL_SHARES']),
    }

def trailing_dividends(events, dates, codes):
    """Estimated cash on ex-dates in (t - 12 calendar months, t], per issuer."""
    y = np.zeros((len(dates), len(codes)))
    left = (dates - pd.DateOffset(years=1)).to_numpy()
    for code, g in events.groupby('代码'):
        g = g.sort_values('除权除息日')
        when = g.除权除息日.to_numpy()
        cash = np.r_[0., g.estimated_cash.to_numpy().cumsum()]
        y[:, codes.get_loc(code)] = (cash[when.searchsorted(dates, side='right')]
                                     - cash[when.searchsorted(left, side='right')])
    return y
