"""
A股动量因子小回测（学习项目）

思路：
  1. 用腾讯行情或 AKShare 拉一组 A 股的日线（前复权）
  2. 因子 = 过去 N 日涨幅（动量）
  3. 每 REBALANCE 个交易日调仓，买入因子最高的前 1/3，等权持有
  4. 和"全部股票等权持有"对比，输出收益、波动、夏普、最大回撤和净值图

运行：
  pip install -r requirements.txt
  python backtest.py            # 读取腾讯缓存，首次联网
  python backtest.py --demo     # 用随机生成的数据跑通流程（不联网，仅测试代码）
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------- 参数 ----------------
STOCKS = {
    "600519": "Moutai", "000858": "Wuliangye", "601318": "Ping An",
    "600036": "CMB", "300750": "CATL", "000333": "Midea",
    "601166": "Industrial Bank", "600900": "Yangtze Power", "002594": "BYD",
    "600276": "Hengrui", "000651": "Gree", "601899": "Zijin Mining",
    "600030": "CITIC Securities", "000001": "Ping An Bank",
    "002415": "Hikvision", "600887": "Yili",
}
START, END = "20200101", "20251231"
LOOKBACK = 20        # 动量回看天数
REBALANCE = 5        # 调仓间隔（交易日）
TOP_FRAC = 1 / 3     # 持有因子最高的比例
COST = 0.001         # 单边换手成本（佣金+印花税+滑点的粗略估计）
DATA_DIR = "data"


# ---------------- 数据 ----------------
def fetch_real() -> pd.DataFrame:
    import akshare as ak

    os.makedirs(DATA_DIR, exist_ok=True)
    closes = {}
    for code in STOCKS:
        path = os.path.join(DATA_DIR, f"{code}.csv")
        if os.path.exists(path):
            df = pd.read_csv(path, parse_dates=["date"])
        else:
            raw = ak.stock_zh_a_hist(
                symbol=code, period="daily",
                start_date=START, end_date=END, adjust="qfq",
            )
            df = raw[["日期", "收盘"]].rename(columns={"日期": "date", "收盘": "close"})
            df["date"] = pd.to_datetime(df["date"])
            df.to_csv(path, index=False)
        closes[code] = df.set_index("date")["close"]
    return pd.DataFrame(closes).sort_index().dropna(how="all")


def fetch_demo(seed: int = 0) -> pd.DataFrame:
    """随机游走数据，仅用于测试代码流程，结果没有任何投资意义。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", "2025-12-31")
    rets = rng.normal(0.0004, 0.02, size=(len(dates), len(STOCKS)))
    prices = 100 * np.exp(np.cumsum(rets, axis=0))
    return pd.DataFrame(prices, index=dates, columns=list(STOCKS))


# ---------------- 回测 ----------------
def backtest(close: pd.DataFrame) -> pd.DataFrame:
    close = close.ffill()
    ret = close.pct_change()
    factor = close.pct_change(LOOKBACK)

    # 调仓日：每 REBALANCE 个交易日一次
    rebalance_days = close.index[LOOKBACK::REBALANCE]
    n_hold = max(1, int(round(close.shape[1] * TOP_FRAC)))

    weights = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    for d in rebalance_days:
        f = factor.loc[d].dropna()
        if len(f) < n_hold:
            continue
        w = pd.Series(0.0, index=close.columns)
        w[f.nlargest(n_hold).index] = 1.0 / n_hold
        weights.loc[d] = w
    weights = weights.ffill().fillna(0.0)

    # 关键：用 t 日收盘算出的权重，只能赚 t+1 日的收益，避免未来函数
    held = weights.shift(1).fillna(0.0)
    turnover = held.diff().abs().sum(axis=1).fillna(0.0)
    strat = (held * ret).sum(axis=1) - turnover * COST

    bench = ret.mean(axis=1)  # 所有股票等权
    out = pd.DataFrame({"strategy": strat, "benchmark": bench})
    return out.iloc[LOOKBACK + 1:]


def metrics(r: pd.Series) -> dict:
    nav = (1 + r).cumprod()
    years = len(r) / 252
    ann_ret = nav.iloc[-1] ** (1 / years) - 1
    ann_vol = r.std() * np.sqrt(252)
    sharpe = r.mean() * 252 / ann_vol if ann_vol > 0 else float("nan")
    mdd = (nav / nav.cummax().clip(lower=1) - 1).min()
    return {"total_return": nav.iloc[-1]-1, "annual_return": ann_ret, "annual_vol": ann_vol,
            "sharpe": sharpe, "max_drawdown": mdd}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="用随机数据测试流程")
    ap.add_argument("--akshare", action="store_true", help="改用东方财富数据")
    args = ap.parse_args()

    if args.demo:
        close = fetch_demo()
        prefix = "demo_"
    elif args.akshare:
        close = fetch_real()
        prefix = "ak_"
    else:
        from pathlib import Path
        from tencent import download
        folder = Path("tencent")
        folder.mkdir(exist_ok=True)
        series = {}
        for code in STOCKS:
            path = folder / (code + ".csv")
            if not path.exists():
                download(code)
            series[code] = pd.read_csv(path, index_col="date", parse_dates=True)["close"]
        close = pd.DataFrame(series).sort_index()
        prefix = ""
    if close.index.has_duplicates or (close <= 0).any().any() or close.iloc[0].isna().any():
        raise ValueError("请检查日期、首日数据及复权价格")
    res = backtest(close)

    table = pd.DataFrame({c: metrics(res[c]) for c in res.columns}).T
    print(table.to_string(float_format=lambda x: f"{x:.3f}"))

    nav = (1 + res).cumprod()
    table.to_csv(prefix + "metrics.csv")
    nav.to_csv(prefix + "nav.csv")
    print(nav.index[0], nav.index[-1], len(nav))
    plt.figure(figsize=(10, 5))
    plt.rcParams["axes.prop_cycle"] = matplotlib.cycler(color=["#08786e","#c25b28"])
    plt.grid(axis="y", alpha=.2)
    nav["strategy"].plot(label="Momentum top 1/3")
    nav["benchmark"].plot(label="Equal-weight benchmark")
    plt.title("Momentum factor backtest" + (" (DEMO: random data)" if args.demo else ""))
    plt.ylabel("Net value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(prefix + "result.png", dpi=150)
    print("saved", prefix + "result.png")


if __name__ == "__main__":
    main()
