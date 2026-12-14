import csv, json, time, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


def download(code):
    symbol = ("sh" if code.startswith("6") else "sz") + code
    rows = []
    for year in range(2020, 2026):
        url = ("https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param="
               f"{symbol},day,{year}-01-01,{year}-12-31,640,qfq")
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=12) as response:
                    data = json.load(response)["data"][symbol]
                prices = data.get("qfqday") or data["day"]
                if len(prices) < 200:
                    raise ValueError("incomplete year")
                rows.extend((r[0], float(r[2])) for r in prices)
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1 + attempt)
    path = Path("tencent") / (code + ".csv")
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["date", "close"])
        writer.writerows(rows)
    print(code, len(rows), flush=True)


if __name__ == "__main__":
    from backtest import STOCKS
    Path("tencent").mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(download, STOCKS))
