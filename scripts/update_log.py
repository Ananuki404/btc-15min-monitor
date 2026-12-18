"""Auto-log every settled Kalshi BTC 15-min window.

For each window it records Kalshi's target and result, the market's Up/Down
prices 10, 5 and 1 minute(s) before close, the model's fair odds at those
moments (from Coinbase 1-minute candles), and a $10 paper trade on the
model's side. Safe to run repeatedly: it only adds windows it hasn't seen.
Stdlib only, so it runs on a bare GitHub Actions runner.
"""
import json, math, os, sys, time, urllib.request, datetime as dt

KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
COINBASE = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
LOG = os.path.join(os.path.dirname(__file__), "..", "data", "log.json")
STAKE = 10.0
EDGE_MIN = 0.05
LOOKBACK_H = float(os.environ.get("LOOKBACK_HOURS", "6"))


def get(url):
    for i in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "btc-15min-monitor"})
            return json.load(urllib.request.urlopen(req, timeout=20))
        except Exception:
            time.sleep(1 + 2 * i)
    raise RuntimeError("failed: " + url)


def iso(ts):
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ts(s):
    return int(dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())


def coinbase_minutes(start, end):
    out = {}
    t = start
    while t < end:
        e = min(t + 300 * 60, end)
        for r in get(f"{COINBASE}?granularity=60&start={iso(t)}&end={iso(e)}"):
            out[r[0]] = r  # [time, low, high, open, close, volume]
        t = e
        time.sleep(0.15)
    return out


def phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def fee(p):
    return 0.07 * p * (1 - p)  # Kalshi taker fee per $1 contract, approx.


def snapshot(m, cb, kc, close, mins_left):
    """Model call and market prices `mins_left` minutes before close."""
    t = close - mins_left * 60
    k = cb.get(t - 60)  # minute candle ending at t
    hist = [cb.get(t - 60 * i) for i in range(61, 0, -1)]
    if not k or any(h is None for h in hist):
        return None
    closes = [h[4] for h in hist]
    r = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
    mu = sum(r) / len(r)
    sigma = math.sqrt(sum((x - mu) ** 2 for x in r) / len(r)) * closes[-1]
    pre = cb.get(ts(m["open_time"]) - 60)
    offset = m["floor_strike"] - sum(pre[1:5]) / 4 if pre else 0.0  # Coinbase vs BRTI gap
    price = k[4] + offset
    T = mins_left
    var = sigma ** 2 * (T - 1 + 1 / 3) if T > 1 else sigma ** 2 * T ** 3 / 3
    fair = phi((price - m["floor_strike"]) / math.sqrt(var)) if var > 0 else float(price >= m["floor_strike"])
    c = kc.get(t)
    if not c:
        return None
    ya = float(c["yes_ask"]["close_dollars"])
    yb = float(c["yes_bid"]["close_dollars"])
    side = "Up" if fair >= 0.5 else "Down"
    cost = ya if side == "Up" else 1 - yb
    p_side = fair if side == "Up" else 1 - fair
    edge = p_side - cost - fee(cost)
    won = (m["result"] == "yes") == (side == "Up")
    if 0 < cost < 1:
        n = STAKE / cost
        pnl = n * (1 - cost) - n * fee(cost) if won else -STAKE - n * fee(cost)
    else:
        pnl = 0.0
    return {"price": round(price, 2), "fair_up": round(fair, 3), "up_cost": round(ya, 3),
            "down_cost": round(1 - yb, 3), "call": side, "edge": round(edge, 3),
            "right": won, "pnl": round(pnl, 2), "edge_trade": edge >= EDGE_MIN and 0 < cost < 1}


def main():
    log = json.load(open(LOG)) if os.path.exists(LOG) else []
    seen = {e["ticker"] for e in log}
    since = time.time() - LOOKBACK_H * 3600
    markets, cursor = [], ""
    while True:
        d = get(f"{KALSHI}/markets?series_ticker=KXBTC15M&status=settled&limit=200&min_close_ts={int(since)}" + (f"&cursor={cursor}" if cursor else ""))
        markets += d["markets"]
        cursor = d.get("cursor") or ""
        if not cursor or not d["markets"]:
            break
    markets = [m for m in markets if m["ticker"] not in seen and m.get("result") in ("yes", "no") and m.get("floor_strike")]
    if not markets:
        print("nothing new"); return
    lo = min(ts(m["open_time"]) for m in markets) - 70 * 60
    hi = max(ts(m["close_time"]) for m in markets)
    cb = coinbase_minutes(lo, hi)
    added = 0
    for m in sorted(markets, key=lambda m: m["close_time"]):
        close = ts(m["close_time"])
        kd = get(f"{KALSHI}/series/KXBTC15M/markets/{m['ticker']}/candlesticks?start_ts={ts(m['open_time'])}&end_ts={close}&period_interval=1")
        kc = {c["end_period_ts"]: c for c in kd.get("candlesticks", [])}
        s10 = snapshot(m, cb, kc, close, 10)
        s5 = snapshot(m, cb, kc, close, 5)
        s1 = snapshot(m, cb, kc, close, 1)
        if not s1:
            continue
        log.append({"ticker": m["ticker"], "open": m["open_time"], "close": m["close_time"],
                    "target": m["floor_strike"], "settle": float(m["expiration_value"] or 0),
                    "result": "Up" if m["result"] == "yes" else "Down", "t10": s10, "t5": s5, "t1": s1})
        added += 1
        time.sleep(0.1)
    log.sort(key=lambda e: e["close"], reverse=True)
    log = log[:3000]
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    json.dump(log, open(LOG, "w"), separators=(",", ":"))
    print(f"added {added}, total {len(log)}")


if __name__ == "__main__":
    main()
