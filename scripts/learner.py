"""$3.50 paper trader at 10 minutes left, with a self-learning model.

Every settled Kalshi BTC 15-min window gets a row of features taken at
10:00 left (data/t10.json). Then two models are replayed over all rows in
time order, walk-forward: each window is predicted using only windows that
closed before it, and the learner updates on that window's result only
after its trade is booked.

- Baseline: the fixed distance/volatility model (never changes).
- Learner: online logistic regression that starts as an exact copy of the
  baseline and adjusts weights on the baseline's odds, Kalshi's own price,
  and momentum signals. An L2 pull back to the baseline keeps it from
  chasing noise in small samples.

The learner only places trades once it has beaten the baseline's
walk-forward log-loss over at least MIN_PROOF windows; until then it
follows the baseline. Both models' results are always written out.

Trades follow Kalshi's rules: $1 contracts bought at the ask in whole
contracts with a $3.50 budget, taker fee ceil(0.07 * C * P * (1 - P)) to the
cent, a win pays $1 a contract.
"""
import json, math, os, time, datetime as dt
from update_log import get, ts, phi, coinbase_minutes, KALSHI

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
ROWS = os.path.join(DATA, "t10.json")
OUT = os.path.join(DATA, "paper.json")
BUDGET = 3.5
TIERS = [("High", 0.80), ("Medium", 0.65), ("Low", 0.0)]
EDGE_MIN = 0.05
MIN_PROOF = 200
LR, L2 = 0.03, 0.02
LOOKBACK_H = float(os.environ.get("LOOKBACK_HOURS", "6"))
NAMES = ["bias", "baseline odds", "Kalshi price", "5-min momentum", "EMA trend", "RSI"]
W0 = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]


def logit(p):
    p = min(max(p, 0.0025), 0.9975)
    return math.log(p / (1 - p))


def ema(a, n):
    k, e = 2 / (n + 1), a[0]
    for v in a[1:]:
        e = v * k + e * (1 - k)
    return e


def rsi(c, n=14):
    g = l = 0.0
    for i in range(1, n + 1):
        d = c[i] - c[i - 1]
        g, l = g + max(d, 0), l + max(-d, 0)
    g, l = g / n, l / n
    for i in range(n + 1, len(c)):
        d = c[i] - c[i - 1]
        g, l = (g * (n - 1) + max(d, 0)) / n, (l * (n - 1) + max(-d, 0)) / n
    return 100 - 100 / (1 + g / l) if l else 100


def features(m, cb, kc):
    close = ts(m["close_time"])
    t = close - 600
    hist = [cb.get(t - 60 * i) for i in range(61, 0, -1)]
    c = kc.get(t)
    pre = cb.get(ts(m["open_time"]) - 60)
    if any(h is None for h in hist) or not c or not pre:
        return None
    closes = [h[4] for h in hist]
    r = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
    mu = sum(r) / len(r)
    sigma = math.sqrt(sum((x - mu) ** 2 for x in r) / len(r)) * closes[-1]
    if sigma <= 0:
        return None
    offset = m["floor_strike"] - sum(pre[1:5]) / 4
    price = closes[-1] + offset
    base = phi((price - m["floor_strike"]) / math.sqrt(sigma ** 2 * (10 - 1 + 1 / 3)))
    ya, yb = float(c["yes_ask"]["close_dollars"]), float(c["yes_bid"]["close_dollars"])
    return {"ticker": m["ticker"], "open": m["open_time"], "close": m["close_time"],
            "target": m["floor_strike"], "result": "Up" if m["result"] == "yes" else "Down",
            "price": round(price, 2), "sigma": round(sigma, 2), "base": round(base, 4),
            "ask": ya, "bid": yb,
            "mom5": round((closes[-1] - closes[-6]) / (sigma * math.sqrt(5)), 4),
            "ema": round((ema(closes, 9) - ema(closes, 21)) / sigma, 4),
            "rsi": round((rsi(closes) - 50) / 50, 4)}


def collect():
    rows = json.load(open(ROWS)) if os.path.exists(ROWS) else []
    seen = {r["ticker"] for r in rows}
    since = time.time() - LOOKBACK_H * 3600
    markets, cursor = [], ""
    while True:
        d = get(f"{KALSHI}/markets?series_ticker=KXBTC15M&status=settled&limit=200&min_close_ts={int(since)}" + (f"&cursor={cursor}" if cursor else ""))
        markets += d["markets"]
        cursor = d.get("cursor") or ""
        if not cursor or not d["markets"]:
            break
    markets = [m for m in markets if m["ticker"] not in seen and m.get("result") in ("yes", "no") and m.get("floor_strike")]
    if markets:
        cb = coinbase_minutes(min(ts(m["open_time"]) for m in markets) - 70 * 60, max(ts(m["close_time"]) for m in markets))
        for m in markets:
            close = ts(m["close_time"])
            kd = get(f"{KALSHI}/series/KXBTC15M/markets/{m['ticker']}/candlesticks?start_ts={ts(m['open_time'])}&end_ts={close}&period_interval=1")
            f = features(m, cb, {c["end_period_ts"]: c for c in kd.get("candlesticks", [])})
            if f:
                rows.append(f)
            time.sleep(0.1)
    rows.sort(key=lambda r: r["close"])
    rows = rows[-6000:]
    json.dump(rows, open(ROWS, "w"), separators=(",", ":"))
    return rows


def x_of(r):
    return [1.0, logit(r["base"]), logit((r["ask"] + r["bid"]) / 2), r["mom5"], r["ema"], r["rsi"]]


def trade(p_up, r):
    """Buy the favored side with a $2 budget at the ask. Returns a dict or None."""
    side = "Up" if p_up >= 0.5 else "Down"
    cost = r["ask"] if side == "Up" else round(1 - r["bid"], 4)
    if not 0.01 <= cost <= 0.99:
        return None
    n = int(BUDGET // cost)
    if n < 1:
        return None
    fee = math.ceil(round(0.07 * n * cost * (1 - cost) * 100, 6)) / 100
    p_side = p_up if side == "Up" else 1 - p_up
    won = r["result"] == side
    pnl = (n * (1 - cost) if won else -n * cost) - fee
    edge = p_side - cost - fee / n
    return {"side": side, "cost": cost, "n": n, "fee": fee, "won": won, "pnl": round(pnl, 2),
            "p": round(p_side, 3), "edge": round(edge, 3)}


def replay(rows):
    w = W0[:]
    hist, ll_b, ll_l = [], [], []
    for r in rows:
        x = x_of(r)
        y = 1.0 if r["result"] == "Up" else 0.0
        pb = r["base"]
        pl = 1 / (1 + math.exp(-max(min(sum(a * b for a, b in zip(w, x)), 30), -30)))
        # learner is trusted only if it beat baseline on the windows before this one
        recent_b, recent_l = ll_b[-500:], ll_l[-500:]
        proven = len(recent_b) >= MIN_PROOF and sum(recent_l) < sum(recent_b)
        tb, tl = trade(pb, r), trade(pl if proven else pb, r)
        hist.append({"close": r["close"], "open": r["open"], "target": r["target"], "result": r["result"],
                     "base": round(pb, 3), "learn": round(pl, 3), "proven": proven,
                     "up_cost": r["ask"], "down_cost": round(1 - r["bid"], 3), "tb": tb, "tl": tl})
        eps = 1e-4
        ll_b.append(-math.log(max(pb if y else 1 - pb, eps)))
        ll_l.append(-math.log(max(pl if y else 1 - pl, eps)))
        # learn from this window only now that its trade is booked
        g = pl - y
        w = [wi - LR * (g * xi + L2 * (wi - w0)) for wi, xi, w0 in zip(w, x, W0)]
        hist[-1]["_w"], hist[-1]["_llb"], hist[-1]["_lll"] = w[:], ll_b[-1], ll_l[-1]
        hist[-1]["_shadow"] = trade(pl, r)
    return w, hist, ll_b, ll_l


FRIENDLY = {"bias": "a lean toward Down or Up overall", "baseline odds": "the original odds",
            "Kalshi price": "Kalshi's own price", "5-min momentum": "the last 5 minutes' direction",
            "EMA trend": "the EMA trend", "RSI": "RSI"}


def daily(hist):
    from zoneinfo import ZoneInfo
    et = ZoneInfo("America/New_York")
    days = {}
    for h in hist:
        d = dt.datetime.fromisoformat(h["close"].replace("Z", "+00:00")).astimezone(et).strftime("%Y-%m-%d")
        days.setdefault(d, []).append(h)
    out, prev_w, prev_mode = [], W0[:], None
    for d, hs in sorted(days.items()):
        n = len(hs)
        br = sum((h["base"] >= .5) == (h["result"] == "Up") for h in hs)
        lr = sum((h["learn"] >= .5) == (h["result"] == "Up") for h in hs)
        bp = sum(h["tb"]["pnl"] for h in hs if h["tb"])
        lp = sum(h["_shadow"]["pnl"] for h in hs if h["_shadow"])
        w = hs[-1]["_w"]
        mode = "own" if hs[-1]["proven"] else "copying"
        moves = sorted([m for m in zip(NAMES, w, prev_w) if m[0] != "bias"], key=lambda t: -abs(t[1] - t[2]))
        if abs(moves[0][1] - moves[0][2]) < 0.01:
            moves = [m for m in zip(NAMES, w, prev_w) if m[0] == "bias"] + moves
        name, now, was = moves[0]
        parts = []
        if prev_mode and mode != prev_mode:
            parts.append("It started trading its own way." if mode == "own" else "It went back to copying the original.")
        if abs(now - was) >= 0.01 and name != "bias":
            parts.append(f"Biggest change: it now trusts {FRIENDLY[name]} {'more' if abs(now) > abs(was) else 'less'}.")
        elif abs(now - was) >= 0.01:
            parts.append("Biggest change: it adjusted its overall Up/Down lean.")
        else:
            parts.append("Barely changed today.")
        parts.insert(0, f"Learner called {lr} of {n} right, the original {br}.")
        out.append({"day": d, "windows": n, "base_right": br, "learn_right": lr,
                    "base_pnl": round(bp, 2), "learn_pnl": round(lp, 2),
                    "base_err": round(sum(h["_llb"] for h in hs) / n, 4), "learn_err": round(sum(h["_lll"] for h in hs) / n, 4),
                    "mode": mode, "weights": [round(v, 3) for v in w], "summary": " ".join(parts)})
        prev_w, prev_mode = w, mode
    return out


def tier_of(p_up):
    c = max(p_up, 1 - p_up)
    return next(name for name, lo in TIERS if c >= lo)


def tiers(hist):
    out = []
    for name, lo in TIERS:
        t = [h["tb"] for h in hist if h["tb"] and tier_of(h["base"]) == name]
        out.append({"tier": name, "from": lo, "trades": len(t), "won": sum(x["won"] for x in t),
                    "pnl": round(sum(x["pnl"] for x in t), 2),
                    "avg_cost": round(sum(x["cost"] for x in t) / len(t), 3) if t else None})
    return out


def summary(hist, key, edge_only):
    t = [h[key] for h in hist if h[key] and (not edge_only or h[key]["edge"] >= EDGE_MIN)]
    return {"trades": len(t), "won": sum(x["won"] for x in t), "pnl": round(sum(x["pnl"] for x in t), 2),
            "staked": round(sum(x["n"] * x["cost"] for x in t), 2)}


def equity(hist):
    b = l = 0.0
    out = []
    for h in hist:
        b += h["tb"]["pnl"] if h["tb"] else 0
        l += h["tl"]["pnl"] if h["tl"] else 0
        out.append([h["close"], round(b, 2), round(l, 2)])
    return out


def main():
    rows = collect()
    if not rows:
        print("no rows"); return
    w, hist, ll_b, ll_l = replay(rows)
    n = len(ll_b)
    out = {"updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "windows": n,
           "budget": BUDGET, "edge_min": EDGE_MIN, "min_proof": MIN_PROOF,
           "proven_now": hist[-1]["proven"] if hist else False,
           "logloss": {"baseline": round(sum(ll_b) / n, 4), "learner": round(sum(ll_l) / n, 4),
                       "baseline_recent": round(sum(ll_b[-500:]) / len(ll_b[-500:]), 4),
                       "learner_recent": round(sum(ll_l[-500:]) / len(ll_l[-500:]), 4)},
           "weights": [{"name": a, "w": round(b, 3), "start": c} for a, b, c in zip(NAMES, w, W0)],
           "baseline": {"all": summary(hist, "tb", False), "edge": summary(hist, "tb", True)},
           "learner": {"all": summary(hist, "tl", False), "edge": summary(hist, "tl", True)},
           "equity": equity(hist)[-2000:],
           "daily": daily(hist)[-60:],
           "tiers": tiers(hist), "tiers_7d": tiers(hist[-672:]),
           "recent": [{k: v for k, v in h.items() if not k.startswith("_")} for h in hist[::-1][:80]]}
    json.dump(out, open(OUT, "w"), separators=(",", ":"))
    print(json.dumps({k: out[k] for k in ("windows", "proven_now", "logloss", "baseline", "learner")}))
    print(out["weights"])


if __name__ == "__main__":
    main()
