"""Paper trading book for Claude: ₹1,00,000 of pretend money, F&O option buying only.

Claude decides the trades (it calls POST /api/paper/*). This module only does what a broker
would: fills at the live bid/ask from Angel's quote, charges real costs, watches every open
position every few seconds and sells it the moment its stop or target is touched, and squares
everything off at 15:20. Nothing here places a real order.
"""
import json
import os
import threading
import time
from datetime import datetime

START_CASH = 100000.0
TICK_S = float(os.environ.get("PAPER_TICK_S", "3"))
SQUARE_OFF = "15:20"
# sha256 of the key Claude holds (macOS Keychain "intraday-paper-key"). The key itself is not in the repo.
KEY_SHA = "673864a4e8210d5572198932f753b5285dd654678939318ab3b03ff0ad67218e"


def charges(buy_val, sell_val, orders=2):
    """Indian F&O option-buying costs for one round trip (discount broker)."""
    brokerage = 20.0 * orders
    stt = 0.001 * sell_val                      # 0.1% on the sell premium
    exch = 0.0003503 * (buy_val + sell_val)     # NSE transaction charge
    sebi = 10e-7 * (buy_val + sell_val)
    stamp = 0.00003 * buy_val
    gst = 0.18 * (brokerage + exch + sebi)
    return round(brokerage + stt + exch + sebi + stamp + gst, 2)


class PaperBook:
    def __init__(self, client, master, instruments, tz, path, log=None, slack=None):
        self.client, self.master, self.instruments, self.tz = client, master, instruments, tz
        self.path, self.log, self.slack = path, log, slack
        self.lock = threading.Lock()
        self.state = {"day": None, "cash": START_CASH, "positions": [], "closed": [], "notes": [], "next_id": 1}
        self.quotes = {}          # token -> {"ltp","bid","ask","at"}
        self.errors = []
        self._load()

    # ── persistence (Railway disk is ephemeral; this survives everything except a redeploy) ──
    def _load(self):
        try:
            with open(self.path) as f:
                self.state.update(json.load(f))
        except Exception:
            pass

    def _save(self):
        try:
            with open(self.path, "w") as f:
                json.dump(self.state, f)
        except Exception as e:
            self._warn(f"save: {e}")

    def _now(self):
        return datetime.now(self.tz)

    def _warn(self, msg):
        self.errors = (self.errors + [f"{self._now():%H:%M:%S} {msg}"])[-15:]
        if self.log:
            self.log.warning(f"[paper] {msg}")

    # ── contract lookup ──
    def find(self, inst, strike, otype, expiry=None):
        info = self.instruments[inst.upper()]
        prefix = info["expiry_prefix"]
        today = self._now().date()
        exps = {}
        for (nm, k, ot, exp), row in self.master.nfo.items():
            if nm == prefix and ot == otype and float(k) == float(strike):
                try:
                    dt = datetime.strptime(exp, "%d%b%Y").date()
                except Exception:
                    continue
                if dt >= today:
                    exps[dt] = (exp, row)
        if not exps:
            raise ValueError(f"no {inst} {strike} {otype} contract")
        if expiry:
            hit = [v for v in exps.values() if v[0].upper() == expiry.upper()]
            if not hit:
                raise ValueError(f"expiry {expiry} not found; have {sorted(v[0] for v in exps.values())}")
            exp, row = hit[0]
        else:
            exp, row = exps[min(exps)]
        lot = int(row.get("lotsize") or info["lot_size"])
        return {"token": str(row["token"]), "symbol": row.get("symbol"), "expiry": exp, "lot": lot,
                "label": f"{inst.upper()} {int(float(strike))} {otype}"}

    def quote(self, tokens):
        r = self.client.api.getMarketData(mode="FULL", exchangeTokens={"NFO": [str(t) for t in tokens]})
        out = {}
        stamp = self._now().strftime("%H:%M:%S")
        for it in (((r or {}).get("data") or {}).get("fetched") or []):
            tok = str(it.get("symbolToken") or it.get("symboltoken") or "")
            if not it.get("ltp"):
                continue
            dep = it.get("depth") or {}
            bid = next((float(x["price"]) for x in dep.get("buy") or [] if float(x.get("price") or 0) > 0), None)
            ask = next((float(x["price"]) for x in dep.get("sell") or [] if float(x.get("price") or 0) > 0), None)
            out[tok] = {"ltp": float(it["ltp"]), "bid": bid, "ask": ask, "at": stamp}
        self.quotes.update(out)
        return out

    # ── orders (Claude calls these) ──
    def _roll_day(self):
        d = self._now().strftime("%Y-%m-%d")
        if self.state.get("day") != d:
            # A new day carries forward what the account was worth at the last close (Ketan, 1 Dec:
            # "start with the remaining amount"). Past days stay in "history".
            hist = self.state.get("history", [])
            carry = START_CASH
            if self.state.get("day"):
                s = self.summary()
                # A restored day that already sits in history (and traded nothing since) is not added twice.
                if self.state.get("closed") or not any(h.get("day") == s["day"] for h in hist):
                    hist.append(s)
                carry = s["equity"]
            elif hist:
                carry = hist[-1]["equity"]
            self.state = {"day": d, "day_start": round(carry, 2), "cash": round(carry, 2), "positions": [],
                          "closed": [], "notes": [], "next_id": 1, "history": hist[-60:]}

    def restore_today(self, today):
        """Put back today's closed trades and notes after a mid-day restart (Railway wipes the disk)."""
        with self.lock:
            if self.state.get("positions"):
                raise ValueError("positions open, not restoring")
            if today.get("day") != self._now().strftime("%Y-%m-%d"):
                raise ValueError("not today's book")
            for k in ("day", "day_start", "cash", "closed", "notes", "next_id"):
                if k in today:
                    self.state[k] = today[k]
            self.state["positions"] = []
            self._save()
            return self.summary()

    def restore(self, history):
        """Re-seed past days after a redeploy wiped the disk (Railway has no volume). Angel keeps the
        ledger on its server and sends it back; today's book restarts from the last day's close."""
        with self.lock:
            if self.state.get("positions"):
                raise ValueError("positions open, not restoring")
            hist = [h for h in history if h.get("day") and h.get("equity")]
            hist.sort(key=lambda h: h["day"])
            if not hist:
                raise ValueError("empty history")
            today = self.state.get("day") == self._now().strftime("%Y-%m-%d")
            closed_today = self.state.get("closed") if today else []
            if closed_today:
                raise ValueError("today already has trades, not restoring")
            self.state = {"day": None, "cash": hist[-1]["equity"], "positions": [], "closed": [], "notes": [],
                          "next_id": 1, "history": hist[-60:]}
            self._roll_day()
            self._save()
            return self.summary()

    def buy(self, inst, strike, otype, lots, sl, target, why, expiry=None, trail=None):
        with self.lock:
            self._roll_day()
            if self._now().strftime("%H:%M") >= SQUARE_OFF:
                raise ValueError("after 15:20, no new trades")
            c = self.find(inst, strike, otype, expiry)
            q = self.quote([c["token"]]).get(c["token"])
            if not q:
                raise ValueError("no live quote")
            px = q["ask"] or q["ltp"]
            qty = int(lots) * c["lot"]
            cost = px * qty
            est = charges(cost, cost)
            if cost + est > self.state["cash"]:
                raise ValueError(f"needs ₹{cost + est:,.0f}, cash ₹{self.state['cash']:,.0f}")
            if not (float(sl) < px < float(target)):
                raise ValueError(f"need SL < fill ({px}) < target")
            p = {"id": self.state["next_id"], **c, "lots": int(lots), "qty": qty, "entry": px, "ltp_at_entry": q["ltp"],
                 "sl": float(sl), "target": float(target), "trail": float(trail) if trail else None,
                 "high": px, "in": self._now().strftime("%H:%M:%S"), "why": why, "cost": round(cost, 2),
                 "log": [f"{self._now():%H:%M:%S} bought {qty} at ₹{px} (ask; ltp {q['ltp']})"]}
            self.state["next_id"] += 1
            self.state["cash"] = round(self.state["cash"] - cost, 2)
            self.state["positions"].append(p)
            self._save()
        self._tell(f"🧪 *Paper BUY {p['label']}* ({p['expiry']}) {p['lots']} lot · ₹{px} · SL ₹{p['sl']} · target ₹{p['target']}\n_{why}_")
        return p

    def _close(self, p, px, why):
        qty = p["qty"]
        sell = px * qty
        ch = charges(p["cost"], sell)
        pnl = round(sell - p["cost"] - ch, 2)
        self.state["cash"] = round(self.state["cash"] + sell - ch, 2)
        self.state["positions"] = [x for x in self.state["positions"] if x["id"] != p["id"]]
        p.update({"exit": px, "out": self._now().strftime("%H:%M:%S"), "exit_why": why,
                  "charges": ch, "pnl": pnl, "pnl_pct": round(pnl / p["cost"] * 100, 1)})
        p["log"].append(f"{self._now():%H:%M:%S} sold at ₹{px}: {why}")
        self.state["closed"].append(p)
        self._save()
        return p

    def exit(self, pid, why):
        with self.lock:
            p = next((x for x in self.state["positions"] if x["id"] == int(pid)), None)
            if not p:
                raise ValueError("no such open position")
            q = self.quote([p["token"]]).get(p["token"]) or {}
            px = q.get("bid") or q.get("ltp")
            if not px:
                raise ValueError("no live quote")
            p = self._close(p, px, why)
        self._tell_close(p)
        return p

    def modify(self, pid, why, sl=None, target=None, trail=None):
        with self.lock:
            p = next((x for x in self.state["positions"] if x["id"] == int(pid)), None)
            if not p:
                raise ValueError("no such open position")
            if sl is not None:
                p["sl"] = float(sl)
            if target is not None:
                p["target"] = float(target)
            if trail is not None:
                p["trail"] = float(trail) or None
            p["log"].append(f"{self._now():%H:%M:%S} SL ₹{p['sl']} target ₹{p['target']}"
                            f"{' trail ' + str(p['trail']) if p.get('trail') else ''}: {why}")
            self._save()
            return p

    def note(self, text):
        with self.lock:
            self._roll_day()
            self.state["notes"].append({"at": self._now().strftime("%H:%M"), "text": str(text)[:600]})
            self.state["notes"] = self.state["notes"][-60:]
            self._save()

    # ── the broker's watch loop ──
    def run(self):
        threading.Thread(target=self._loop, daemon=True, name="paper").start()

    def _loop(self):
        while True:
            try:
                n = self._now()
                if n.weekday() < 5 and "09:15" <= n.strftime("%H:%M") <= "15:31" and self.state["positions"]:
                    self._check()
            except Exception as e:
                self._warn(f"loop: {e}")
            time.sleep(TICK_S)

    def _check(self):
        toks = [p["token"] for p in self.state["positions"]]
        qs = self.quote(toks)
        done = []
        with self.lock:
            late = self._now().strftime("%H:%M") >= SQUARE_OFF
            for p in list(self.state["positions"]):
                q = qs.get(p["token"])
                if not q:
                    continue
                ltp, bid = q["ltp"], q["bid"] or q["ltp"]
                p["high"] = max(p.get("high") or 0, ltp)
                if p.get("trail") and p["high"] - p["trail"] > p["sl"]:
                    p["sl"] = round(p["high"] - p["trail"], 2)        # trailing stop only moves up
                if late:
                    done.append(self._close(p, bid, "15:20 square-off"))
                elif ltp <= p["sl"]:
                    done.append(self._close(p, bid, f"stop ₹{p['sl']} hit"))
                elif ltp >= p["target"]:
                    done.append(self._close(p, bid, f"target ₹{p['target']} hit"))
        for p in done:
            self._tell_close(p)

    # ── reporting ──
    def _tell(self, msg):
        try:
            if self.slack:
                self.slack(msg)
        except Exception as e:
            self._warn(f"slack: {e}")

    def _tell_close(self, p):
        s = self.summary()
        self._tell(f"🧪 *Paper SELL {p['label']}* at ₹{p['exit']} ({p['exit_why']}) · "
                   f"{'+' if p['pnl'] >= 0 else ''}₹{p['pnl']:,.0f} ({p['pnl_pct']:+.1f}%) after ₹{p['charges']:.0f} costs\n"
                   f"Today: {'+' if s['net'] >= 0 else ''}₹{s['net']:,.0f} on ₹{s['day_start']:,.0f} · since 1 Dec: {'+' if s['total'] >= 0 else ''}₹{s['total']:,.0f}")

    def summary(self):
        st = self.state
        open_val = 0.0
        for p in st["positions"]:
            q = self.quotes.get(p["token"]) or {}
            open_val += (q.get("bid") or q.get("ltp") or p["entry"]) * p["qty"]
        realised = sum(p["pnl"] for p in st["closed"])
        equity = st["cash"] + open_val
        wins = [p for p in st["closed"] if p["pnl"] > 0]
        day_start = st.get("day_start") or START_CASH
        return {"day": st.get("day"), "start": START_CASH, "day_start": round(day_start, 2), "cash": round(st["cash"], 2),
                "open_value": round(open_val, 2), "equity": round(equity, 2),
                "net": round(equity - day_start, 2), "total": round(equity - START_CASH, 2),
                "realised": round(realised, 2),
                "trades": len(st["closed"]), "wins": len(wins),
                "charges": round(sum(p["charges"] for p in st["closed"]), 2)}

    def snapshot(self):
        with self.lock:
            pos = []
            for p in self.state["positions"]:
                q = self.quotes.get(p["token"]) or {}
                ltp = q.get("ltp") or p["entry"]
                pos.append({**{k: v for k, v in p.items() if k != "log"}, "log": p["log"][-6:], "ltp": ltp,
                            "bid": q.get("bid"), "ask": q.get("ask"), "at": q.get("at"),
                            "upnl": round((ltp - p["entry"]) * p["qty"], 2),
                            "upct": round((ltp - p["entry"]) / p["entry"] * 100, 1)})
            return {"summary": self.summary(), "positions": pos, "closed": self.state["closed"],
                    "notes": self.state["notes"][-30:], "history": self.state.get("history", []),
                    "errors": self.errors, "square_off": SQUARE_OFF}
