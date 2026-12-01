#!/usr/bin/env python3
"""Bybit Futures Entry Timing & Signal Generator.

Evaluates bar-by-bar price action and indicator conditions to trigger LONG or SHORT entries:
  - Long:
      1. EMA 20/50 Golden Cross with RSI confirmation (>50).
      2. RSI Oversold Recovery: RSI crossing back above 35 from extreme oversold (<30).
      3. Trend Continuation Long: Bullish trend pullback bounce at EMA 20 with green bar.
      4. Breakout: Clean close above 20-period swing high with volume.
  - Short:
      1. EMA 20/50 Death Cross with RSI confirmation (<50).
      2. RSI Overbought Rejection: RSI crossing back below 65 from extreme overbought (>70).
      3. Trend Continuation Short: Bearish trend pullback rejection at EMA 20 with red bar.
      4. Breakdown: Clean close below 20-period swing low with volume.
"""

import os
import sys
import argparse
import json
import logging
from datetime import datetime, timezone
import pandas as pd
import numpy as np
from dotenv import load_dotenv

try:
    import ta
except ImportError:
    ta = None

# Try importing pybit
try:
    from pybit.unified_trading import HTTP
except ImportError:
    HTTP = None

logger = logging.getLogger("BybitEntry")


class BybitEntryDetector:
    """Evaluates candlestick data from Bybit and triggers Long or Short trade entries."""

    def __init__(self, testnet=True, demo=False):
        load_dotenv()
        testnet_env = os.getenv("BYBIT_TESTNET", "True").strip().lower() in ("true", "1", "yes")
        demo_env = os.getenv("BYBIT_DEMO", "False").strip().lower() in ("true", "1", "yes")

        self.testnet = testnet if testnet is not None else testnet_env
        self.demo = demo if demo is not None else demo_env
        if self.demo:
            self.testnet = False

        if HTTP is None:
            raise RuntimeError("pybit is not installed. Run 'pip install pybit'")

        self.session = HTTP(testnet=self.testnet, demo=self.demo)

    def fetch_df(self, symbol: str, interval: str = "15", limit: int = 100) -> pd.DataFrame:
        """Fetches and processes OHLCV data."""
        resp = self.session.get_kline(
            category="linear",
            symbol=symbol.upper(),
            interval=str(interval),
            limit=limit
        )
        if resp.get("retCode") != 0 or not resp.get("result", {}).get("list"):
            raise RuntimeError(f"Kline fetch failed for {symbol}: {resp.get('retMsg')}")

        candles = resp["result"]["list"]
        df = pd.DataFrame(candles, columns=["start", "open", "high", "low", "close", "volume", "turnover"])
        df = df.iloc[::-1].reset_index(drop=True)

        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)

        df["start"] = pd.to_numeric(df["start"])
        df["datetime"] = pd.to_datetime(df["start"], unit="ms", utc=True)

        # Technical Indicators (with pure pandas/numpy fallback)
        if ta is not None:
            df["ema20"] = ta.trend.EMAIndicator(df["close"], window=20).ema_indicator()
            df["ema50"] = ta.trend.EMAIndicator(df["close"], window=50).ema_indicator()
            df["rsi14"] = ta.momentum.RSIIndicator(df["close"], window=14).rsi()
            df["atr14"] = ta.volatility.AverageTrueRange(df["high"], df["low"], df["close"], window=14).average_true_range()
            try:
                df["adx14"] = ta.trend.ADXIndicator(high=df["high"], low=df["low"], close=df["close"], window=14).adx()
            except Exception:
                df["adx14"] = 25.0
        else:
            df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
            df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
            delta = df["close"].diff()
            gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
            loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
            df["rsi14"] = 100 - (100 / (1 + (gain / (loss + 1e-9))))
            tr = pd.concat([df["high"] - df["low"], (df["high"] - df["close"].shift(1)).abs(), (df["low"] - df["close"].shift(1)).abs()], axis=1).max(axis=1)
            df["atr14"] = tr.rolling(window=14).mean()

            # Pure Wilder's ADX14 calculation
            up = df["high"] - df["high"].shift(1)
            dn = df["low"].shift(1) - df["low"]
            pos_dm = np.where((up > dn) & (up > 0), up, 0.0)
            neg_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
            tr_s = tr.ewm(alpha=1/14, adjust=False).mean()
            pos_di = 100.0 * (pd.Series(pos_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / (tr_s + 1e-9))
            neg_di = 100.0 * (pd.Series(neg_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / (tr_s + 1e-9))
            dx = 100.0 * ((pos_di - neg_di).abs() / (pos_di + neg_di + 1e-9))
            df["adx14"] = dx.ewm(alpha=1/14, adjust=False).mean()

        df["high20"] = df["high"].rolling(window=20).max()
        df["low20"] = df["low"].rolling(window=20).min()
        df["vol_ma20"] = df["volume"].rolling(window=20).mean()

        return df

    def evaluate_entry(self, symbol: str, interval: str = "15", target_direction: str = None) -> dict:
        """Evaluates latest closed bar for LONG or SHORT entry signals.
        
        Args:
            symbol: e.g. BTCUSDT, XAUUSDT.
            interval: Timeframe (5, 15, 60).
            target_direction: Optional filter ('LONG' or 'SHORT').
        """
        symbol = symbol.upper()
        df = self.fetch_df(symbol, interval=interval, limit=100)
        if len(df) < 25:
            return {"triggered": False, "symbol": symbol, "status": "insufficient_data"}

        # Strict Closed-Candle Guard:
        # Never evaluate forming/incomplete bars (iloc[-1]) which causes intra-candle fakeout traps.
        # c = latest FULLY CLOSED bar (iloc[-2])
        # p = prior closed bar (iloc[-3])
        # pp = second prior closed bar (iloc[-4])
        # live_price = current live tick price used for order execution (iloc[-1]["close"])
        c = df.iloc[-2]
        p = df.iloc[-3]
        pp = df.iloc[-4] if len(df) >= 4 else p

        closed_candle_time = c["datetime"]
        closed_candle_start = int(c["start"])
        live_price = float(df.iloc[-1]["close"])
        current_price = live_price
        atr = float(c["atr14"]) if not pd.isna(c["atr14"]) else 0.0
        adx = float(c.get("adx14", 25.0)) if not pd.isna(c.get("adx14")) else 25.0
        ema_spread_pct = abs(float(c["ema20"]) - float(c["ema50"])) / float(c["ema50"]) * 100.0 if float(c["ema50"]) > 0 else 1.0

        # ----------------------------------------------------
        # V2 QUANT GUARD: Flat Market & Dead Chop Filter
        # (Calibrated separately for Gold XAUUSDT commodity vs Crypto)
        # ----------------------------------------------------
        is_gold = (symbol == "XAUUSDT")
        min_adx = 15.0 if is_gold else 20.0
        min_ema_spread = 0.03 if is_gold else 0.12
        breakout_min_adx = 20.0 if is_gold else 25.0

        # Rule 1: If ADX < min_adx, trend momentum is absent (Dead Horizontal Chop).
        if adx < min_adx:
            return {
                "triggered": False,
                "symbol": symbol,
                "status": "chop_filter_halted",
                "price": current_price,
                "rsi": float(c["rsi14"]),
                "adx": adx,
                "reason": f"Flat Market Guard: ADX ({adx:.1f}) < {min_adx:.1f} indicates dead sideways chop. Trading halted.",
                "candle_time": str(closed_candle_time),
                "candle_start": closed_candle_start,
            }

        # Rule 2: If EMA20 and EMA50 are intertwined (< min_ema_spread), moving averages are flat.
        if ema_spread_pct < min_ema_spread:
            return {
                "triggered": False,
                "symbol": symbol,
                "status": "ema_flat_halted",
                "price": current_price,
                "rsi": float(c["rsi14"]),
                "adx": adx,
                "reason": f"Flat Market Guard: EMA spread ({ema_spread_pct:.2f}%) < {min_ema_spread:.2f}%. Market moving horizontally.",
                "candle_time": str(closed_candle_time),
                "candle_start": closed_candle_start,
            }

        signals = []

        # ---------------- Check LONG setups ----------------
        if target_direction is None or target_direction.upper() == "LONG":
            # 1. EMA Golden Cross
            if p["ema20"] <= p["ema50"] and c["ema20"] > c["ema50"] and c["rsi14"] > 50:
                signals.append({
                    "direction": "LONG",
                    "setup": "ema_golden_cross",
                    "reason": f"EMA20 ({c['ema20']:.2f}) crossed above EMA50 ({c['ema50']:.2f}) with RSI {c['rsi14']:.1f}",
                    "confidence": 0.85
                })

            # 2. RSI Oversold Recovery (Strict Trend Guard: Only allow in uptrends)
            if (pp["rsi14"] < 32 or p["rsi14"] < 32) and c["rsi14"] >= 35 and c["close"] > c["open"]:
                if c["ema20"] > c["ema50"] and c["close"] > c["ema20"]:
                    signals.append({
                        "direction": "LONG",
                        "setup": "rsi_oversold_recovery",
                        "reason": f"RSI rebounded to {c['rsi14']:.1f} above EMA20 ({c['ema20']:.2f}) in uptrend",
                        "confidence": 0.80
                    })

            # 3. 20-Period Breakout (Trend-Aligned Only - Banned in Weak Trends to Avoid Traps)
            vol_ok = c["volume"] > 1.1 * c["vol_ma20"] if c["vol_ma20"] > 0 else True
            if c["close"] > p["high20"] and vol_ok and c["ema20"] > c["ema50"] and adx >= breakout_min_adx:
                signals.append({
                    "direction": "LONG",
                    "setup": "bull_breakout_20",
                    "reason": f"Price closed above 20-bar high {p['high20']:.2f} with strong ADX {adx:.1f}",
                    "confidence": 0.75
                })

            # 4. Trend Pullback Long
            if c["ema20"] > c["ema50"] and p["low"] <= p["ema20"] and c["close"] > p["high"] and c["rsi14"] > 52:
                signals.append({
                    "direction": "LONG",
                    "setup": "trend_pullback_long",
                    "reason": f"Bounce off EMA20 ({c['ema20']:.2f}) in established uptrend",
                    "confidence": 0.80
                })

        # ---------------- Check SHORT setups ----------------
        if target_direction is None or target_direction.upper() == "SHORT":
            # 1. EMA Death Cross
            if p["ema20"] >= p["ema50"] and c["ema20"] < c["ema50"] and c["rsi14"] < 50:
                signals.append({
                    "direction": "SHORT",
                    "setup": "ema_death_cross",
                    "reason": f"EMA20 ({c['ema20']:.2f}) crossed below EMA50 ({c['ema50']:.2f}) with RSI {c['rsi14']:.1f}",
                    "confidence": 0.85
                })

            # 2. RSI Overbought Rejection (Strict Trend Guard: Only allow in downtrends)
            if (pp["rsi14"] > 68 or p["rsi14"] > 68) and c["rsi14"] <= 65 and c["close"] < c["open"]:
                if c["ema20"] < c["ema50"] and c["close"] < c["ema20"]:
                    signals.append({
                        "direction": "SHORT",
                        "setup": "rsi_overbought_rejection",
                        "reason": f"RSI rejected down to {c['rsi14']:.1f} below EMA20 ({c['ema20']:.2f}) in downtrend",
                        "confidence": 0.80
                    })

            # 3. 20-Period Breakdown (Trend-Aligned Only - Banned in Weak Trends to Avoid Traps)
            vol_ok = c["volume"] > 1.1 * c["vol_ma20"] if c["vol_ma20"] > 0 else True
            if c["close"] < p["low20"] and vol_ok and c["ema20"] < c["ema50"] and adx >= breakout_min_adx:
                signals.append({
                    "direction": "SHORT",
                    "setup": "bear_breakdown_20",
                    "reason": f"Price closed below 20-bar low {p['low20']:.2f} with strong ADX {adx:.1f}",
                    "confidence": 0.75
                })

            # 4. Trend Pullback Short
            if c["ema20"] < c["ema50"] and p["high"] >= p["ema20"] and c["close"] < p["low"] and c["rsi14"] < 48:
                signals.append({
                    "direction": "SHORT",
                    "setup": "trend_pullback_short",
                    "reason": f"Rejection off EMA20 ({c['ema20']:.2f}) in established downtrend",
                    "confidence": 0.80
                })

        if not signals:
            return {
                "triggered": False,
                "symbol": symbol,
                "status": "waiting",
                "price": current_price,
                "rsi": float(c["rsi14"]),
                "atr": atr,
                "ema20": float(c["ema20"]),
                "ema50": float(c["ema50"]),
                "candle_time": str(closed_candle_time),
                "candle_start": closed_candle_start,
            }

        # Pick signal with highest confidence
        best = max(signals, key=lambda s: s["confidence"])

        # Recent swing points for stop loss anchoring
        swing_low = float(df["low"].tail(10).min())
        swing_high = float(df["high"].tail(10).max())

        return {
            "triggered": True,
            "symbol": symbol,
            "status": "triggered",
            "direction": best["direction"],
            "setup": best["setup"],
            "reason": f"{best['reason']} [Confirmed Closed Candle @ {closed_candle_time}]",
            "confidence": best["confidence"],
            "entry_price": current_price,
            "atr": atr,
            "swing_low": swing_low,
            "swing_high": swing_high,
            "timeframe": interval,
            "timestamp": str(closed_candle_time),
            "candle_start": closed_candle_start,
        }


# -------------------------------- CLI Commands --------------------------------

def main():
    parser = argparse.ArgumentParser(description="Bybit Futures Entry Detector")
    subparsers = parser.add_subparsers(dest="cmd")

    check_p = subparsers.add_parser("check", help="Check entry signal for a symbol")
    check_p.add_argument("symbol", help="Symbol (BTCUSDT, ETHUSDT, XAUUSDT)")
    check_p.add_argument("--timeframe", default="15", help="Timeframe (5, 15, 60)")
    check_p.add_argument("--direction", choices=["LONG", "SHORT", "long", "short"], default=None)
    check_p.add_argument("--write", action="store_true", help="Write to trader/entry.json")

    args = parser.parse_args()
    if not args.cmd:
        parser.print_help()
        sys.exit(0)

    detector = BybitEntryDetector()
    res = detector.evaluate_entry(args.symbol, interval=args.timeframe, target_direction=args.direction)

    print(json.dumps(res, indent=2))

    if args.write and res.get("triggered"):
        os.makedirs("trader", exist_ok=True)
        out_path = os.path.join("trader", "entry.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"[+] Saved entry trigger to {out_path}")


if __name__ == "__main__":
    main()
