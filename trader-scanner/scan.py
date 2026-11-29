#!/usr/bin/env python3
"""Bybit Derivatives Market Scanner for Crypto & Commodities.

Replaces legacy US equity Nasdaq/Yahoo scanner with Bybit V5 Linear USDT Perpetual
market data and indicators (EMA, RSI, ATR, MACD, Volume Spikes).

Operating Hours:
  - Crypto (BTCUSDT, ETHUSDT, SOLUSDT): 24/7/365
  - Gold (XAUUSDT): 24/5 (Sunday 23:00 UTC - Friday 22:00 UTC)
"""

import os
import sys
import argparse
import json
import logging
from datetime import datetime, timezone
import pandas as pd
import ta
from dotenv import load_dotenv

# Try importing pybit
try:
    from pybit.unified_trading import HTTP
except ImportError:
    HTTP = None

logger = logging.getLogger("BybitScanner")


def is_market_open(symbol: str, dt_utc: datetime = None) -> tuple[bool, str]:
    """Checks whether the market is open for a given symbol.
    
    Crypto trades 24/7.
    Gold (XAUUSDT) trades 24/5 (closed Friday ~22:00 UTC to Sunday ~23:00 UTC).
    """
    symbol = symbol.upper()
    if not dt_utc:
        dt_utc = datetime.now(timezone.utc)

    if symbol != "XAUUSDT":
        return True, "Crypto 24/7 market open"

    weekday = dt_utc.weekday()  # Monday=0, Sunday=6
    hour = dt_utc.hour

    # Friday after 22:00 UTC
    if weekday == 4 and hour >= 22:
        return False, "Gold closed for weekend (Friday post-close)"
    # Saturday all day
    if weekday == 5:
        return False, "Gold closed for weekend (Saturday)"
    # Sunday before 23:00 UTC
    if weekday == 6 and hour < 23:
        return False, "Gold closed for weekend (Sunday pre-open)"

    return True, "Gold commodity market open"


class BybitScanner:
    """Scans Bybit Linear USDT Perpetuals for Long and Short trade setups."""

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

    def get_dynamic_universe(self, min_turnover_usd: float = 20_000_000, max_symbols: int = 15) -> list[str]:
        """Dynamically scans Bybit Linear tickers and selects top liquid candidates.
        
        Filters:
          1. Category: linear (USDT perpetuals)
          2. Turnover: >= $20,000,000 USD (24h)
          3. Blacklist: Excludes banned symbols (1000PEPEUSDT, PEPEUSDT, etc.)
          4. Anchors: Ensures XAUUSDT (Gold) and major liquid pairs are prioritized.
        """
        banned = {"1000PEPEUSDT", "PEPEUSDT"}
        try:
            tickers = self.session.get_tickers(category="linear")
            t_list = tickers.get("result", {}).get("list", [])
            
            candidates = []
            for t in t_list:
                sym = t.get("symbol", "").upper()
                if not sym.endswith("USDT") or sym in banned:
                    continue
                turnover = float(t.get("turnover24h", 0))
                if turnover >= min_turnover_usd or sym == "XAUUSDT":
                    candidates.append({
                        "symbol": sym,
                        "turnover": turnover,
                        "price24hPcnt": float(t.get("price24hPcnt", 0))
                    })
            
            # Sort by 24h turnover descending
            candidates.sort(key=lambda x: x["turnover"], reverse=True)
            top = [c["symbol"] for c in candidates[:max_symbols]]
            
            # Ensure Gold is included for commodity diversification
            if "XAUUSDT" not in top and any(c["symbol"] == "XAUUSDT" for c in candidates):
                top.append("XAUUSDT")
            
            # Prioritize major liquid crypto anchors if qualified
            for anchor in ["BTCUSDT", "ETHUSDT", "SOLUSDT"]:
                if anchor not in top and any(c["symbol"] == anchor for c in candidates):
                    top.insert(0, anchor)
                    
            return top[:max_symbols]
        except Exception:
            # Safe fallback if network or API error occurs
            return ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XAUUSDT"]

    def fetch_ohlcv(self, symbol: str, interval: str = "15", limit: int = 100) -> pd.DataFrame:
        """Fetches OHLCV candles from Bybit v5 public REST endpoint."""
        resp = self.session.get_kline(
            category="linear",
            symbol=symbol.upper(),
            interval=str(interval),
            limit=limit
        )

        if resp.get("retCode") != 0 or not resp.get("result", {}).get("list"):
            raise RuntimeError(f"Failed to fetch kline for {symbol}: {resp.get('retMsg')}")

        candles = resp["result"]["list"]
        df = pd.DataFrame(candles, columns=["start", "open", "high", "low", "close", "volume", "turnover"])
        # Bybit returns newest first -> reverse to chronological order
        df = df.iloc[::-1].reset_index(drop=True)

        for col in ["open", "high", "low", "close", "volume", "turnover"]:
            df[col] = df[col].astype(float)

        df["start"] = pd.to_numeric(df["start"])
        df["datetime"] = pd.to_datetime(df["start"], unit="ms", utc=True)
        return df

    def compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Computes technical indicators using pandas & ta."""
        df = df.copy()

        # Moving Averages
        df["ema20"] = ta.trend.EMAIndicator(df["close"], window=20).ema_indicator()
        df["ema50"] = ta.trend.EMAIndicator(df["close"], window=50).ema_indicator()
        if len(df) >= 200:
            df["ema200"] = ta.trend.EMAIndicator(df["close"], window=200).ema_indicator()
        else:
            df["ema200"] = ta.trend.EMAIndicator(df["close"], window=len(df)).ema_indicator()

        # Oscillators
        df["rsi14"] = ta.momentum.RSIIndicator(df["close"], window=14).rsi()
        macd = ta.trend.MACD(df["close"])
        df["macd"] = macd.macd()
        df["macd_signal"] = macd.macd_signal()
        df["macd_diff"] = macd.macd_diff()

        # Volatility
        df["atr14"] = ta.volatility.AverageTrueRange(df["high"], df["low"], df["close"], window=14).average_true_range()

        # Levels & Volume
        df["high20"] = df["high"].rolling(window=20).max()
        df["low20"] = df["low"].rolling(window=20).min()
        df["vol_ma20"] = df["volume"].rolling(window=20).mean()

        return df

    def detect_setups(self, df: pd.DataFrame, symbol: str) -> list[dict]:
        """Detects Long and Short trade setups on the latest completed bars."""
        if len(df) < 25:
            return []

        # We inspect the last completed candle (df.iloc[-2]) and current candle (df.iloc[-1])
        c = df.iloc[-1]
        p = df.iloc[-2]
        pp = df.iloc[-3] if len(df) >= 3 else p

        setups = []

        # 1. EMA Golden / Death Cross
        if p["ema20"] <= p["ema50"] and c["ema20"] > c["ema50"] and c["rsi14"] > 50:
            setups.append({
                "symbol": symbol,
                "direction": "LONG",
                "setup": "ema_golden_cross",
                "reason": f"EMA20 crossed above EMA50 with RSI {c['rsi14']:.1f}",
                "price": c["close"],
                "atr": c["atr14"]
            })
        elif p["ema20"] >= p["ema50"] and c["ema20"] < c["ema50"] and c["rsi14"] < 50:
            setups.append({
                "symbol": symbol,
                "direction": "SHORT",
                "setup": "ema_death_cross",
                "reason": f"EMA20 crossed below EMA50 with RSI {c['rsi14']:.1f}",
                "price": c["close"],
                "atr": c["atr14"]
            })

        # 2. 20-Period Breakout / Breakdown with Volume Confirmation
        vol_surge = c["volume"] > 1.2 * c["vol_ma20"] if c["vol_ma20"] > 0 else True
        if c["close"] > p["high20"] and vol_surge:
            setups.append({
                "symbol": symbol,
                "direction": "LONG",
                "setup": "bull_breakout_20",
                "reason": f"Closed above 20-period high {p['high20']:.2f} with volume surge",
                "price": c["close"],
                "atr": c["atr14"]
            })
        elif c["close"] < p["low20"] and vol_surge:
            setups.append({
                "symbol": symbol,
                "direction": "SHORT",
                "setup": "bear_breakdown_20",
                "reason": f"Closed below 20-period low {p['low20']:.2f} with volume surge",
                "price": c["close"],
                "atr": c["atr14"]
            })

        # 3. RSI Oversold Recovery (Long) / Overbought Rejection (Short)
        if (pp["rsi14"] < 32 or p["rsi14"] < 32) and c["rsi14"] >= 35 and c["close"] > c["open"]:
            setups.append({
                "symbol": symbol,
                "direction": "LONG",
                "setup": "rsi_oversold_recovery",
                "reason": f"RSI recovered from oversold to {c['rsi14']:.1f} on bullish candle",
                "price": c["close"],
                "atr": c["atr14"]
            })
        elif (pp["rsi14"] > 68 or p["rsi14"] > 68) and c["rsi14"] <= 65 and c["close"] < c["open"]:
            setups.append({
                "symbol": symbol,
                "direction": "SHORT",
                "setup": "rsi_overbought_rejection",
                "reason": f"RSI rejected from overbought to {c['rsi14']:.1f} on bearish candle",
                "price": c["close"],
                "atr": c["atr14"]
            })

        # 4. Trend Continuation Pullback
        # Long: Strong uptrend (EMA20 > EMA50 > EMA200), price pulling back near EMA20/50 and bouncing
        if c["ema20"] > c["ema50"] and c["close"] > c["ema50"] and p["low"] <= p["ema20"] and c["close"] > p["high"] and c["rsi14"] > 52:
            setups.append({
                "symbol": symbol,
                "direction": "LONG",
                "setup": "trend_pullback_long",
                "reason": "Bullish trend pullback bounce at EMA20",
                "price": c["close"],
                "atr": c["atr14"]
            })
        elif c["ema20"] < c["ema50"] and c["close"] < c["ema50"] and p["high"] >= p["ema20"] and c["close"] < p["low"] and c["rsi14"] < 48:
            setups.append({
                "symbol": symbol,
                "direction": "SHORT",
                "setup": "trend_pullback_short",
                "reason": "Bearish trend pullback rejection at EMA20",
                "price": c["close"],
                "atr": c["atr14"]
            })

        return setups

    def scan_symbol(self, symbol: str, interval: str = "15") -> dict:
        """Scans a single symbol for market status, metrics, and setups."""
        symbol = symbol.upper()
        open_status, reason = is_market_open(symbol)
        if not open_status:
            return {
                "symbol": symbol,
                "market_open": False,
                "reason": reason,
                "setups": []
            }

        try:
            df = self.fetch_ohlcv(symbol, interval=interval, limit=100)
            df = self.compute_indicators(df)
            last = df.iloc[-1]
            setups = self.detect_setups(df, symbol)

            return {
                "symbol": symbol,
                "market_open": True,
                "interval": interval,
                "timestamp": str(last["datetime"]),
                "last_price": float(last["close"]),
                "ema20": float(last["ema20"]),
                "ema50": float(last["ema50"]),
                "rsi14": float(last["rsi14"]),
                "atr14": float(last["atr14"]),
                "volume": float(last["volume"]),
                "setups": setups
            }
        except Exception as e:
            logger.error(f"Error scanning symbol {symbol}: {e}")
            return {
                "symbol": symbol,
                "market_open": True,
                "error": str(e),
                "setups": []
            }

    def scan_all(self, symbols: list[str], interval: str = "15") -> list[dict]:
        """Scans a list of symbols and returns consolidated results."""
        results = []
        for s in symbols:
            res = self.scan_symbol(s.strip(), interval=interval)
            results.append(res)
        return results


# -------------------------------- CLI Commands --------------------------------

def main():
    parser = argparse.ArgumentParser(description="Bybit Futures Market Scanner for Crypto & Gold")
    parser.add_argument("--symbols", default="BTCUSDT,ETHUSDT,XAUUSDT", help="Comma-separated symbols")
    parser.add_argument("--timeframe", default="15", help="Candle timeframe in minutes (5, 15, 60)")
    parser.add_argument("--write", action="store_true", help="Write findings to trader/watchlist.json")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    args = parser.parse_args()

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    scanner = BybitScanner()

    print(f"[*] Scanning Bybit Futures ({', '.join(symbols)}) on {args.timeframe}m timeframe...")
    results = scanner.scan_all(symbols, interval=args.timeframe)

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print("-" * 75)
        print(f"{'SYMBOL':<10} | {'PRICE':<10} | {'RSI':<6} | {'EMA20':<10} | {'ATR':<8} | {'SETUPS FOUND'}")
        print("-" * 75)
        for r in results:
            if not r.get("market_open", True):
                print(f"{r['symbol']:<10} | CLOSED ({r.get('reason')})")
                continue
            if "error" in r:
                print(f"{r['symbol']:<10} | ERROR: {r['error']}")
                continue

            setups_str = ", ".join([f"{s['direction']}:{s['setup']}" for s in r.get("setups", [])]) or "None"
            print(f"{r['symbol']:<10} | {r['last_price']:<10.2f} | {r['rsi14']:<6.1f} | {r['ema20']:<10.2f} | {r['atr14']:<8.2f} | {setups_str}")
        print("-" * 75)

    if args.write:
        os.makedirs("trader", exist_ok=True)
        out_path = os.path.join("trader", "watchlist.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"[+] Saved results to {out_path}")


if __name__ == "__main__":
    main()
