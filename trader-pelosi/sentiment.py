#!/usr/bin/env python3
"""Bybit Sentiment Tracker: Funding Rates & Open Interest (OI) Monitor.

Repurposes trader-pelosi into a crypto futures sentiment analyzer:
  - Funding Rate: Detects overleveraged longs (> +0.03%) vs overleveraged shorts (< -0.03%).
  - Open Interest (OI): Tracks capital flow (new long accumulation vs short covering vs liquidations).
  - Sentiment Score: -100 (extreme fear/bearish) to +100 (extreme greed/bullish).
"""

import os
import sys
import argparse
import json
import logging
from datetime import datetime, timezone
from dotenv import load_dotenv

# Try importing pybit
try:
    from pybit.unified_trading import HTTP
except ImportError:
    HTTP = None

logger = logging.getLogger("BybitSentiment")


class BybitSentimentTracker:
    """Monitors Bybit Futures funding rates and open interest changes."""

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

    def get_funding_rate(self, symbol: str) -> dict:
        """Fetches the latest funding rate and recent history."""
        symbol = symbol.upper()
        try:
            resp = self.session.get_funding_rate_history(category="linear", symbol=symbol, limit=5)
            if resp.get("retCode") == 0 and resp["result"]["list"]:
                rates = resp["result"]["list"]
                current_rate = float(rates[0]["fundingRate"])
                annual_rate = current_rate * 3 * 365 * 100  # 3 intervals of 8h per day

                bias = "NEUTRAL"
                if current_rate > 0.0003:  # > +0.03%
                    bias = "OVERHEATED_LONG"
                elif current_rate > 0.0001:  # > +0.01%
                    bias = "BULLISH_BIAS"
                elif current_rate < -0.0003:  # < -0.03%
                    bias = "OVERHEATED_SHORT"
                elif current_rate < -0.0001:  # < -0.01%
                    bias = "BEARISH_BIAS"

                return {
                    "symbol": symbol,
                    "funding_rate": current_rate,
                    "funding_rate_pct": round(current_rate * 100, 4),
                    "annualized_rate_pct": round(annual_rate, 2),
                    "funding_bias": bias,
                    "timestamp": rates[0].get("fundingRateTimestamp")
                }
            return {"symbol": symbol, "funding_rate": 0.0, "funding_bias": "NEUTRAL"}
        except Exception as e:
            logger.error(f"Error fetching funding rate for {symbol}: {e}")
            return {"symbol": symbol, "error": str(e), "funding_bias": "NEUTRAL"}

    def get_open_interest(self, symbol: str) -> dict:
        """Fetches recent open interest data and calculates trend."""
        symbol = symbol.upper()
        try:
            resp = self.session.get_open_interest(
                category="linear",
                symbol=symbol,
                intervalTime="15min",
                limit=10
            )
            if resp.get("retCode") == 0 and resp["result"]["list"]:
                oi_list = resp["result"]["list"]
                latest_oi = float(oi_list[0]["openInterest"])
                prev_oi = float(oi_list[-1]["openInterest"])
                delta_oi = latest_oi - prev_oi
                pct_change = (delta_oi / prev_oi) * 100 if prev_oi > 0 else 0.0

                trend = "STABLE"
                if pct_change > 1.5:
                    trend = "RISING"
                elif pct_change < -1.5:
                    trend = "FALLING"

                return {
                    "symbol": symbol,
                    "open_interest": round(latest_oi, 2),
                    "oi_change_pct": round(pct_change, 2),
                    "oi_trend": trend
                }
            return {"symbol": symbol, "open_interest": 0.0, "oi_trend": "STABLE"}
        except Exception as e:
            logger.error(f"Error fetching open interest for {symbol}: {e}")
            return {"symbol": symbol, "error": str(e), "oi_trend": "STABLE"}

    def analyze_sentiment(self, symbol: str) -> dict:
        """Combines Funding Rate and Open Interest into an aggregated sentiment score."""
        funding = self.get_funding_rate(symbol)
        oi = self.get_open_interest(symbol)

        score = 0
        fr_bias = funding.get("funding_bias", "NEUTRAL")
        oi_trend = oi.get("oi_trend", "STABLE")

        # Score components
        if fr_bias == "BULLISH_BIAS":
            score += 25
        elif fr_bias == "OVERHEATED_LONG":
            score -= 30  # Danger: high liquidation risk
        elif fr_bias == "BEARISH_BIAS":
            score -= 25
        elif fr_bias == "OVERHEATED_SHORT":
            score += 30  # High short squeeze potential

        if oi_trend == "RISING":
            if score >= 0:
                score += 25  # Inflow confirms bullish trend
            else:
                score -= 25  # Inflow confirms bearish trend
        elif oi_trend == "FALLING":
            # De-leveraging
            score = int(score * 0.5)

        sentiment_label = "NEUTRAL"
        if score >= 35:
            sentiment_label = "BULLISH"
        elif score <= -35:
            sentiment_label = "BEARISH"
        elif fr_bias == "OVERHEATED_LONG":
            sentiment_label = "LONG_SQUEEZE_RISK"
        elif fr_bias == "OVERHEATED_SHORT":
            sentiment_label = "SHORT_SQUEEZE_RISK"

        return {
            "symbol": symbol,
            "sentiment": sentiment_label,
            "sentiment_score": score,
            "funding": funding,
            "open_interest": oi,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }


# -------------------------------- CLI Commands --------------------------------

def main():
    parser = argparse.ArgumentParser(description="Bybit Sentiment Tracker (Funding Rates & Open Interest)")
    parser.add_argument("--symbols", default="BTCUSDT,ETHUSDT", help="Comma-separated symbols")
    parser.add_argument("--write", action="store_true", help="Save to trader/state/sentiment.json")
    args = parser.parse_args()

    tracker = BybitSentimentTracker()
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]

    results = {}
    for s in symbols:
        results[s] = tracker.analyze_sentiment(s)

    print(json.dumps(results, indent=2))

    if args.write:
        os.makedirs("trader/state", exist_ok=True)
        out_file = os.path.join("trader", "state", "sentiment.json")
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"[+] Saved sentiment data to {out_file}")


if __name__ == "__main__":
    main()
