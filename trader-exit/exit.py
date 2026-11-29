#!/usr/bin/env python3
"""Exit Planner for Bybit Futures: Calculates Take-Profit (TP) & Stop-Loss (SL).

Supports both LONG and SHORT linear perpetual futures positions:
  - Long:
      Stop Loss   = entry - (atr_multiplier * ATR)  [or recent swing low]
      Take Profit = entry + (risk * rr_ratio)       [e.g., 2R, 1.5R]
  - Short:
      Stop Loss   = entry + (atr_multiplier * ATR)  [or recent swing high]
      Take Profit = entry - (risk * rr_ratio)       [e.g., 2R, 1.5R]

Outputs a validated trade plan with exact price targets, risk-reward ratio,
and points at risk.
"""

import os
import sys
import argparse
import json
import logging
from decimal import Decimal, ROUND_HALF_UP

logger = logging.getLogger("BybitExit")


class BybitExitPlanner:
    """Computes and validates Stop Loss and Take Profit levels for futures trades."""

    def __init__(self, default_rr: float = 2.0, atr_multiplier: float = None, min_rr: float = 1.0):
        self.default_rr = default_rr
        if atr_multiplier is not None:
            self.atr_multiplier = float(atr_multiplier)
        else:
            self.atr_multiplier = float(os.getenv("ATR_MULTIPLIER", "1.5"))
        self.min_rr = min_rr

    def plan_trade(
        self,
        symbol: str,
        direction: str,
        entry_price: float,
        atr: float = None,
        swing_low: float = None,
        swing_high: float = None,
        rr_ratio: float = None,
        custom_stop: float = None,
        custom_target: float = None
    ) -> dict:
        """Generates a complete risk-managed exit plan for Long or Short."""
        symbol = symbol.upper()
        direction = "LONG" if direction.upper() in ("LONG", "BUY") else "SHORT"
        rr = rr_ratio if rr_ratio is not None else self.default_rr

        entry = float(entry_price)
        if entry <= 0:
            raise ValueError(f"Invalid entry price: {entry}")

        # Determine Stop Loss
        if custom_stop is not None and custom_stop > 0:
            sl = float(custom_stop)
        elif atr is not None and atr > 0:
            buffer = float(atr) * self.atr_multiplier
            if direction == "LONG":
                # If swing_low is provided and near, take min of (entry - buffer, swing_low)
                sl = (swing_low - 0.1 * atr) if (swing_low and swing_low < entry and swing_low > entry - 2.5 * atr) else (entry - buffer)
            else:
                sl = (swing_high + 0.1 * atr) if (swing_high and swing_high > entry and swing_high < entry + 2.5 * atr) else (entry + buffer)
        else:
            # Fallback percentage stop (1.5%)
            pct_offset = entry * 0.015
            sl = entry - pct_offset if direction == "LONG" else entry + pct_offset

        # Validate Stop Loss side
        if direction == "LONG" and sl >= entry:
            raise ValueError(f"Long Stop-Loss ({sl}) must be BELOW entry price ({entry})")
        if direction == "SHORT" and sl <= entry:
            raise ValueError(f"Short Stop-Loss ({sl}) must be ABOVE entry price ({entry})")

        risk_per_unit = abs(entry - sl)
        min_risk_distance = entry * 0.001  # At least 0.1% price distance to survive spread
        if risk_per_unit < min_risk_distance:
            risk_per_unit = min_risk_distance
            sl = entry - min_risk_distance if direction == "LONG" else entry + min_risk_distance

        # Determine Take Profit
        if custom_target is not None and custom_target > 0:
            tp = float(custom_target)
        else:
            reward_distance = risk_per_unit * rr
            tp = entry + reward_distance if direction == "LONG" else entry - reward_distance

        # Validate Take Profit side
        if direction == "LONG" and tp <= entry:
            raise ValueError(f"Long Take-Profit ({tp}) must be ABOVE entry price ({entry})")
        if direction == "SHORT" and tp >= entry:
            raise ValueError(f"Short Take-Profit ({tp}) must be BELOW entry price ({entry})")

        reward = abs(tp - entry)
        actual_rr = reward / risk_per_unit if risk_per_unit > 0 else 0.0

        if actual_rr < self.min_rr:
            raise ValueError(f"Reward-to-risk ratio {actual_rr:.2f} is below minimum allowed {self.min_rr:.2f}")

        return {
            "symbol": symbol,
            "direction": direction,
            "entry_price": round(entry, 4),
            "stop_loss": round(sl, 4),
            "take_profit": round(tp, 4),
            "risk_per_unit": round(risk_per_unit, 4),
            "reward_per_unit": round(reward, 4),
            "reward_risk_ratio": round(actual_rr, 2),
            "risk_pct": round((risk_per_unit / entry) * 100, 2),
            "valid": True
        }


# -------------------------------- CLI Commands --------------------------------

def main():
    parser = argparse.ArgumentParser(description="Bybit Futures Exit Planner CLI")
    subparsers = parser.add_subparsers(dest="cmd")

    plan_p = subparsers.add_parser("plan", help="Create an exit plan from entry params or entry.json")
    plan_p.add_argument("--symbol", help="Trading symbol")
    plan_p.add_argument("--direction", choices=["LONG", "SHORT", "long", "short"], default="LONG")
    plan_p.add_argument("--entry", type=float, help="Entry price")
    plan_p.add_argument("--atr", type=float, help="14-period ATR value")
    plan_p.add_argument("--rr", type=float, default=2.0, help="Reward-to-Risk ratio (default 2.0)")
    plan_p.add_argument("--stop", type=float, help="Explicit stop-loss price")
    plan_p.add_argument("--target", type=float, help="Explicit take-profit target price")
    plan_p.add_argument("--write", action="store_true", help="Save plan to trader/plan.json")

    subparsers.add_parser("show", help="Show current trader/plan.json")

    args = parser.parse_args()
    if not args.cmd:
        parser.print_help()
        sys.exit(0)

    planner = BybitExitPlanner()

    if args.cmd == "plan":
        symbol = args.symbol
        direction = args.direction
        entry = args.entry
        atr = args.atr

        # Check if reading from trader/entry.json
        if not symbol or entry is None:
            entry_file = os.path.join("trader", "entry.json")
            if os.path.exists(entry_file):
                with open(entry_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                symbol = symbol or data.get("symbol")
                direction = direction or data.get("direction", "LONG")
                entry = entry if entry is not None else data.get("entry_price")
                atr = atr if atr is not None else data.get("atr")
            else:
                print("[-] Error: Must provide --symbol and --entry, or have an existing trader/entry.json")
                sys.exit(1)

        plan = planner.plan_trade(
            symbol=symbol,
            direction=direction,
            entry_price=entry,
            atr=atr,
            rr_ratio=args.rr,
            custom_stop=args.stop,
            custom_target=args.target
        )
        print(json.dumps(plan, indent=2))

        if args.write:
            os.makedirs("trader", exist_ok=True)
            out_file = os.path.join("trader", "plan.json")
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(plan, f, indent=2)
            print(f"[+] Saved plan to {out_file}")

    elif args.cmd == "show":
        plan_file = os.path.join("trader", "plan.json")
        if os.path.exists(plan_file):
            with open(plan_file, "r", encoding="utf-8") as f:
                print(f.read())
        else:
            print("[-] No trader/plan.json found.")


if __name__ == "__main__":
    main()
