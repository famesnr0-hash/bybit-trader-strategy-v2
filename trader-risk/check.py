#!/usr/bin/env python3
"""Bybit Futures Risk Gate & Circuit Breaker.

Validates proposed orders against strict risk rules:
  1. Max Capital Risk: Risk per trade <= MAX_CAPITAL_RISK_PERCENT (1-2%).
  2. Initial Margin: Cannot exceed available USDT balance.
  3. Liquidation Buffer: Stop-loss must trigger well before liquidation price.
  4. Max Concurrent Positions: Cannot exceed MAX_OPEN_POSITIONS (default 3).
  5. Duplicate Order Guard: Blocks duplicate positions in the same symbol.
  6. Daily Drawdown Circuit Breaker: Halts new entries if balance drops > 5% today.
"""

import os
import sys
import argparse
import json
import logging
from datetime import datetime, timezone
from dotenv import load_dotenv

logger = logging.getLogger("BybitRiskGate")


class BybitRiskGate:
    """Futures Risk Manager and Circuit Breaker."""

    def __init__(
        self,
        max_risk_pct: float = 2.0,
        daily_drawdown_limit_pct: float = 5.0,
        max_open_positions: int = 3,
        state_dir: str = "trader/state"
    ):
        load_dotenv()
        env_risk = os.getenv("MAX_CAPITAL_RISK_PERCENT")
        env_dd = os.getenv("DAILY_DRAWDOWN_LIMIT_PERCENT")
        env_max_pos = os.getenv("MAX_OPEN_POSITIONS")

        self.max_risk_pct = float(env_risk) if env_risk else max_risk_pct
        self.daily_drawdown_limit_pct = float(env_dd) if env_dd else daily_drawdown_limit_pct
        self.max_open_positions = int(env_max_pos) if env_max_pos else max_open_positions
        self.max_risk_dollars = float(os.getenv("MAX_RISK_DOLLARS", "15.0"))
        self.state_dir = state_dir
        os.makedirs(self.state_dir, exist_ok=True)
        self.state_file = os.path.join(self.state_dir, "risk_state.json")

    def load_risk_state(self) -> dict:
        """Loads persistent risk state (daily start balance, peak equity, date)."""
        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    state = json.load(f)
                if state.get("date") == today_str:
                    return state
            except Exception as e:
                logger.warning(f"Failed to read risk state: {e}")

        # Initialize fresh state for the day
        fresh_state = {
            "date": today_str,
            "daily_start_balance": None,
            "daily_peak_equity": None,
            "circuit_breaker_active": False,
            "trades_today": 0
        }
        self.save_risk_state(fresh_state)
        return fresh_state

    def save_risk_state(self, state: dict):
        """Persists risk state to disk."""
        try:
            with open(self.state_file, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save risk state: {e}")

    def update_balance_tracking(self, current_equity: float, available_balance: float) -> dict:
        """Updates daily start balance, peak equity, and checks circuit breaker."""
        state = self.load_risk_state()
        equity = float(current_equity)

        if state["daily_start_balance"] is None or state["daily_start_balance"] <= 0:
            state["daily_start_balance"] = equity
            state["daily_peak_equity"] = equity

        if equity > (state.get("daily_peak_equity") or 0.0):
            state["daily_peak_equity"] = equity

        # Calculate drawdown from start balance and peak equity
        start_bal = state["daily_start_balance"]
        drawdown_dollars = start_bal - equity
        drawdown_pct = (drawdown_dollars / start_bal) * 100.0 if start_bal > 0 else 0.0

        if drawdown_pct >= self.daily_drawdown_limit_pct:
            state["circuit_breaker_active"] = True
            logger.critical(f"CIRCUIT BREAKER TRIGGERED: Daily drawdown {drawdown_pct:.2f}% exceeds limit {self.daily_drawdown_limit_pct}%!")
        else:
            state["circuit_breaker_active"] = False

        state["current_equity"] = equity
        state["available_balance"] = available_balance
        state["drawdown_pct"] = round(drawdown_pct, 2)
        self.save_risk_state(state)
        return state

    def check_order(
        self,
        order: dict,
        current_equity: float,
        available_balance: float,
        active_positions: list[dict]
    ) -> tuple[bool, list[str]]:
        """Evaluates an order against all risk rules.
        
        Returns:
            (passed, list_of_reasons)
        """
        reasons = []
        state = self.update_balance_tracking(current_equity, available_balance)

        # 1. Circuit Breaker Check
        if state.get("circuit_breaker_active", False):
            reasons.append(f"CIRCUIT BREAKER ACTIVE: Daily loss ({state.get('drawdown_pct')}%) reached {self.daily_drawdown_limit_pct}% threshold.")
            return False, reasons

        symbol = order.get("symbol", "").upper()
        direction = order.get("direction", "LONG").upper()
        notional = float(order.get("notional_value", 0.0))
        initial_margin = float(order.get("initial_margin", 0.0))
        risk_dollars = float(order.get("actual_risk_dollars", 0.0))
        entry_price = float(order.get("entry_price", 0.0))
        stop_loss = float(order.get("stop_loss", 0.0))
        leverage = int(order.get("leverage", 5))

        # 2. Duplicate symbol check
        active_symbols = [p["symbol"].upper() for p in active_positions if float(p.get("size", 0)) > 0]
        if symbol in active_symbols:
            reasons.append(f"DUPLICATE POSITION: Symbol {symbol} already has an active position.")

        # 3. Maximum concurrent positions (reserve 1 slot for mandatory Gold XAUUSDT)
        if len(active_symbols) >= self.max_open_positions:
            reasons.append(f"MAX POSITIONS REACHED: Currently holding {len(active_symbols)}/{self.max_open_positions} positions.")
        elif symbol != "XAUUSDT" and "XAUUSDT" not in active_symbols and self.max_open_positions >= 2 and len(active_symbols) >= (self.max_open_positions - 1):
            reasons.append(f"GOLD SLOT RESERVED: Holding {len(active_symbols)}/{self.max_open_positions} crypto positions; reserving 1 mandatory slot for XAUUSDT.")

        # 3b. Directional Exposure Limit (Prevent holding multiple correlated crypto positions in the same direction)
        if symbol != "XAUUSDT":  # Uncorrelated commodity anchor is exempt
            same_dir_count = sum(
                1 for p in active_positions
                if p.get("symbol") != "XAUUSDT" and float(p.get("size", 0)) > 0 and
                ((direction == "LONG" and p.get("side", "").upper() in ("BUY", "LONG")) or
                 (direction == "SHORT" and p.get("side", "").upper() in ("SELL", "SHORT")))
            )
            if same_dir_count >= 1:
                reasons.append(f"DIRECTIONAL EXPOSURE LIMIT: Already holding an active {direction} crypto position ({same_dir_count}). Skipping correlated risk.")

        # 4. Available margin check
        if initial_margin > available_balance:
            reasons.append(f"INSUFFICIENT MARGIN: Initial margin ${initial_margin:.2f} > available balance ${available_balance:.2f}.")

        # 5. Capital risk check (Strict 15 USDT cap with 15% step quantizing buffer)
        allowed_risk_dollars = min(current_equity * (self.max_risk_pct / 100.0), self.max_risk_dollars)
        if risk_dollars > allowed_risk_dollars * 1.15:  # small 15% tolerance for minimum contract steps
            reasons.append(f"MAX RISK EXCEEDED: Trade risk ${risk_dollars:.2f} exceeds limit (${allowed_risk_dollars:.2f} cap).")

        # 6. Stop loss integrity check
        if direction == "LONG" and stop_loss >= entry_price:
            reasons.append(f"INVALID STOP LOSS: Long stop loss ({stop_loss}) must be below entry ({entry_price}).")
        elif direction == "SHORT" and stop_loss <= entry_price:
            reasons.append(f"INVALID STOP LOSS: Short stop loss ({stop_loss}) must be above entry ({entry_price}).")

        # 7. Liquidation buffer check
        if direction == "LONG":
            liq_est = entry_price * (1.0 - (1.0 / leverage) + 0.005)
            if stop_loss <= liq_est:
                reasons.append(f"LIQUIDATION HAZARD: Long stop loss ({stop_loss}) is at or below estimated liquidation ({liq_est:.2f}).")
        else:
            liq_est = entry_price * (1.0 + (1.0 / leverage) - 0.005)
            if stop_loss >= liq_est:
                reasons.append(f"LIQUIDATION HAZARD: Short stop loss ({stop_loss}) is at or above estimated liquidation ({liq_est:.2f}).")

        passed = len(reasons) == 0
        return passed, reasons


# -------------------------------- CLI Commands --------------------------------

def main():
    parser = argparse.ArgumentParser(description="Bybit Futures Risk Gate CLI")
    parser.add_argument("--orders", default="trader/orders.json", help="Path to orders.json")
    parser.add_argument("--equity", type=float, default=10000.0, help="Current account equity")
    parser.add_argument("--avail", type=float, default=9000.0, help="Available USDT balance")
    parser.add_argument("--write", action="store_true", help="Write verdicts to trader/state/risk.json")

    args = parser.parse_args()

    if not os.path.exists(args.orders):
        print(f"[-] Orders file not found: {args.orders}")
        sys.exit(1)

    with open(args.orders, "r", encoding="utf-8") as f:
        orders = json.load(f)

    gate = BybitRiskGate()
    verdicts = []
    all_passed = True

    for o in orders:
        passed, reasons = gate.check_order(
            order=o,
            current_equity=args.equity,
            available_balance=args.avail,
            active_positions=[]
        )
        if not passed:
            all_passed = False
        verdicts.append({
            "symbol": o.get("symbol"),
            "passed": passed,
            "reasons": reasons if not passed else ["All risk criteria satisfied"]
        })

    print(json.dumps(verdicts, indent=2))

    if args.write:
        out_file = os.path.join("trader", "state", "risk.json")
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(verdicts, f, indent=2)
        print(f"[+] Saved risk verdicts to {out_file}")

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
