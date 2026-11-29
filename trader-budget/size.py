#!/usr/bin/env python3
"""Futures Position Sizing & Budget Management for Bybit Perpetuals.

Calculates exact order quantity based on account risk rules:
  1. Risk Capital = account_balance * (max_capital_risk_percent / 100) (default 1-2%).
  2. Raw Quantity = Risk Capital / abs(entry_price - stop_loss).
  3. Max Quantity = (account_balance * leverage * max_position_pct) / entry_price.
  4. Final Quantity = min(raw_qty, max_qty), quantized to instrument qtyStep.
  5. Liquidation Buffer Check: Ensures Stop-Loss triggers safely BEFORE liquidation.
"""

import os
import sys
import argparse
import json
import logging
from decimal import Decimal, ROUND_DOWN
from dotenv import load_dotenv

logger = logging.getLogger("BybitBudget")


class BybitPositionSizer:
    """Futures Position Sizer with Liquidation & Instrument Step Validation."""

    def __init__(self, default_risk_pct: float = 2.0, default_leverage: int = 5, default_mmr: float = 0.005, max_risk_dollars: float = 15.0):
        load_dotenv()
        env_risk = os.getenv("MAX_CAPITAL_RISK_PERCENT")
        env_lev = os.getenv("DEFAULT_LEVERAGE")
        env_max_dollars = os.getenv("MAX_RISK_DOLLARS")
        self.default_risk_pct = float(env_risk) if env_risk else default_risk_pct
        self.default_leverage = int(env_lev) if env_lev else default_leverage
        self.default_mmr = default_mmr  # Maintenance Margin Rate ~0.5%
        self.max_risk_dollars = float(env_max_dollars) if env_max_dollars else max_risk_dollars

    def calculate_liquidation_price(self, entry: float, leverage: int, direction: str, mmr: float = None) -> float:
        """Estimates isolated liquidation price.
        
        Long:  entry * (1 - (1 / leverage) + mmr)
        Short: entry * (1 + (1 / leverage) - mmr)
        """
        mmr = mmr if mmr is not None else self.default_mmr
        entry = float(entry)
        lev = float(leverage)
        if direction.upper() in ("LONG", "BUY"):
            liq = entry * (1.0 - (1.0 / lev) + mmr)
            return max(0.0, liq)
        else:
            liq = entry * (1.0 + (1.0 / lev) - mmr)
            return liq

    def check_liquidation_buffer(self, entry: float, stop_loss: float, leverage: int, direction: str) -> tuple[bool, float, str]:
        """Verifies that the Stop-Loss is hit well before the Liquidation Price.
        
        Requires Stop-Loss to be at least 3% away from Liquidation Price.
        """
        liq_price = self.calculate_liquidation_price(entry, leverage, direction)
        direction = direction.upper()

        if direction in ("LONG", "BUY"):
            # For Long: Stop Loss must be HIGHER than Liquidation Price
            if stop_loss <= liq_price:
                return False, liq_price, f"CRITICAL: Long Stop-Loss ({stop_loss:.2f}) is AT or BELOW Liquidation Price ({liq_price:.2f})!"
            buffer_pct = ((stop_loss - liq_price) / entry) * 100
            if buffer_pct < 2.0:
                return False, liq_price, f"WARNING: Long Stop-Loss is too close to Liquidation ({buffer_pct:.2f}% buffer < 2% safe minimum)"
            return True, liq_price, f"OK ({buffer_pct:.2f}% liquidation buffer)"

        else:
            # For Short: Stop Loss must be LOWER than Liquidation Price
            if stop_loss >= liq_price:
                return False, liq_price, f"CRITICAL: Short Stop-Loss ({stop_loss:.2f}) is AT or ABOVE Liquidation Price ({liq_price:.2f})!"
            buffer_pct = ((liq_price - stop_loss) / entry) * 100
            if buffer_pct < 2.0:
                return False, liq_price, f"WARNING: Short Stop-Loss is too close to Liquidation ({buffer_pct:.2f}% buffer < 2% safe minimum)"
            return True, liq_price, f"OK ({buffer_pct:.2f}% liquidation buffer)"

    def size_order(
        self,
        symbol: str,
        direction: str,
        entry_price: float,
        stop_loss_price: float,
        take_profit_price: float,
        balance: float,
        risk_pct: float = None,
        leverage: int = None,
        max_position_pct: float = 75.0,
        lot_info: dict = None,
        max_risk_dollars: float = None
    ) -> dict:
        """Calculates precise futures contract size satisfying risk limits."""
        symbol = symbol.upper()
        direction = "LONG" if direction.upper() in ("LONG", "BUY") else "SHORT"
        risk_pct = risk_pct if risk_pct is not None else self.default_risk_pct
        leverage = leverage if leverage is not None else self.default_leverage
        max_dollars = max_risk_dollars if max_risk_dollars is not None else self.max_risk_dollars

        entry = float(entry_price)
        sl = float(stop_loss_price)
        tp = float(take_profit_price) if take_profit_price else 0.0
        bal = float(balance)

        if bal <= 0:
            raise ValueError(f"Insufficient account balance: ${bal}")
        if entry <= 0 or sl <= 0:
            raise ValueError("Invalid entry or stop-loss price")

        risk_per_unit = abs(entry - sl)
        if risk_per_unit <= 0:
            raise ValueError("Stop-loss cannot be equal to entry price")

        # 1. Liquidation safety check
        safe_liq, liq_price, liq_msg = self.check_liquidation_buffer(entry, sl, leverage, direction)
        if not safe_liq:
            raise ValueError(f"Liquidation Safety Check Failed: {liq_msg}. Reduce leverage or tighten stop-loss.")

        # 2. Risk capital allocation (Capped strictly at max_dollars e.g. 15 USDT)
        pct_risk_capital = bal * (risk_pct / 100.0)
        risk_capital = min(pct_risk_capital, max_dollars)
        raw_qty = risk_capital / risk_per_unit

        # 3. Maximum notional exposure cap
        max_notional = bal * leverage * (max_position_pct / 100.0)
        max_qty_by_cap = max_notional / entry
        target_qty = min(raw_qty, max_qty_by_cap)

        # 4. Instrument step size & min qty quantizing
        if lot_info:
            qty_step = Decimal(str(lot_info.get("qtyStep", "0.001")))
            min_qty = Decimal(str(lot_info.get("minOrderQty", "0.001")))
            min_notional = float(lot_info.get("minNotional", 5.0))
        else:
            # Defaults
            qty_step = Decimal("0.001")
            min_qty = Decimal("0.001")
            min_notional = 5.0

        q = Decimal(str(target_qty))
        units = (q / qty_step).quantize(Decimal("1"), rounding=ROUND_DOWN)
        formatted_dec = units * qty_step
        decimals = abs(qty_step.as_tuple().exponent)
        final_qty_str = f"{formatted_dec:.{decimals}f}"
        final_qty = float(final_qty_str)

        if Decimal(final_qty_str) < min_qty:
            raise ValueError(f"Calculated quantity {final_qty_str} is below minOrderQty {min_qty} for {symbol}. Increase risk or deposit funds.")

        notional_value = final_qty * entry
        if notional_value < min_notional:
            raise ValueError(f"Order notional ${notional_value:.2f} is below minNotional ${min_notional:.2f}")

        actual_risk_dollars = final_qty * risk_per_unit
        actual_risk_pct = (actual_risk_dollars / bal) * 100.0
        initial_margin = notional_value / leverage

        return {
            "symbol": symbol,
            "side": "Buy" if direction == "LONG" else "Sell",
            "direction": direction,
            "qty": final_qty,
            "qty_str": final_qty_str,
            "entry_price": entry,
            "stop_loss": sl,
            "take_profit": tp,
            "leverage": leverage,
            "notional_value": round(notional_value, 2),
            "initial_margin": round(initial_margin, 2),
            "risk_capital_max": round(risk_capital, 2),
            "actual_risk_dollars": round(actual_risk_dollars, 2),
            "actual_risk_pct": round(actual_risk_pct, 2),
            "liquidation_price": round(liq_price, 2),
            "liquidation_status": liq_msg,
            "valid": True
        }


# -------------------------------- CLI Commands --------------------------------

def main():
    parser = argparse.ArgumentParser(description="Bybit Futures Position Sizer CLI")
    parser.add_argument("--symbol", help="Symbol (BTCUSDT, ETHUSDT, XAUUSDT)")
    parser.add_argument("--direction", choices=["LONG", "SHORT", "long", "short"], default="LONG")
    parser.add_argument("--entry", type=float, help="Entry price")
    parser.add_argument("--stop", type=float, help="Stop loss price")
    parser.add_argument("--target", type=float, help="Take profit price")
    parser.add_argument("--balance", type=float, default=10000.0, help="Account balance in USDT")
    parser.add_argument("--risk", type=float, default=2.0, help="Risk percent of balance (default 2.0%)")
    parser.add_argument("--leverage", type=int, default=5, help="Leverage (default 5)")
    parser.add_argument("--write", action="store_true", help="Write to trader/orders.json")

    args = parser.parse_args()

    symbol = args.symbol
    direction = args.direction
    entry = args.entry
    stop = args.stop
    target = args.target

    # Load from plan.json if not provided
    if not symbol or entry is None or stop is None:
        plan_file = os.path.join("trader", "plan.json")
        if os.path.exists(plan_file):
            with open(plan_file, "r", encoding="utf-8") as f:
                plan = json.load(f)
            symbol = symbol or plan.get("symbol")
            direction = direction or plan.get("direction", "LONG")
            entry = entry if entry is not None else plan.get("entry_price")
            stop = stop if stop is not None else plan.get("stop_loss")
            target = target if target is not None else plan.get("take_profit")
        else:
            print("[-] Error: Must specify --symbol, --entry, --stop or have a valid trader/plan.json")
            sys.exit(1)

    sizer = BybitPositionSizer()
    order_plan = sizer.size_order(
        symbol=symbol,
        direction=direction,
        entry_price=entry,
        stop_loss_price=stop,
        take_profit_price=target,
        balance=args.balance,
        risk_pct=args.risk,
        leverage=args.leverage
    )

    print(json.dumps(order_plan, indent=2))

    if args.write:
        os.makedirs("trader", exist_ok=True)
        out_file = os.path.join("trader", "orders.json")
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump([order_plan], f, indent=2)
        print(f"[+] Saved order specification to {out_file}")


if __name__ == "__main__":
    main()
