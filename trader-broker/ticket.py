#!/usr/bin/env python3
"""Bybit Unified Trading Account (UTA) Derivatives V5 Execution Layer.

Replaces the legacy Alpaca stock execution logic with Bybit Linear USDT Perpetual
Futures order execution for Crypto (BTC, ETH, SOL) and Commodities (XAUUSDT).

Features:
  - Supports both LONG (Buy) and SHORT (Sell) futures positions.
  - Bracket Orders: Automatically attaches Take-Profit (TP) and Stop-Loss (SL).
  - Isolated Margin & Leverage configuration per symbol.
  - Sizing & Decimal precision compliance (qtyStep, minOrderQty, tickSize).
  - Trailing Stop & Breakeven stop adjustment.
  - Position queries, balance checks, and emergency position flattening.
"""

import os
import sys
import argparse
import json
import logging
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
from datetime import datetime, timezone
from dotenv import load_dotenv

# Try importing pybit
try:
    from pybit.unified_trading import HTTP
except ImportError:
    HTTP = None

logger = logging.getLogger("BybitBroker")


class BybitBroker:
    """Bybit V5 Derivatives / Futures Execution Client."""

    def __init__(self, api_key=None, api_secret=None, testnet=True, demo=False):
        load_dotenv()
        
        self.api_key = api_key or os.getenv("BYBIT_API_KEY", "")
        self.api_secret = api_secret or os.getenv("BYBIT_API_SECRET", "")
        
        # Clean placeholders
        if "your_bybit" in self.api_key.lower():
            self.api_key = ""
        if "your_bybit" in self.api_secret.lower():
            self.api_secret = ""

        # Testnet vs Demo
        testnet_env = os.getenv("BYBIT_TESTNET", "True").strip().lower() in ("true", "1", "yes")
        demo_env = os.getenv("BYBIT_DEMO", "False").strip().lower() in ("true", "1", "yes")
        
        self.testnet = testnet if testnet is not None else testnet_env
        self.demo = demo if demo is not None else demo_env
        if self.demo:
            self.testnet = False

        if HTTP is None:
            raise RuntimeError("pybit is not installed. Run 'pip install pybit'")

        self.session = HTTP(
            testnet=self.testnet,
            demo=self.demo,
            api_key=self.api_key if self.api_key else None,
            api_secret=self.api_secret if self.api_secret else None
        )
        self.instrument_cache = {}

    def get_instrument_info(self, symbol: str) -> dict:
        """Fetches and caches instrument lot size and tick size filters."""
        symbol = symbol.upper()
        if symbol in self.instrument_cache:
            return self.instrument_cache[symbol]

        try:
            resp = self.session.get_instruments_info(category="linear", symbol=symbol)
            if resp.get("retCode") == 0 and resp["result"]["list"]:
                item = resp["result"]["list"][0]
                lot_filter = item.get("lotSizeFilter", {})
                price_filter = item.get("priceFilter", {})

                info = {
                    "symbol": symbol,
                    "status": item.get("status", "Trading"),
                    "minOrderQty": lot_filter.get("minOrderQty", "0.001"),
                    "maxOrderQty": lot_filter.get("maxOrderQty", "1000.0"),
                    "qtyStep": lot_filter.get("qtyStep", "0.001"),
                    "minNotional": lot_filter.get("minNotionalValue", "5.0"),
                    "tickSize": price_filter.get("tickSize", "0.01"),
                    "minPrice": price_filter.get("minPrice", "0.01"),
                    "maxPrice": price_filter.get("maxPrice", "1999999.00"),
                }
                self.instrument_cache[symbol] = info
                return info
            else:
                raise ValueError(f"Failed to fetch instrument info for {symbol}: {resp.get('retMsg')}")
        except Exception as e:
            logger.error(f"Error getting instrument info for {symbol}: {e}")
            raise

    def format_qty(self, symbol: str, qty: float) -> str:
        """Rounds quantity DOWN to the nearest allowed qtyStep and validates minOrderQty."""
        info = self.get_instrument_info(symbol)
        step = Decimal(str(info["qtyStep"]))
        min_qty = Decimal(str(info["minOrderQty"]))
        max_qty = Decimal(str(info["maxOrderQty"]))
        q = Decimal(str(qty))

        units = (q / step).quantize(Decimal("1"), rounding=ROUND_DOWN)
        formatted_dec = units * step
        decimals = abs(step.as_tuple().exponent)
        formatted_str = f"{formatted_dec:.{decimals}f}"

        val = Decimal(formatted_str)
        if val < min_qty:
            raise ValueError(f"Quantity {formatted_str} is below minOrderQty {min_qty} for {symbol}")
        if val > max_qty:
            raise ValueError(f"Quantity {formatted_str} exceeds maxOrderQty {max_qty} for {symbol}")

        return formatted_str

    def format_price(self, symbol: str, price: float) -> str:
        """Rounds price to the nearest tickSize."""
        info = self.get_instrument_info(symbol)
        tick = Decimal(str(info["tickSize"]))
        p = Decimal(str(price))

        units = (p / tick).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
        formatted_dec = units * tick
        decimals = abs(tick.as_tuple().exponent)
        return f"{formatted_dec:.{decimals}f}"

    def set_margin_mode(self, symbol: str, margin_mode: str = "isolated", leverage: int = 5):
        """Sets margin mode (isolated=1, cross=0) and leverage."""
        trade_mode = 1 if margin_mode.lower() == "isolated" else 0
        try:
            resp = self.session.switch_margin_mode(
                category="linear",
                symbol=symbol,
                tradeMode=trade_mode,
                buyLeverage=str(leverage),
                sellLeverage=str(leverage)
            )
            ret_code = resp.get("retCode")
            if ret_code in (0, 110026):  # 110026 = Cross/isolated margin mode is not modified
                return True
            else:
                logger.warning(f"switch_margin_mode returned code {ret_code}: {resp.get('retMsg')}")
                return False
        except Exception as e:
            err_str = str(e)
            if "110026" in err_str:
                return True
            logger.warning(f"Could not switch margin mode for {symbol}: {e}")
            return False

    def set_leverage(self, symbol: str, leverage: int = 5):
        """Sets leverage for a linear perpetual symbol."""
        try:
            resp = self.session.set_leverage(
                category="linear",
                symbol=symbol,
                buyLeverage=str(leverage),
                sellLeverage=str(leverage)
            )
            ret_code = resp.get("retCode")
            if ret_code in (0, 110043):  # 110043 = Set leverage not modified
                return True
            else:
                logger.warning(f"set_leverage returned code {ret_code}: {resp.get('retMsg')}")
                return False
        except Exception as e:
            err_str = str(e)
            if "110043" in err_str:
                return True
            logger.warning(f"Could not set leverage for {symbol}: {e}")
            return False

    def get_wallet_balance(self, coin: str = "USDT") -> dict:
        """Retrieves account equity, available balance, and unrealized PnL."""
        try:
            resp = self.session.get_wallet_balance(accountType="UNIFIED", coin=coin)
            if resp.get("retCode") == 0 and resp["result"]["list"]:
                acc = resp["result"]["list"][0]
                coin_list = acc.get("coin", [])
                usdt_coin = next((c for c in coin_list if c.get("coin") == coin), {})
                
                total_equity = float(acc.get("totalEquity") or 0.0)
                raw_avail = acc.get("totalAvailableBalance") or usdt_coin.get("availableToWithdraw")
                if raw_avail not in (None, ""):
                    available_balance = float(raw_avail)
                else:
                    coin_bal = float(usdt_coin.get("walletBalance") or total_equity or 0.0)
                    pos_im = float(usdt_coin.get("totalPositionIM") or 0.0)
                    ord_im = float(usdt_coin.get("totalOrderIM") or 0.0)
                    locked = float(usdt_coin.get("locked") or 0.0)
                    available_balance = max(0.0, coin_bal - pos_im - ord_im - locked)
                total_upnl = float(acc.get("totalPerpUPL") or 0.0)
                wallet_balance = float(acc.get("totalWalletBalance") or 0.0)

                return {
                    "accountType": "UNIFIED",
                    "totalEquity": total_equity,
                    "availableBalance": available_balance,
                    "walletBalance": wallet_balance,
                    "unrealisedPnl": total_upnl,
                    "coin": coin
                }
            # Fallback to CONTRACT account
            resp_contract = self.session.get_wallet_balance(accountType="CONTRACT", coin=coin)
            if resp_contract.get("retCode") == 0 and resp_contract["result"]["list"]:
                acc = resp_contract["result"]["list"][0]
                coin_info = acc.get("coin", [{}])[0]
                return {
                    "accountType": "CONTRACT",
                    "totalEquity": float(coin_info.get("equity") or 0.0),
                    "availableBalance": float(coin_info.get("availableBalance") or 0.0),
                    "walletBalance": float(coin_info.get("walletBalance") or 0.0),
                    "unrealisedPnl": float(coin_info.get("unrealisedPnl") or 0.0),
                    "coin": coin
                }
            raise RuntimeError(f"Failed to fetch balance: {resp.get('retMsg')}")
        except Exception as e:
            logger.error(f"Error getting wallet balance: {e}")
            raise

    def get_positions(self, symbol: str = None) -> list:
        """Retrieves active perpetual futures positions."""
        params = {"category": "linear"}
        if symbol:
            params["symbol"] = symbol.upper()
        else:
            params["settleCoin"] = "USDT"

        try:
            resp = self.session.get_positions(**params)
            if resp.get("retCode") == 0:
                raw_list = resp["result"]["list"]
                active = []
                for p in raw_list:
                    size = float(p.get("size") or 0.0)
                    if size > 0:
                        active.append({
                            "symbol": p.get("symbol"),
                            "side": p.get("side"),  # Buy (Long) or Sell (Short)
                            "size": size,
                            "entryPrice": float(p.get("avgPrice") or 0.0),
                            "markPrice": float(p.get("markPrice") or 0.0),
                            "liqPrice": float(p.get("liqPrice") or 0.0) if p.get("liqPrice") else None,
                            "leverage": float(p.get("leverage") or 1.0),
                            "unrealisedPnl": float(p.get("unrealisedPnl") or 0.0),
                            "takeProfit": float(p.get("takeProfit") or 0.0) if p.get("takeProfit") else None,
                            "stopLoss": float(p.get("stopLoss") or 0.0) if p.get("stopLoss") else None,
                            "trailingStop": float(p.get("trailingStop") or 0.0) if p.get("trailingStop") else None,
                            "positionIdx": int(p.get("positionIdx") or 0),
                        })
                return active
            raise RuntimeError(f"Failed to fetch positions: {resp.get('retMsg')}")
        except Exception as e:
            logger.error(f"Error getting positions: {e}")
            raise

    def place_bracket_order(
        self,
        symbol: str,
        side: str,
        qty: float,
        order_type: str = "Market",
        price: float = None,
        take_profit: float = None,
        stop_loss: float = None,
        leverage: int = 5,
        margin_mode: str = "isolated"
    ) -> dict:
        """Places a Linear Perpetual Futures order with attached TP and SL.
        
        Args:
            symbol: Trading symbol (e.g. BTCUSDT, XAUUSDT).
            side: 'Buy' (Long) or 'Sell' (Short).
            qty: Quantity in base asset / contracts.
            order_type: 'Market' or 'Limit'.
            price: Limit order execution price.
            take_profit: Take profit price.
            stop_loss: Stop loss price.
            leverage: Desired leverage.
            margin_mode: 'isolated' (default) or 'cross'.
        """
        symbol = symbol.upper()
        side = "Buy" if side.lower() in ("buy", "long") else "Sell"
        order_type = "Market" if order_type.lower() == "market" else "Limit"

        # 1. Ensure margin mode and leverage are configured
        self.set_margin_mode(symbol, margin_mode=margin_mode, leverage=leverage)
        self.set_leverage(symbol, leverage=leverage)

        # 2. Format quantity
        formatted_qty = self.format_qty(symbol, qty)

        # 3. Build order parameters
        order_params = {
            "category": "linear",
            "symbol": symbol,
            "side": side,
            "orderType": order_type,
            "qty": formatted_qty,
            "positionIdx": 0,  # One-way mode
            "timeInForce": "GTC" if order_type == "Limit" else "IOC",
            "tpslMode": "Full",
            "tpTriggerBy": "LastPrice",
            "slTriggerBy": "LastPrice"
        }

        if order_type == "Limit":
            if price is None:
                raise ValueError("Price is required for Limit orders")
            order_params["price"] = self.format_price(symbol, price)

        if take_profit is not None and take_profit > 0:
            order_params["takeProfit"] = self.format_price(symbol, take_profit)

        if stop_loss is not None and stop_loss > 0:
            order_params["stopLoss"] = self.format_price(symbol, stop_loss)

        logger.info(f"Submitting Bybit Order: {order_params}")
        resp = self.session.place_order(**order_params)

        if resp.get("retCode") == 0:
            result = resp.get("result", {})
            logger.info(f"Order successfully placed! Order ID: {result.get('orderId')}")
            return {
                "success": True,
                "orderId": result.get("orderId"),
                "orderLinkId": result.get("orderLinkId"),
                "symbol": symbol,
                "side": side,
                "qty": formatted_qty,
                "takeProfit": order_params.get("takeProfit"),
                "stopLoss": order_params.get("stopLoss"),
                "raw": resp
            }
        else:
            err_msg = f"Order rejected by Bybit: {resp.get('retMsg')} (code: {resp.get('retCode')})"
            logger.error(err_msg)
            return {
                "success": False,
                "error": err_msg,
                "retCode": resp.get("retCode"),
                "raw": resp
            }

    def close_position(self, symbol: str, side: str = None, qty: float = None) -> dict:
        """Closes an active position by submitting an opposing market order."""
        symbol = symbol.upper()
        active = self.get_positions(symbol)
        if not active:
            return {"success": False, "message": f"No active position found for {symbol}"}

        target_pos = active[0]
        pos_side = target_pos["side"]
        pos_size = target_pos["size"]

        # Opposing side
        close_side = "Sell" if pos_side == "Buy" else "Buy"
        close_qty = qty if qty and qty <= pos_size else pos_size

        formatted_qty = self.format_qty(symbol, close_qty)

        resp = self.session.place_order(
            category="linear",
            symbol=symbol,
            side=close_side,
            orderType="Market",
            qty=formatted_qty,
            reduceOnly=True,
            positionIdx=0
        )

        if resp.get("retCode") == 0:
            return {
                "success": True,
                "orderId": resp["result"].get("orderId"),
                "symbol": symbol,
                "closedQty": formatted_qty,
                "side": close_side
            }
        else:
            return {
                "success": False,
                "error": resp.get("retMsg"),
                "retCode": resp.get("retCode")
            }

    def set_breakeven_or_trailing(
        self,
        symbol: str,
        stop_loss: float = None,
        take_profit: float = None,
        trailing_stop: float = None,
        active_price: float = None
    ) -> dict:
        """Updates TP/SL or activates Trailing Stop on an active position."""
        symbol = symbol.upper()
        params = {
            "category": "linear",
            "symbol": symbol,
            "positionIdx": 0,
            "tpslMode": "Full"
        }

        if stop_loss is not None:
            params["stopLoss"] = self.format_price(symbol, stop_loss)
            params["slTriggerBy"] = "LastPrice"
        if take_profit is not None:
            params["takeProfit"] = self.format_price(symbol, take_profit)
            params["tpTriggerBy"] = "LastPrice"
        if trailing_stop is not None and trailing_stop > 0:
            params["trailingStop"] = self.format_price(symbol, trailing_stop)
            if active_price is not None:
                params["activePrice"] = self.format_price(symbol, active_price)

        resp = self.session.set_trading_stop(**params)
        return {"success": resp.get("retCode") == 0, "retCode": resp.get("retCode"), "retMsg": resp.get("retMsg")}


# -------------------------------- CLI Commands --------------------------------

def main():
    parser = argparse.ArgumentParser(description="Bybit Futures Trader Broker CLI")
    subparsers = parser.add_subparsers(dest="command")

    # balance
    subparsers.add_parser("balance", help="Show account wallet balance and equity")

    # positions
    pos_p = subparsers.add_parser("positions", help="Show open futures positions")
    pos_p.add_argument("--symbol", help="Filter by symbol (e.g. BTCUSDT)")

    # order
    order_p = subparsers.add_parser("order", help="Place a Linear Perpetual bracket order")
    order_p.add_argument("--symbol", required=True, help="Symbol (BTCUSDT, ETHUSDT, XAUUSDT)")
    order_p.add_argument("--side", required=True, choices=["Buy", "Sell", "buy", "sell", "long", "short"])
    order_p.add_argument("--qty", required=True, type=float, help="Order quantity")
    order_p.add_argument("--type", choices=["Market", "Limit"], default="Market")
    order_p.add_argument("--price", type=float, help="Limit price (if Limit order)")
    order_p.add_argument("--sl", type=float, help="Stop-loss price")
    order_p.add_argument("--tp", type=float, help="Take-profit price")
    order_p.add_argument("--leverage", type=int, default=5, help="Leverage (default 5)")

    # close
    close_p = subparsers.add_parser("close", help="Close an open position")
    close_p.add_argument("--symbol", required=True)
    close_p.add_argument("--qty", type=float, help="Partial close quantity (optional)")

    # set-leverage
    lev_p = subparsers.add_parser("set-leverage", help="Set symbol leverage")
    lev_p.add_argument("--symbol", required=True)
    lev_p.add_argument("--leverage", type=int, required=True)

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(0)

    broker = BybitBroker()

    if args.command == "balance":
        bal = broker.get_wallet_balance()
        print(json.dumps(bal, indent=2))

    elif args.command == "positions":
        pos = broker.get_positions(args.symbol)
        print(json.dumps(pos, indent=2))

    elif args.command == "order":
        res = broker.place_bracket_order(
            symbol=args.symbol,
            side=args.side,
            qty=args.qty,
            order_type=args.type,
            price=args.price,
            take_profit=args.tp,
            stop_loss=args.sl,
            leverage=args.leverage
        )
        print(json.dumps(res, indent=2))

    elif args.command == "close":
        res = broker.close_position(symbol=args.symbol, qty=args.qty)
        print(json.dumps(res, indent=2))

    elif args.command == "set-leverage":
        ok = broker.set_leverage(args.symbol, args.leverage)
        print(f"Set leverage {args.leverage} for {args.symbol}: {'SUCCESS' if ok else 'FAILED'}")


if __name__ == "__main__":
    main()
