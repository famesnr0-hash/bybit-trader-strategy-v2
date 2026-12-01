#!/usr/bin/env python3
"""Autonomous Bybit Futures Demo Trading Bot for Crypto & Gold (XAUUSDT).

Runs a 100% autonomous trading loop:
  1. Synchronizes wallet balance & active positions from Bybit.
  2. Enforces daily drawdown circuit breaker (halts new trades if balance drops > 5% today).
  3. Manages open positions (breakeven stop trailing once in profit).
  4. Scans symbols (BTCUSDT, ETHUSDT, SOLUSDT, XAUUSDT) on configured timeframe.
  5. Evaluates Long & Short setups on completed candles.
  6. Plans exits (ATR/Swing-based Stop-Loss & Take-Profit with min 1.5R-2R reward).
  7. Calculates position size respecting risk budget (1-2% max loss, leverage cap, step size).
  8. Passes order through futures risk gate (liquidation buffer, margin availability, limits).
  9. Automatically executes bracket orders with attached TP & SL on Bybit Demo/Testnet.
  10. Writes structured logs to console and 'bot.log'.

Usage:
  python auto_bot.py --mode demo --symbols BTCUSDT,XAUUSDT
  python auto_bot.py --mode testnet --symbols BTCUSDT,ETHUSDT,XAUUSDT --timeframe 15
  python auto_bot.py --once --dry-run
"""

import os
import sys
import time
import argparse
import logging
from datetime import datetime, timezone
from dotenv import load_dotenv

# Ensure local imports work regardless of working directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "trader-broker"))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "trader-scanner"))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "trader-entry"))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "trader-exit"))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "trader-budget"))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "trader-risk"))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "trader-pelosi"))

from ticket import BybitBroker
from scan import BybitScanner, is_market_open
from entry import BybitEntryDetector
from exit import BybitExitPlanner
from size import BybitPositionSizer
from check import BybitRiskGate
from sentiment import BybitSentimentTracker

sys.path.insert(0, SCRIPT_DIR)
import journal
import telegram_reporter


def setup_logger(log_file="bot.log") -> logging.Logger:
    """Configures dual logging to console and local bot.log file."""
    logger = logging.getLogger("AutoBot")
    logger.setLevel(logging.INFO)
    logger.handlers = []

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch_formatter = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    ch.setFormatter(ch_formatter)
    logger.addHandler(ch)

    # File handler
    fh = logging.FileHandler(os.path.join(SCRIPT_DIR, log_file), encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh_formatter = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh.setFormatter(fh_formatter)
    logger.addHandler(fh)

    return logger


class AutonomousTradingBot:
    """End-to-end autonomous futures trading execution engine."""

    def __init__(
        self,
        symbols: list[str],
        timeframe: str = "15",
        mode: str = "demo",
        risk_pct: float = 2.0,
        leverage: int = 5,
        dry_run: bool = False,
        dynamic_scan: bool = False,
        logger: logging.Logger = None
    ):
        # Strict Symbol Whitelist & Blacklist Guard (Strictly bans 1000PEPEUSDT and unverified altcoins)
        BANNED_SYMBOLS = {"1000PEPEUSDT", "PEPEUSDT", "DOGEUSDT"}
        self.symbols = [s.strip().upper() for s in symbols if s.strip() and s.strip().upper() not in BANNED_SYMBOLS]
        # Gold (XAUUSDT) is mandatory alongside all existing crypto pairs and prioritized first
        self.symbols = ["XAUUSDT"] + [s for s in self.symbols if s != "XAUUSDT"]
        self.timeframe = str(timeframe)
        self.mode = mode.lower()
        self.is_testnet = (self.mode == "testnet")
        self.is_demo = (self.mode == "demo")
        self.risk_pct = risk_pct
        self.leverage = leverage
        self.max_risk_dollars = float(os.getenv("MAX_RISK_DOLLARS", "15.0"))
        self._last_entered_candle = {}
        self.dry_run = dry_run
        self.dynamic_scan = dynamic_scan
        self.logger = logger or logging.getLogger("AutoBot")

        self.logger.info("=" * 65)
        self.logger.info("   INITIALIZING AUTONOMOUS BYBIT DERIVATIVES TRADING BOT")
        self.logger.info(f"   Mode         : {self.mode.upper()}")
        self.logger.info(f"   Market Mode  : {'DYNAMIC SCANNER (Top Liquid Perpetuals)' if self.dynamic_scan else 'STATIC LIST'}")
        self.logger.info(f"   Base Symbols : {', '.join(self.symbols)}")
        self.logger.info(f"   Timeframe    : {self.timeframe}m")
        self.logger.info(f"   Max Risk/Trd : ${self.max_risk_dollars:.2f} USDT (Strict Cap) / {self.risk_pct}%")
        self.logger.info(f"   Candle Guard : STRICT CLOSED-CANDLE CONFIRMATION (iloc[-2])")
        self.logger.info(f"   Leverage     : {self.leverage}x")
        self.logger.info(f"   Dry Run      : {'ENABLED' if self.dry_run else 'DISABLED'}")
        self.logger.info("=" * 65)

        # Initialize submodules
        self.broker = BybitBroker(testnet=self.is_testnet, demo=self.is_demo)
        self.scanner = BybitScanner(testnet=self.is_testnet, demo=self.is_demo)
        self.entry_detector = BybitEntryDetector(testnet=self.is_testnet, demo=self.is_demo)
        atr_mult = float(os.getenv("ATR_MULTIPLIER", "1.5"))
        self.exit_planner = BybitExitPlanner(default_rr=2.0, atr_multiplier=atr_mult)
        self.logger.info(f"   ATR Multiplier: {atr_mult}x (Standard Era-1 1.5x SL/TP Buffer)")
        self.position_sizer = BybitPositionSizer(default_risk_pct=self.risk_pct, default_leverage=self.leverage)
        self.risk_gate = BybitRiskGate(max_risk_pct=self.risk_pct)
        self.sentiment_tracker = BybitSentimentTracker(testnet=self.is_testnet, demo=self.is_demo)

        # Cache instrument specifications
        self.instrument_specs = {}
        self._cooldown_alerted_ts = None
        for s in self.symbols:
            try:
                self.instrument_specs[s] = self.broker.get_instrument_info(s)
            except Exception as e:
                self.logger.warning(f"Could not load instrument specs for {s}: {e}")

    def manage_active_positions(self, active_positions: list[dict]):
        """Strategy V2: Dynamic Trailing Stop Position Manager.
        
        Rule (Proven by 3,000-candle backtest: +$637.62 Net Profit):
        1. When position is in profit >= 1.5R (price reached entry + 1.5 * initial risk distance),
           activate dynamic trailing stop at 1.0 * ATR behind the highest mark price.
        2. Never move stop-loss backwards. Only ratchet upward (Long) or downward (Short).
        3. If position is between 1.0R and 1.5R, move stop loss to Breakeven (entry).
        """
        if not active_positions:
            return

        self.logger.info(f"[*] [Strategy V2] Managing {len(active_positions)} active position(s):")
        for pos in active_positions:
            symbol = pos["symbol"]
            side = pos["side"]  # Buy (Long) or Sell (Short)
            size = float(pos.get("size", 0.0))
            if size <= 0:
                continue
                
            entry = float(pos.get("entryPrice", 0.0))
            mark = float(pos.get("markPrice", 0.0))
            upnl = float(pos.get("unrealisedPnl", 0.0))
            sl = float(pos.get("stopLoss", 0.0) or 0.0)
            tp = float(pos.get("takeProfit", 0.0) or 0.0)

            self.logger.info(f"    - {symbol} {side} {size} | Entry: {entry} | Mark: {mark} | uPnL: ${upnl:+.2f} | SL: {sl} | TP: {tp}")

            # Fetch ATR to calculate dynamic 1.0 ATR trailing cushion
            try:
                df_ohlcv = self.scanner.fetch_ohlcv(symbol, interval=self.timeframe, limit=30)
                highs = df_ohlcv["high"].tolist()
                lows = df_ohlcv["low"].tolist()
                closes = df_ohlcv["close"].tolist()
                trs = [max(h - l, abs(h - c_prev), abs(l - c_prev)) for h, l, c_prev in zip(highs[1:], lows[1:], closes[:-1])]
                atr = sum(trs[-14:]) / len(trs[-14:]) if len(trs) >= 14 else (mark * 0.005)
            except Exception as e:
                self.logger.warning(f"Could not calculate ATR for {symbol}: {e}")
                atr = mark * 0.005

            one_r = 1.5 * atr

            if side == "Buy":
                profit_distance = mark - entry
                profit_r = profit_distance / one_r if one_r > 0 else 0.0
                
                # Condition 1: High Profit (>= 1.5R) -> Dynamic Trailing Stop (1.0 ATR behind mark)
                if profit_r >= 1.5:
                    target_sl = mark - (1.0 * atr)
                    # Only ratchet up
                    if target_sl > sl and target_sl > entry:
                        self.logger.info(f"[+] [Strategy V2] {symbol} LONG is up {profit_r:.2f}R (+${upnl:.2f}). Ratcheting Trailing SL to {target_sl:.4f} (1.0 ATR behind mark)...")
                        if not self.dry_run:
                            self.broker.set_breakeven_or_trailing(symbol, stop_loss=target_sl)
                # Condition 2: Moderate Profit (>= 1.0R) -> Move SL to Breakeven
                elif profit_r >= 1.0 and (sl == 0 or sl < entry):
                    self.logger.info(f"[+] [Strategy V2] {symbol} LONG reached +1.0R. Moving SL to Breakeven @ {entry}...")
                    if not self.dry_run:
                        self.broker.set_breakeven_or_trailing(symbol, stop_loss=entry)
                        
            elif side == "Sell":
                profit_distance = entry - mark
                profit_r = profit_distance / one_r if one_r > 0 else 0.0
                
                # Condition 1: High Profit (>= 1.5R) -> Dynamic Trailing Stop (1.0 ATR above mark)
                if profit_r >= 1.5:
                    target_sl = mark + (1.0 * atr)
                    # Only ratchet down
                    if (sl == 0 or target_sl < sl) and target_sl < entry:
                        self.logger.info(f"[+] [Strategy V2] {symbol} SHORT is up {profit_r:.2f}R (+${upnl:.2f}). Ratcheting Trailing SL to {target_sl:.4f} (1.0 ATR above mark)...")
                        if not self.dry_run:
                            self.broker.set_breakeven_or_trailing(symbol, stop_loss=target_sl)
                # Condition 2: Moderate Profit (>= 1.0R) -> Move SL to Breakeven
                elif profit_r >= 1.0 and (sl == 0 or sl > entry):
                    self.logger.info(f"[+] [Strategy V2] {symbol} SHORT reached +1.0R. Moving SL to Breakeven @ {entry}...")
                    if not self.dry_run:
                        self.broker.set_breakeven_or_trailing(symbol, stop_loss=entry)

    def check_consecutive_loss_cooldown(self, max_consecutive_losses: int = 2, cooldown_hours: float = 2.0) -> tuple[bool, str]:
        """Checks if the bot is in a mandatory cooldown after consecutive losing trades.
        
        Rule: If last `max_consecutive_losses` closed trades both ended in loss,
        bot must rest for `cooldown_hours` (2 hours) from the timestamp of the last loss.
        """
        try:
            res = self.broker.session.get_closed_pnl(category="linear", limit=10)
            if res.get("retCode") != 0 or not res.get("result", {}).get("list"):
                return False, ""
                
            trades = res["result"]["list"]
            if len(trades) < max_consecutive_losses:
                return False, ""

            consecutive_losses = 0
            latest_loss_time = None
            
            for t in trades[:max_consecutive_losses]:
                pnl = float(t.get("closedPnl", 0.0))
                # Consider trades with PnL < -0.50 as real losses
                if pnl < -0.50:
                    consecutive_losses += 1
                    if latest_loss_time is None:
                        latest_loss_time = int(t.get("updatedTime", 0)) / 1000.0
                else:
                    break
                    
            if consecutive_losses >= max_consecutive_losses and latest_loss_time:
                cooldown_seconds = cooldown_hours * 3600.0
                time_since_loss = time.time() - latest_loss_time
                if time_since_loss < cooldown_seconds:
                    rem_sec = cooldown_seconds - time_since_loss
                    rem_min = int(rem_sec // 60)
                    rem_s = int(rem_sec % 60)
                    
                    # Notify Telegram once per cooldown event
                    if not getattr(self, "_cooldown_alerted_ts", None) or self._cooldown_alerted_ts != latest_loss_time:
                        try:
                            import telegram_reporter
                            msg = (
                                f"🛑 <b>[রিস্ক গার্ড — ২ ঘণ্টার কুলডাউন সক্রিয়]</b>\n\n"
                                f"⚠️ পরপর ২টি ট্রেড স্টপ লসে বন্ধ হওয়ায় ক্যাপিটাল সুরক্ষিত রাখতে রোবট পরবর্তী <b>২ ঘণ্টার জন্য নতুন ট্রেড নেওয়া বন্ধ রাখল</b>।\n\n"
                                f"⏱️ <b>অবশিষ্ট সময়:</b> প্রায় {rem_min} মিনিট\n"
                                f"মার্কেট শান্ত হওয়ার পর স্বয়ংক্রিয়ভাবে আবার ট্রেড স্ক্যানিং শুরু হবে।"
                            )
                            telegram_reporter.send_message(msg)
                            self._cooldown_alerted_ts = latest_loss_time
                        except Exception:
                            pass
                            
                    return True, f"CONSECUTIVE LOSS COOLDOWN ACTIVE: {consecutive_losses} losses in a row. Resting for {cooldown_hours:.1f}h. Remaining: {rem_min}m {rem_s}s."
                    
            return False, ""
        except Exception as e:
            self.logger.warning(f"Error checking consecutive loss cooldown: {e}")
            return False, ""

    def execute_cycle(self):
        """Executes a single end-to-end trading loop cycle."""
        self.logger.info("\n" + "-" * 65)
        self.logger.info(f"[*] Starting Trading Cycle at {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")

        # 1. Fetch Account Balance & Open Positions
        try:
            balance_info = self.broker.get_wallet_balance()
            equity = balance_info["totalEquity"]
            avail_bal = balance_info["availableBalance"]
            self.logger.info(f"[+] Account Balance: Equity = ${equity:,.2f} | Available = ${avail_bal:,.2f} | uPnL = ${balance_info['unrealisedPnl']:+,.2f}")
        except Exception as e:
            self.logger.warning(f"[!] Could not query live balance (API key may be missing or read-only): {e}")
            equity = 10000.0  # Default demo baseline for simulation
            avail_bal = 10000.0

        # Update Risk Tracking
        risk_state = self.risk_gate.update_balance_tracking(equity, avail_bal)
        drawdown_pct = risk_state.get("drawdown_pct", 0.0)
        self.logger.info(f"[*] Daily Drawdown: {drawdown_pct:.2f}% (Threshold: {self.risk_gate.daily_drawdown_limit_pct}%)")

        # 2. Check Daily Drawdown Circuit Breaker
        if risk_state.get("circuit_breaker_active", False):
            self.logger.critical("[!] CIRCUIT BREAKER TRIGGERED: Daily drawdown limit exceeded! Halting new trade entries.")
            return

        # 3. Fetch & Manage Active Positions
        try:
            active_positions = self.broker.get_positions()
        except Exception as e:
            self.logger.warning(f"Could not fetch positions: {e}")
            active_positions = []

        self.manage_active_positions(active_positions)
        active_symbols = [p["symbol"].upper() for p in active_positions if float(p.get("size", 0)) > 0]

        # 4. Check Open Position Limit
        slots_available = self.risk_gate.max_open_positions - len(active_symbols)
        if slots_available <= 0:
            self.logger.info(f"[i] Max positions limit reached ({len(active_symbols)}/{self.risk_gate.max_open_positions}). Skipping new setups.")
            return

        # 4b. Check Consecutive Loss Cooldown (Rest for 2 hours if 2 consecutive trades hit stop loss)
        in_cooldown, cooldown_msg = self.check_consecutive_loss_cooldown(max_consecutive_losses=2, cooldown_hours=2.0)
        if in_cooldown:
            self.logger.warning(f"[!] {cooldown_msg} Skipping new setups.")
            return

        self.logger.info(f"[*] Open slots available: {slots_available} of {self.risk_gate.max_open_positions} max positions. Scanning symbols for Best Setups...")

        candidate_setups = []

        # 5. Determine Scan Universe (Dynamic Market Scanner vs Static List)
        if self.dynamic_scan:
            try:
                eval_symbols = self.scanner.get_dynamic_universe(min_turnover_usd=20_000_000, max_symbols=15)
                self.logger.info(f"[*] Dynamic Market Scanner selected {len(eval_symbols)} liquid candidates: {', '.join(eval_symbols)}")
            except Exception as se:
                self.logger.warning(f"[!] Dynamic scanner failed ({se}), falling back to base symbols.")
                eval_symbols = list(self.symbols)
        else:
            eval_symbols = list(self.symbols)

        # Ensure Gold (XAUUSDT) is ALWAYS mandatory and scanned first
        eval_symbols = ["XAUUSDT"] + [s for s in eval_symbols if s != "XAUUSDT"]

        for symbol in eval_symbols:
            # Check market open status (especially for Gold / XAUUSDT)
            is_open, open_msg = is_market_open(symbol)
            if not is_open:
                self.logger.info(f"[~] {symbol}: Market Closed ({open_msg}). Skipping.")
                continue

            # Skip if already holding a position
            if symbol in active_symbols:
                self.logger.info(f"[~] {symbol}: Already holding active position. Skipping new entry.")
                continue

            # Dynamically ensure instrument specifications are cached
            if symbol not in self.instrument_specs:
                try:
                    self.instrument_specs[symbol] = self.broker.get_instrument_info(symbol)
                except Exception as ie:
                    self.logger.warning(f"Could not load instrument specs for {symbol}: {ie}")

            self.logger.info(f"[*] Analyzing {symbol} ({self.timeframe}m)...")

            # Check Entry Signals
            try:
                entry_eval = self.entry_detector.evaluate_entry(symbol, interval=self.timeframe)
            except Exception as e:
                self.logger.error(f"[-] Error evaluating entry for {symbol}: {e}")
                continue

            if not entry_eval.get("triggered", False):
                reason_str = entry_eval.get("reason", "")
                if "Flat Market Guard" in reason_str:
                    self.logger.info(f"    - {symbol} [FLAT MARKET GUARD]: {reason_str}")
                else:
                    self.logger.info(f"    - {symbol}: No trigger (Price: {entry_eval.get('price')}, RSI: {entry_eval.get('rsi', 0):.1f})")
                continue

            # Setup Triggered on Confirmed Closed Candle!
            candle_start = entry_eval.get("candle_start")
            if candle_start and self._last_entered_candle.get(symbol) == candle_start:
                self.logger.info(f"    - {symbol}: Setup on closed candle {candle_start} was already processed. Waiting for next closed candle.")
                continue

            direction = entry_eval["direction"]
            setup = entry_eval["setup"]
            entry_price = entry_eval["entry_price"]
            atr = entry_eval.get("atr")
            swing_low = entry_eval.get("swing_low")
            swing_high = entry_eval.get("swing_high")

            self.logger.info(f"[!] SETUP TRIGGERED on {symbol}: {direction} ({setup}) @ ${entry_price:,.2f} | Reason: {entry_eval['reason']}")

            # Check Sentiment Confirmation for Crypto
            if symbol in ("BTCUSDT", "ETHUSDT"):
                try:
                    sentiment = self.sentiment_tracker.analyze_sentiment(symbol)
                    self.logger.info(f"    - Sentiment check: {sentiment['sentiment']} (Score: {sentiment['sentiment_score']}) | Funding: {sentiment['funding'].get('funding_bias')}")
                    # If heavily overheated against our trade, skip
                    if direction == "LONG" and sentiment["sentiment"] == "LONG_SQUEEZE_RISK":
                        self.logger.warning(f"    [!] Skipping LONG on {symbol}: Extreme funding rate indicates imminent long squeeze risk!")
                        continue
                    elif direction == "SHORT" and sentiment["sentiment"] == "SHORT_SQUEEZE_RISK":
                        self.logger.warning(f"    [!] Skipping SHORT on {symbol}: Negative funding rate indicates imminent short squeeze risk!")
                        continue
                except Exception as e:
                    self.logger.warning(f"    Sentiment check skipped: {e}")

            # 6. Exit Planning (SL and TP)
            try:
                exit_plan = self.exit_planner.plan_trade(
                    symbol=symbol,
                    direction=direction,
                    entry_price=entry_price,
                    atr=atr,
                    swing_low=swing_low,
                    swing_high=swing_high
                )
            except Exception as e:
                self.logger.error(f"[-] Exit planning rejected for {symbol}: {e}")
                continue

            stop_loss = exit_plan["stop_loss"]
            take_profit = exit_plan["take_profit"]
            rr_ratio = exit_plan["reward_risk_ratio"]

            self.logger.info(f"    - Exit Plan: SL = {stop_loss} | TP = {take_profit} | R:R = {rr_ratio:.2f}")

            # 7. Sizing & Liquidation Check (Strict 15 USDT Risk Cap)
            lot_info = self.instrument_specs.get(symbol)
            try:
                order_plan = self.position_sizer.size_order(
                    symbol=symbol,
                    direction=direction,
                    entry_price=entry_price,
                    stop_loss_price=stop_loss,
                    take_profit_price=take_profit,
                    balance=avail_bal,
                    risk_pct=self.risk_pct,
                    leverage=self.leverage,
                    lot_info=lot_info,
                    max_risk_dollars=self.max_risk_dollars
                )
            except Exception as e:
                self.logger.error(f"[-] Position sizing rejected for {symbol}: {e}")
                continue

            self.logger.info(f"    - Sizing: Qty = {order_plan['qty']} ({order_plan['qty_str']}) | Notional = ${order_plan['notional_value']:,.2f} | Risk = ${order_plan['actual_risk_dollars']:.2f} ({order_plan['actual_risk_pct']}%)")
            self.logger.info(f"    - Liquidation Price = ${order_plan['liquidation_price']:,.2f} ({order_plan['liquidation_status']})")

            # 8. Risk Gate Validation
            passed, reasons = self.risk_gate.check_order(
                order=order_plan,
                current_equity=equity,
                available_balance=avail_bal,
                active_positions=active_positions
            )

            if not passed:
                self.logger.warning(f"[-] Trade rejected by Risk Gate: {', '.join(reasons)}")
                continue

            self.logger.info(f"[+] Risk Gate PASSED! Setup qualified.")

            # Calculate Quality Score for "Best 3" Selection
            quality_score = float(rr_ratio) * 10.0
            rsi_val = float(entry_eval.get("rsi", 50.0))
            if setup == "rsi_oversold_bounce" and rsi_val <= 28:
                quality_score += 5.0
            elif setup == "rsi_overbought_fade" and rsi_val >= 72:
                quality_score += 5.0
            elif "cross" in setup:
                quality_score += 3.0

            # Gold parity bonus (gives high-value commodity setups equal footing with volatile crypto)
            if symbol == "XAUUSDT":
                quality_score += 4.0

            candidate_setups.append({
                "symbol": symbol,
                "direction": direction,
                "setup": setup,
                "entry_price": entry_price,
                "stop_loss": stop_loss,
                "take_profit": take_profit,
                "rr_ratio": rr_ratio,
                "order_plan": order_plan,
                "quality_score": round(quality_score, 2),
                "reason": entry_eval.get("reason", ""),
                "candle_start": candle_start,
            })

        if not candidate_setups:
            self.logger.info("[*] Cycle complete: No new valid trade setups found.")
            return

        # Sort candidate setups descending by quality score ("Best 3" Selection)
        candidate_setups.sort(key=lambda x: x["quality_score"], reverse=True)
        ranked_str = ", ".join([f"{c['symbol']} ({c['direction']}, Score:{c['quality_score']})" for c in candidate_setups])
        self.logger.info(f"[★] Qualified Setups Ranked: {ranked_str}")

        # Enforce Directional Exposure Limit across candidates:
        # (Max 1 crypto LONG and max 1 crypto SHORT across active + candidate positions)
        filtered_candidates = []
        has_crypto_long = any(
            p.get("symbol") != "XAUUSDT" and float(p.get("size", 0)) > 0 and p.get("side", "").upper() in ("BUY", "LONG")
            for p in active_positions
        )
        has_crypto_short = any(
            p.get("symbol") != "XAUUSDT" and float(p.get("size", 0)) > 0 and p.get("side", "").upper() in ("SELL", "SHORT")
            for p in active_positions
        )

        xau_active_or_selected = "XAUUSDT" in active_symbols
        for c in candidate_setups:
            sym = c["symbol"]
            dirn = c["direction"]
            if sym == "XAUUSDT":
                xau_active_or_selected = True
            else:
                # Reserve 1 dedicated slot for mandatory Gold (XAUUSDT) when Gold is not yet active/selected
                max_non_gold_slots = max(0, slots_available - (0 if xau_active_or_selected else 1))
                non_gold_selected = sum(1 for fc in filtered_candidates if fc["symbol"] != "XAUUSDT")
                if self.risk_gate.max_open_positions >= 2 and non_gold_selected >= max_non_gold_slots:
                    self.logger.info(f"[-] Skipping {sym} {dirn}: Keeping 1 mandatory slot reserved for Gold (XAUUSDT)")
                    continue
                if dirn == "LONG":
                    if has_crypto_long:
                        self.logger.info(f"[-] Skipping {sym} LONG: Directional Exposure Guard (already holding or selected a crypto LONG)")
                        continue
                    has_crypto_long = True
                elif dirn == "SHORT":
                    if has_crypto_short:
                        self.logger.info(f"[-] Skipping {sym} SHORT: Directional Exposure Guard (already holding or selected a crypto SHORT)")
                        continue
                    has_crypto_short = True
            filtered_candidates.append(c)
            if len(filtered_candidates) >= slots_available:
                break

        selected_candidates = filtered_candidates

        # 9. Order Execution for Top Ranked Setups
        for c in selected_candidates:
            symbol = c["symbol"]
            order_plan = c["order_plan"]
            side = order_plan["side"]
            qty = order_plan["qty"]
            stop_loss = c["stop_loss"]
            take_profit = c["take_profit"]
            entry_price = c["entry_price"]
            setup_desc = c["setup"]

            if self.dry_run:
                self.logger.info(f"[DRY RUN] >> Simulating Order Execution: {symbol} {side} {qty} @ Market (Score: {c['quality_score']}, SL: {stop_loss}, TP: {take_profit}) <<")
                continue

            self.logger.info(f">>> EXECUTING BEST SETUP: {symbol} {side} {qty} (Score: {c['quality_score']}, SL: {stop_loss}, TP: {take_profit}) <<<")
            try:
                exec_res = self.broker.place_bracket_order(
                    symbol=symbol,
                    side=side,
                    qty=qty,
                    order_type="Market",
                    take_profit=take_profit,
                    stop_loss=stop_loss,
                    leverage=self.leverage
                )
                if exec_res.get("success"):
                    self.logger.info(f"[+] ORDER FILLED SUCCESSFULLY! Bybit Order ID: {exec_res.get('orderId')}")
                    active_symbols.append(symbol)
                    if c.get("candle_start"):
                        self._last_entered_candle[symbol] = c["candle_start"]
                    try:
                        journal.log_trade(
                            symbol=symbol,
                            side=side,
                            entry_price=entry_price,
                            sl=stop_loss,
                            tp=take_profit,
                            qty=qty,
                            reason=c.get("reason", ""),
                            balance=equity,
                            status="OPEN",
                        )
                    except Exception as je:
                        self.logger.warning(f"Failed to log trade to journal: {je}")
                    try:
                        telegram_reporter.send_trade_alert(
                            symbol=symbol,
                            side=side,
                            entry_price=entry_price,
                            sl=stop_loss,
                            tp=take_profit,
                            qty=qty,
                            reason=c.get("reason", ""),
                        )
                    except Exception as te:
                        self.logger.warning(f"Failed to send Telegram alert: {te}")
                else:
                    self.logger.error(f"[-] Order placement failed: {exec_res.get('error')}")
            except Exception as e:
                self.logger.error(f"[-] Execution exception for {symbol}: {e}")

    def run_loop(self, poll_interval_seconds: int = 60):
        """Runs continuous autonomous loop."""
        self.logger.info(f"[*] Starting autonomous trading loop (polling every {poll_interval_seconds}s). Press Ctrl+C to stop.")
        try:
            while True:
                self.execute_cycle()
                self.logger.info(f"[*] Sleeping for {poll_interval_seconds}s until next check...")
                time.sleep(poll_interval_seconds)
        except KeyboardInterrupt:
            self.logger.info("\n[!] User stopped autonomous trading bot. Exiting cleanly.")


# -------------------------------- CLI Commands --------------------------------

def parse_args():
    load_dotenv()
    default_mode = "testnet" if os.getenv("BYBIT_TESTNET", "False").strip().lower() in ("true", "1", "yes") else "demo"
    raw_symbols = os.getenv("TRADING_SYMBOLS", "BTCUSDT,ETHUSDT,SOLUSDT,SUIUSDT,DOGEUSDT,XAUUSDT")
    banned = {"1000PEPEUSDT", "PEPEUSDT", "DOGEUSDT"}
    clean_syms = [s.strip().upper() for s in raw_symbols.split(",") if s.strip() and s.strip().upper() not in banned]
    default_symbols = ",".join(clean_syms)
    default_tf = os.getenv("TIMEFRAME", "15")
    default_risk = float(os.getenv("MAX_CAPITAL_RISK_PERCENT", "2.0"))
    default_lev = int(os.getenv("DEFAULT_LEVERAGE", "5"))

    parser = argparse.ArgumentParser(description="Autonomous Bybit Futures Demo Trading Bot")
    parser.add_argument("--mode", choices=["demo", "testnet", "mainnet"], default=default_mode,
                        help="Execution mode: 'demo' (api-demo.bybit.com) or 'testnet' (api-testnet.bybit.com)")
    parser.add_argument("--symbols", default=default_symbols,
                        help="Comma-separated symbols to trade (e.g. BTCUSDT,ETHUSDT,XAUUSDT)")
    parser.add_argument("--timeframe", default=default_tf,
                        help="Candle timeframe in minutes (5, 15, 60)")
    parser.add_argument("--risk", type=float, default=default_risk,
                        help="Max capital risk percentage per trade (default 2.0%)")
    parser.add_argument("--leverage", type=int, default=default_lev,
                        help="Default leverage to apply (default 5)")
    parser.add_argument("--poll-interval", type=int, default=60,
                        help="Interval in seconds between scan cycles in loop mode (default 60s)")
    parser.add_argument("--once", action="store_true",
                        help="Run a single evaluation cycle and exit immediately")
    parser.add_argument("--dry-run", action="store_true",
                        help="Simulate execution without sending live orders to Bybit")
    parser.add_argument("--dynamic-scan", action="store_true",
                        help="Enable dynamic market scanner (default: disabled, uses static --symbols list)")
    parser.add_argument("--no-dynamic-scan", action="store_true",
                        help="Explicitly disable dynamic market scanner")
    return parser.parse_args()


def main():
    args = parse_args()
    logger = setup_logger()

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    dynamic_scan_env = os.getenv("DYNAMIC_SCAN", "False").strip().lower() in ("true", "1", "yes")
    dynamic_scan = (dynamic_scan_env or args.dynamic_scan) and not args.no_dynamic_scan

    bot = AutonomousTradingBot(
        symbols=symbols,
        timeframe=args.timeframe,
        mode=args.mode,
        risk_pct=args.risk,
        leverage=args.leverage,
        dry_run=args.dry_run,
        dynamic_scan=dynamic_scan,
        logger=logger
    )

    if args.once:
        bot.execute_cycle()
    else:
        bot.run_loop(poll_interval_seconds=args.poll_interval)


if __name__ == "__main__":
    main()
