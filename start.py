#!/usr/bin/env python3
"""Unified Launcher for Render Deployment.

Runs:
1. Autonomous Bybit Trading Engine in background thread
2. Hourly Telegram Reporter (with live Bybit Demo equity & positions)
3. FastAPI Web Dashboard & Journal Downloader on $PORT
"""

import os
import sys
import threading
import time
import uvicorn
import schedule
from dotenv import load_dotenv

load_dotenv()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "trader-broker"))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "trader-risk"))

import auto_bot
import web_server
import telegram_reporter
import telegram_ai_listener
import journal
import ai_analyst
from ticket import BybitBroker
from check import BybitRiskGate


def _fetch_live_metrics():
    """Fetches real equity, open positions, recent closed trades, and market prices."""
    is_testnet = os.getenv("BYBIT_TESTNET", "False").strip().lower() in ("true", "1", "yes")
    is_demo = os.getenv("BYBIT_DEMO", "True").strip().lower() in ("true", "1", "yes")
    if is_demo:
        is_testnet = False

    broker = BybitBroker(testnet=is_testnet, demo=is_demo)
    equity = 0.0
    wallet_bal = 0.0
    try:
        wb = broker.session.get_wallet_balance(accountType="UNIFIED")
        lst = wb.get("result", {}).get("list", [{}])[0]
        equity = float(lst.get("totalEquity", 0.0))
        coins = lst.get("coin", [])
        usdt = next((c for c in coins if c.get("coin") == "USDT"), None)
        if usdt:
            wallet_bal = float(usdt.get("walletBalance", equity))
    except Exception as e:
        print(f"[!] Hourly task wallet check failed: {e}")

    positions = []
    try:
        positions = broker.get_positions()
    except Exception as e:
        print(f"[!] Hourly task positions check failed: {e}")

    # Fetch closed trades (last 24 hours & today UTC)
    closed_today = []
    closed_24h = []
    try:
        res = broker.session.get_closed_pnl(category="linear", limit=50)
        raw_closed = res.get("result", {}).get("list", [])
        import datetime
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        today_utc = now_utc.date()
        cutoff_24h_ts = now_utc.timestamp() - (24 * 3600)
        for t in raw_closed:
            t_ts = int(t.get("updatedTime", 0)) / 1000.0
            t_date = datetime.datetime.fromtimestamp(t_ts, tz=datetime.timezone.utc).date()
            if t_ts >= cutoff_24h_ts:
                closed_24h.append(t)
            if t_date == today_utc:
                closed_today.append(t)
    except Exception as e:
        print(f"[!] Hourly task closed trades check failed: {e}")

    # Fetch live ticker prices for BTC, ETH, XAU
    prices = {"BTCUSDT": 0.0, "ETHUSDT": 0.0, "XAUUSDT": 0.0}
    try:
        tickers = broker.session.get_tickers(category="linear")
        for t in tickers.get("result", {}).get("list", []):
            sym = t.get("symbol")
            if sym in prices:
                prices[sym] = float(t.get("lastPrice", 0.0))
    except Exception as e:
        print(f"[!] Hourly task prices check failed: {e}")

    # Calculate actual realized PnL from closed trades today
    today_realized_pnl = sum(float(t.get("closedPnl", 0.0)) for t in closed_today)

    risk_gate = BybitRiskGate()
    state = risk_gate.load_risk_state()
    drawdown_pct = float(state.get("drawdown_pct", 0.0))

    return equity, wallet_bal, drawdown_pct, positions, today_realized_pnl, closed_today, closed_24h, prices


def run_bot_loop():
    """Runs the trading loop in the background."""
    print("[*] Starting Background Trading Engine thread...")
    try:
        # Ensure sys.argv doesn't pass uvicorn args to auto_bot's argparse
        sys.argv = ["auto_bot.py"]
        auto_bot.main()
    except Exception as e:
        print(f"[!] Trading loop exception: {e}")


def run_hourly_telegram_task():
    """Sends hourly Telegram status report and logs DB snapshot."""
    def task():
        print("[*] Dispatching Hourly Telegram Status...")
        try:
            equity, wallet_bal, drawdown_pct, positions, daily_pnl, closed_today, recent_closed, prices = _fetch_live_metrics()
            journal.log_hourly_snapshot(
                balance=equity,
                drawdown_pct=drawdown_pct,
                open_count=len(positions),
                notes=f"Daily PnL: {daily_pnl:+.2f} USDT",
            )
            ai_commentary = ""
            try:
                ai_commentary = ai_analyst.get_ai_market_commentary(
                    btc_price=prices.get("BTCUSDT", 0.0),
                    eth_price=prices.get("ETHUSDT", 0.0),
                    xau_price=prices.get("XAUUSDT", 0.0)
                )
            except Exception:
                pass

            telegram_reporter.send_hourly_report(
                balance=wallet_bal,
                equity=equity,
                drawdown_pct=drawdown_pct,
                open_positions=positions,
                daily_pnl=daily_pnl,
                closed_trades_today=closed_today,
                recent_closed=recent_closed,
                peak_equity=1000.0,
                ai_insight=ai_commentary,
            )
        except Exception as e:
            print(f"[!] Error sending hourly Telegram update: {e}")

    # Send startup message once after a short delay
    time.sleep(10)
    try:
        equity, wallet_bal, drawdown_pct, positions, daily_pnl, closed_today, recent_closed, prices = _fetch_live_metrics()
        telegram_reporter.send_message(
            f"🚀 <b>[V2 ল্যাব] Strategy V2 Bot Started! (Active AI + Gold Mandatory)</b>\n"
            f"💰 <b>Equity:</b> <code>${equity:,.2f} USDT</code>\n"
            f"⛰️ <b>Baseline:</b> <code>$1,000.00 USDT</code> (Net: <code>{((equity - 1000.0)/1000.0)*100:+.2f}%</code>)\n"
            f"⚡ <b>Open Positions:</b> {len(positions)}"
        )
    except Exception as e:
        print(f"[!] Startup Telegram notice skipped: {e}")

    schedule.every().hour.do(task)
    while True:
        schedule.run_pending()
        time.sleep(30)


def run_ai_trade_advisor_loop():
    """Runs AI Trade Manager loop (Active Execution Mode in V2)."""
    execute_actions = os.getenv("AI_ACTIVE_EXECUTION", "True").strip().lower() in ("true", "1", "yes")
    mode_txt = "ACTIVE EXECUTION" if execute_actions else "SHADOW MODE"
    print(f"[*] Starting AI Trade Manager loop ({mode_txt})...")
    time.sleep(20)  # Wait for broker init
    is_testnet = os.getenv("BYBIT_TESTNET", "False").strip().lower() in ("true", "1", "yes")
    is_demo = os.getenv("BYBIT_DEMO", "True").strip().lower() in ("true", "1", "yes")
    if is_demo:
        is_testnet = False
    
    try:
        broker = BybitBroker(testnet=is_testnet, demo=is_demo)
    except Exception as e:
        print(f"[!] AI Advisor broker init failed: {e}")
        return

    while True:
        try:
            import ai_trade_advisor
            ai_trade_advisor.check_and_notify_advisories(broker, send_telegram=True, execute_actions=execute_actions)
        except Exception as e:
            print(f"[!] AI Trade Advisor loop error: {e}")
        time.sleep(45)


if __name__ == "__main__":
    journal.init_journal_db()

    # 1. Start Bot Engine in Daemon Thread
    bot_thread = threading.Thread(target=run_bot_loop, daemon=True)
    bot_thread.start()

    # 2. Start Hourly Telegram Task in Daemon Thread
    tg_thread = threading.Thread(target=run_hourly_telegram_task, daemon=True)
    tg_thread.start()

    # 3. Start Telegram AI Interactive Assistant in Daemon Thread (Groq / Gemini)
    ai_listener_thread = threading.Thread(target=telegram_ai_listener.run_telegram_ai_listener, daemon=True)
    ai_listener_thread.start()

    # 4. Start AI Trade Advisor (Shadow Mode - Zero Live Order Risk)
    advisor_thread = threading.Thread(target=run_ai_trade_advisor_loop, daemon=True)
    advisor_thread.start()

    # 5. Start FastAPI Web Server on main thread (Render entrypoint)
    port = int(os.getenv("PORT", 8080))
    print(f"[*] Starting FastAPI Web Server on port {port}...")
    uvicorn.run(web_server.app, host="0.0.0.0", port=port)
