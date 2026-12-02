#!/usr/bin/env python3
"""Interactive AI Telegram Assistant for Bybit Autonomous Trading Bot.

Listens for incoming messages from the user on Telegram and provides real-time
answers about live equity, open positions, full trade details (entry/exit/duration),
7-day / 15-day / All-Time stats, app URLs, and live market conditions
using Groq and Google Gemini API.
"""

import os
import sys
import json
import time
import logging
import urllib.request
from datetime import datetime, timezone, timedelta
from dotenv import load_dotenv

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.join(SCRIPT_DIR, "trader-broker"))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "trader-risk"))

env_file = os.path.join(SCRIPT_DIR, ".env")
if os.path.exists(env_file):
    load_dotenv(env_file)
else:
    load_dotenv()

import ai_analyst
import web_server

logger = logging.getLogger("TelegramAIListener")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")

BDT_TZ = timezone(timedelta(hours=6))


def _get_token() -> str:
    return os.getenv("TELEGRAM_BOT_TOKEN", "").strip()


def _get_allowed_chat_id() -> str:
    return os.getenv("TELEGRAM_CHAT_ID", "").strip()


def send_chat_action(chat_id: str, action: str = "typing"):
    """Shows 'typing...' in Telegram chat while AI generates response."""
    token = _get_token()
    if not token:
        return
    try:
        url = f"https://api.telegram.org/bot{token}/sendChatAction"
        payload = json.dumps({"chat_id": chat_id, "action": action}).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=5)
    except Exception:
        pass


def send_telegram_reply(chat_id: str, text: str, parse_mode: str = "HTML"):
    """Sends a reply to the user, with automatic plain-text fallback if formatting fails."""
    token = _get_token()
    if not token or not text:
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    # Telegram message max length is 4096 chars
    if len(text) > 4000:
        text = text[:3990] + "\n..."

    payload = json.dumps({
        "chat_id": chat_id,
        "text": text,
        "parse_mode": parse_mode,
        "disable_web_page_preview": True
    }).encode("utf-8")

    try:
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status
    except Exception:
        try:
            plain_payload = json.dumps({
                "chat_id": chat_id,
                "text": text,
                "disable_web_page_preview": True
            }).encode("utf-8")
            req = urllib.request.Request(url, data=plain_payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status
        except Exception as e2:
            logger.error(f"Failed to send Telegram message: {e2}")


def _format_duration(ms_diff: int) -> str:
    if ms_diff <= 0:
        return "<1m"
    mins = int(ms_diff // 60000)
    hrs, rem_m = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}h {rem_m}m"
    return f"{mins}m"


def _fetch_live_market_snapshot(broker) -> list[dict]:
    """Fetches real-time price, 24h change, RSI14, EMA trend, and ADX14 for all watched pairs."""
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "SUIUSDT", "XAUUSDT"]
    snapshot = []
    if not broker:
        return snapshot

    ticker_map = {}
    try:
        t_res = broker.session.get_tickers(category="linear")
        for t in t_res.get("result", {}).get("list", []):
            sym = t.get("symbol", "")
            if sym in symbols:
                ticker_map[sym] = t
    except Exception:
        pass

    import pandas as pd
    import numpy as np

    for sym in symbols:
        t = ticker_map.get(sym, {})
        price = float(t.get("lastPrice", 0) or 0)
        chg_24h = float(t.get("price24hPcnt", 0) or 0) * 100.0
        rsi = 50.0
        adx = 20.0
        trend = "Neutral"
        try:
            k_res = broker.session.get_kline(category="linear", symbol=sym, interval="15", limit=60)
            bars = k_res.get("result", {}).get("list", [])
            if len(bars) >= 30:
                df = pd.DataFrame(bars, columns=["s", "o", "h", "l", "c", "v", "t"]).iloc[::-1].reset_index(drop=True)
                for col in ["o", "h", "l", "c"]:
                    df[col] = df[col].astype(float)
                if price == 0:
                    price = float(df["c"].iloc[-1])
                ema20 = df["c"].ewm(span=20, adjust=False).mean().iloc[-2]
                ema50 = df["c"].ewm(span=50, adjust=False).mean().iloc[-2]
                trend = "Bullish (EMA20>EMA50)" if ema20 > ema50 else "Bearish (EMA20<EMA50)"

                delta = df["c"].diff()
                gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
                loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
                rsi = float((100 - (100 / (1 + (gain / (loss + 1e-9))))).iloc[-2])

                tr = pd.concat([df["h"] - df["l"], (df["h"] - df["c"].shift(1)).abs(), (df["l"] - df["c"].shift(1)).abs()], axis=1).max(axis=1)
                up = df["h"] - df["h"].shift(1)
                dn = df["l"].shift(1) - df["l"]
                pdm = np.where((up > dn) & (up > 0), up, 0.0)
                ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
                trs = tr.ewm(alpha=1/14, adjust=False).mean()
                pdi = 100.0 * (pd.Series(pdm).ewm(alpha=1/14, adjust=False).mean() / (trs + 1e-9))
                ndi = 100.0 * (pd.Series(ndm).ewm(alpha=1/14, adjust=False).mean() / (trs + 1e-9))
                dx = 100.0 * ((pdi - ndi).abs() / (pdi + ndi + 1e-9))
                adx = float(dx.ewm(alpha=1/14, adjust=False).mean().iloc[-2])
        except Exception:
            pass

        snapshot.append({
            "symbol": sym,
            "price": price,
            "chg_24h_pct": round(chg_24h, 2),
            "rsi14": round(rsi, 1),
            "adx14": round(adx, 1),
            "trend": trend,
            "regime": "Trending" if adx >= 20.0 else "Sideways/Chop"
        })
    return snapshot


def _fetch_extended_closed_trades(broker, max_pages: int = 3) -> list[dict]:
    """Fetches up to 150 recent closed trades from Bybit with pagination for 7d/15d/all-time stats."""
    if not broker:
        return []
    all_trades = []
    cursor = None
    for _ in range(max_pages):
        try:
            params = {"category": "linear", "limit": 50}
            if cursor:
                params["cursor"] = cursor
            res = broker.session.get_closed_pnl(**params)
            if res.get("retCode") != 0:
                break
            page_list = res.get("result", {}).get("list", [])
            if not page_list:
                break
            all_trades.extend(page_list)
            cursor = res.get("result", {}).get("nextPageCursor")
            if not cursor:
                break
        except Exception:
            break
    return all_trades


def _summarize_period(trades: list[dict], cutoff_ts: float = 0.0) -> dict:
    subset = [t for t in trades if (int(t.get("updatedTime", 0) or 0) / 1000.0) >= cutoff_ts]
    wins = sum(1 for t in subset if float(t.get("closedPnl", 0)) > 0)
    losses = len(subset) - wins
    pnl = sum(float(t.get("closedPnl", 0)) for t in subset)
    wr = (wins / len(subset) * 100.0) if subset else 0.0
    return {"count": len(subset), "wins": wins, "losses": losses, "win_rate": round(wr, 1), "pnl": round(pnl, 2)}


def get_live_account_context() -> dict:
    """Queries live Bybit account, extended 7d/15d/all-time trade history, risk state, URLs, and market data."""
    is_v2 = os.getenv("AI_ACTIVE_EXECUTION", "False").strip().lower() in ("true", "1", "yes")
    app_name = "Strategy V2 Lab (Railway)" if is_v2 else "Main Production Bot (Render)"
    app_url = (
        "https://bybit-trader-strategy-v2-production.up.railway.app"
        if is_v2 else
        "https://bybit-autonomous-trader-uvut.onrender.com"
    )
    peak_equity = 1000.0 if is_v2 else 1212.71

    try:
        data = web_server.get_dashboard_data()
        equity = float(data.get("equity", 0.0))
        wallet = float(data.get("wallet", 0.0))
        upnl = float(data.get("upnl", 0.0))
        positions = data.get("positions", [])
        broker = web_server.get_broker()

        raw_trades = _fetch_extended_closed_trades(broker, max_pages=3)
        if not raw_trades:
            raw_trades = data.get("closed_trades", [])

        now_utc = datetime.now(timezone.utc)
        now_bdt = now_utc.astimezone(BDT_TZ)
        today_bdt_date = now_bdt.date()
        now_ts = now_utc.timestamp()

        # Build detailed formatted trade records
        detailed_trades = []
        today_bdt_trades = []
        for t in raw_trades:
            created_ms = int(t.get("createdTime", 0) or 0)
            updated_ms = int(t.get("updatedTime", 0) or 0)
            dt_open = datetime.fromtimestamp(created_ms / 1000, tz=timezone.utc).astimezone(BDT_TZ) if created_ms else None
            dt_close = datetime.fromtimestamp(updated_ms / 1000, tz=timezone.utc).astimezone(BDT_TZ) if updated_ms else None
            closing_side = str(t.get("side", "")).upper()
            pos_side = "LONG" if closing_side == "SELL" else ("SHORT" if closing_side == "BUY" else closing_side)
            pnl = float(t.get("closedPnl", 0) or 0)
            rec = {
                "symbol": t.get("symbol"),
                "pos_side": pos_side,
                "qty": t.get("qty"),
                "entry": t.get("avgEntryPrice"),
                "exit": t.get("avgExitPrice"),
                "pnl": round(pnl, 2),
                "open_bdt": dt_open.strftime("%d %b %I:%M %p") if dt_open else "N/A",
                "close_bdt": dt_close.strftime("%d %b %I:%M %p") if dt_close else "N/A",
                "duration": _format_duration(updated_ms - created_ms) if (created_ms and updated_ms) else "N/A",
                "closedPnl": pnl,
                "updatedTime": updated_ms,
                "side": closing_side,
            }
            detailed_trades.append(rec)
            if dt_close and dt_close.date() == today_bdt_date:
                today_bdt_trades.append(rec)

        today_pnl = sum(r["pnl"] for r in today_bdt_trades)
        stats_7d = _summarize_period(raw_trades, now_ts - 7 * 86400)
        stats_15d = _summarize_period(raw_trades, now_ts - 15 * 86400)
        stats_all = _summarize_period(raw_trades, 0.0)

        # Check Circuit Breaker / Risk state
        risk_status = "Normal (Active)"
        try:
            from check import BybitRiskGate
            st = BybitRiskGate().load_risk_state()
            dd = float(st.get("drawdown_pct", 0.0) or 0.0)
            if st.get("circuit_breaker_active", False):
                risk_status = f"CIRCUIT BREAKER ACTIVE (Daily drawdown {dd:.2f}% >= 5.0%, new trades halted until 00:00 UTC / 06:00 AM BDT)"
            else:
                risk_status = f"Active (Daily Drawdown: {dd:.2f}% / 5.0% limit)"
        except Exception:
            pass

        market_snapshot = _fetch_live_market_snapshot(broker)

        return {
            "app_name": app_name,
            "app_url": app_url,
            "login_user": "admin",
            "login_pass": os.getenv("DASHBOARD_PASSWORD", "Admin12345!"),
            "is_v2": is_v2,
            "equity": equity,
            "wallet": wallet,
            "upnl": upnl,
            "peak_equity": peak_equity,
            "baseline": 1000.0,
            "open_positions": positions,
            "today_closed": today_bdt_trades,
            "recent_closed": detailed_trades,
            "today_pnl": round(today_pnl, 2),
            "stats_7d": stats_7d,
            "stats_15d": stats_15d,
            "stats_all": stats_all,
            "risk_status": risk_status,
            "market_snapshot": market_snapshot,
        }
    except Exception as e:
        logger.warning(f"Failed to fetch live context: {e}")
        return {
            "app_name": app_name,
            "app_url": app_url,
            "login_user": "admin",
            "login_pass": "Admin12345!",
            "is_v2": is_v2,
            "equity": 0.0,
            "wallet": 0.0,
            "upnl": 0.0,
            "peak_equity": peak_equity,
            "baseline": 1000.0,
            "open_positions": [],
            "today_closed": [],
            "recent_closed": [],
            "today_pnl": 0.0,
            "stats_7d": {"count": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "pnl": 0.0},
            "stats_15d": {"count": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "pnl": 0.0},
            "stats_all": {"count": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "pnl": 0.0},
            "risk_status": "Unknown",
            "market_snapshot": [],
        }


def handle_message(message: dict):
    """Processes a single incoming user message."""
    chat = message.get("chat", {})
    chat_id = str(chat.get("id", ""))
    text = (message.get("text") or "").strip()

    if not chat_id or not text:
        return

    allowed_chat_id = _get_allowed_chat_id()
    if allowed_chat_id and chat_id != allowed_chat_id:
        logger.warning(f"Unauthorized access attempt from Chat ID: {chat_id}")
        send_telegram_reply(chat_id, "⛔ <i>অননুমোদিত অ্যাক্সেস।</i>", parse_mode="HTML")
        return

    logger.info(f"Incoming Telegram query from {chat_id}: '{text}'")

    if text in ("/start", "/help"):
        ctx = get_live_account_context()
        welcome_msg = (
            f"🤖 <b>{ctx['app_name']} AI Assistant</b>\n\n"
            "আপনি আমাকে বাংলায় বা ইংরেজিতে যেকোনো প্রশ্ন করতে পারেন:\n"
            "• <i>\"আজকের প্রতিটি ট্রেডের এন্ট্রি, এক্সিট ও সময় বলো\"</i>\n"
            "• <i>\"লাস্ট ৭ দিন ও ১৫ দিনের অবস্থা কি?\"</i>\n"
            "• <i>\"ডে ওয়ান থেকে মোট অবস্থা কেমন?\"</i>\n"
            "• <i>\"মার্কেট এখন কেমন যাচ্ছে? BTC ও Gold কি অবস্থা?\"</i>\n"
            "• <i>\"অ্যাপসের লিংক আর পাসওয়ার্ড দাও\"</i>\n\n"
            "⚡ <b>দ্রুত কমান্ড:</b> /status | /balance | /positions | /trades\n"
            f"🌐 <b>ড্যাশবোর্ড:</b> {ctx['app_url']}"
        )
        send_telegram_reply(chat_id, welcome_msg, parse_mode="HTML")
        return

    if text == "/status":
        ctx = get_live_account_context()
        s7 = ctx["stats_7d"]
        s15 = ctx["stats_15d"]
        status_msg = (
            f"📊 <b>{ctx['app_name']} — লাইভ স্ট্যাটাস</b>\n\n"
            f"💰 <b>ইকুইটি:</b> <code>${ctx['equity']:,.2f} USDT</code> | <b>ওয়ালেট:</b> <code>${ctx['wallet']:,.2f}</code>\n"
            f"📅 <b>আজকে:</b> <code>{ctx['today_pnl']:+,.2f} USDT</code> ({len(ctx['today_closed'])} ট্রেড)\n"
            f"📆 <b>গত ৭ দিন:</b> <code>{s7['pnl']:+,.2f} USDT</code> ({s7['wins']}W/{s7['losses']}L | {s7['win_rate']}%)\n"
            f"📆 <b>গত ১৫ দিন:</b> <code>{s15['pnl']:+,.2f} USDT</code> ({s15['wins']}W/{s15['losses']}L | {s15['win_rate']}%)\n"
            f"🛡️ <b>বট স্টেট:</b> {ctx['risk_status']}\n"
            f"🌐 {ctx['app_url']}"
        )
        send_telegram_reply(chat_id, status_msg, parse_mode="HTML")
        return

    if text == "/balance":
        ctx = get_live_account_context()
        bal_msg = (
            f"💰 <b>{ctx['app_name']} ব্যালেন্স:</b>\n"
            f"• <b>ইকুইটি:</b> <code>${ctx['equity']:,.2f} USDT</code>\n"
            f"• <b>ওয়ালেট:</b> <code>${ctx['wallet']:,.2f} USDT</code>\n"
            f"• <b>ফ্লোটিং:</b> <code>{ctx['upnl']:+,.2f} USDT</code>"
        )
        send_telegram_reply(chat_id, bal_msg, parse_mode="HTML")
        return

    if text == "/positions":
        ctx = get_live_account_context()
        open_pos = ctx["open_positions"]
        if not open_pos:
            send_telegram_reply(chat_id, f"🟢 <b>বর্তমানে কোনো ওপেন পজিশন নেই।</b>\n🛡️ {ctx['risk_status']}", parse_mode="HTML")
            return
        lines = [f"🟢 <b>চলমান পজিশন ({len(open_pos)}টি):</b>\n"]
        for p in open_pos:
            pnl = float(p.get("unrealisedPnl", 0))
            lines.append(f"• <b>{p.get('symbol')}</b> ({p.get('side')} {p.get('size')}) | Entry: <code>${p.get('entryPrice')}</code> | uPnL: <code>{pnl:+,.2f} USDT</code>")
        send_telegram_reply(chat_id, "\n".join(lines), parse_mode="HTML")
        return

    if text == "/trades":
        ctx = get_live_account_context()
        recent = ctx["recent_closed"]
        if not recent:
            send_telegram_reply(chat_id, "ℹ️ কোনো ক্লোজড ট্রেড পাওয়া যায়নি।", parse_mode="HTML")
            return
        lines = [f"📋 <b>সাম্প্রতিক ট্রেডসমূহ ({ctx['app_name']}):</b>\n"]
        for r in recent[:10]:
            icon = "✅" if r["pnl"] > 0 else "❌"
            lines.append(
                f"{icon} <b>{r['symbol']}</b> ({r['pos_side']}) | "
                f"<code>{r['entry']}</code> → <code>{r['exit']}</code> | "
                f"⏱ {r['duration']} | <code>{r['pnl']:+,.2f} USDT</code>\n"
                f"   <i>({r['open_bdt']} → {r['close_bdt']})</i>"
            )
        send_telegram_reply(chat_id, "\n".join(lines), parse_mode="HTML")
        return

    # Natural Language Query: Answer via Groq / Gemini AI with full context
    send_chat_action(chat_id, "typing")
    ctx = get_live_account_context()
    ai_reply = ai_analyst.answer_user_query(text, ctx)
    send_telegram_reply(chat_id, ai_reply, parse_mode="HTML")


def run_telegram_ai_listener():
    """Main long-polling listener loop for background thread."""
    token = _get_token()
    if not token or "your_" in token:
        logger.warning("TELEGRAM_BOT_TOKEN not configured. Telegram AI Listener disabled.")
        return

    logger.info("=" * 60)
    logger.info("   STARTING TELEGRAM AI INTERACTIVE ASSISTANT (Groq/Gemini)")
    logger.info(f"   Authorized Chat ID: {_get_allowed_chat_id() or 'Auto-accepting'}")
    logger.info("=" * 60)

    offset = 0
    try:
        flush_url = f"https://api.telegram.org/bot{token}/getUpdates?offset=-1"
        with urllib.request.urlopen(flush_url, timeout=10) as r:
            f_data = json.loads(r.read().decode())
            res = f_data.get("result", [])
            if res:
                offset = res[-1]["update_id"] + 1
    except Exception as e:
        logger.debug(f"Could not flush backlog: {e}")

    while True:
        try:
            poll_url = f"https://api.telegram.org/bot{token}/getUpdates?offset={offset}&timeout=25"
            req = urllib.request.Request(poll_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=35) as resp:
                data = json.loads(resp.read().decode())
                for item in data.get("result", []):
                    offset = item["update_id"] + 1
                    msg = item.get("message")
                    if msg:
                        handle_message(msg)
        except Exception:
            time.sleep(3)


if __name__ == "__main__":
    run_telegram_ai_listener()
