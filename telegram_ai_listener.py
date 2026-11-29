#!/usr/bin/env python3
"""Interactive AI Telegram Assistant for Bybit Autonomous Trading Bot.

Listens for incoming messages from the user on Telegram and provides real-time
answers about live equity, open positions, recent trades, and market conditions
using Groq (ultra-fast sub-second LLM) and Google Gemini API.
"""

import os
import sys
import json
import time
import logging
import urllib.request
from datetime import datetime, timezone
from dotenv import load_dotenv

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.join(SCRIPT_DIR, "trader-broker"))

# Explicitly load .env from repo root
env_file = os.path.join(SCRIPT_DIR, ".env")
if os.path.exists(env_file):
    load_dotenv(env_file)
else:
    load_dotenv()

import ai_analyst
import web_server

logger = logging.getLogger("TelegramAIListener")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")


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


def send_telegram_reply(chat_id: str, text: str, parse_mode: str = "Markdown"):
    """Sends a reply to the user, with automatic fallback if formatting fails."""
    token = _get_token()
    if not token or not text:
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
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
    except Exception as e:
        # Fallback to plain text if Markdown/HTML parsing fails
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


def get_live_account_context() -> dict:
    """Queries live Bybit dashboard metrics directly."""
    try:
        data = web_server.get_dashboard_data()
        equity = float(data.get("equity", 0.0))
        wallet = float(data.get("wallet", 0.0))
        upnl = float(data.get("upnl", 0.0))
        positions = data.get("positions", [])
        closed_trades = data.get("closed_trades", [])
        today_closed = data.get("today_closed", [])

        # Calculate today's realized PnL
        today_pnl = 0.0
        for t in today_closed:
            today_pnl += float(t.get("closedPnl", 0))

        return {
            "equity": equity,
            "wallet": wallet,
            "upnl": upnl,
            "open_positions": positions,
            "today_closed": today_closed,
            "recent_closed": closed_trades[:10],
            "today_pnl": today_pnl,
            "baseline": 1000.0
        }
    except Exception as e:
        logger.warning(f"Failed to fetch live context: {e}")
        return {
            "equity": 0.0,
            "wallet": 0.0,
            "upnl": 0.0,
            "open_positions": [],
            "today_closed": [],
            "recent_closed": [],
            "today_pnl": 0.0,
            "baseline": 1000.0
        }


def handle_message(message: dict):
    """Processes a single incoming user message."""
    chat = message.get("chat", {})
    chat_id = str(chat.get("id", ""))
    text = (message.get("text") or "").strip()

    if not chat_id or not text:
        return

    allowed_chat_id = _get_allowed_chat_id()
    # Security guard: Ignore unauthorized users
    if allowed_chat_id and chat_id != allowed_chat_id:
        logger.warning(f"Unauthorized access attempt from Chat ID: {chat_id}")
        send_telegram_reply(chat_id, "⛔ <i>অননুমোদিত অ্যাক্সেস। এটি একটি প্রাইভেট অটোনোমাস ট্রেডিং অ্যাসিস্ট্যান্ট।</i>", parse_mode="HTML")
        return

    logger.info(f"Incoming Telegram query from {chat_id}: '{text}'")

    # Command 1: /start or /help
    if text in ("/start", "/help"):
        welcome_msg = (
            "🤖 <b>Bybit AI Trading Assistant-এ স্বাগতম!</b>\n\n"
            "আমি আপনার অটোনোমাস ট্রেডিং বটের ইন্টেলিজেন্ট অ্যাসিস্ট্যান্ট। "
            "আপনি আমাকে বাংলায় বা ইংরেজিতে যেকোনো সাধারণ প্রশ্ন করতে পারেন:\n\n"
            "💡 <b>প্রশ্ন করার উদাহরণ:</b>\n"
            "• <i>\"বর্তমান ব্যালেন্স ও লাভ কত?\"</i>\n"
            "• <i>\"কোনো পজিশন কি রানিং আছে?\"</i>\n"
            "• <i>\"আজকে কত লাভ বা লস হলো?\"</i>\n"
            "• <i>\"মার্কেট অবস্থা কেমন?\"</i>\n\n"
            "⚡ <b>দ্রুত কমান্ডসমূহ:</b>\n"
            "/status — সম্পূর্ণ লাইভ স্ট্যাটাস\n"
            "/balance — ব্যালেন্স ও ইকুইটি\n"
            "/positions — সক্রিয় ওপেন পজিশনসমূহ\n"
            "/trades — সাম্প্রতিক ট্রেড হিস্ট্রি\n\n"
            "🌐 <i>লাইভ ড্যাশবোর্ড: bybit-autonomous-trader-uvut.onrender.com</i>"
        )
        send_telegram_reply(chat_id, welcome_msg, parse_mode="HTML")
        return

    # Command 2: /status
    if text == "/status":
        ctx = get_live_account_context()
        equity = ctx["equity"]
        wallet = ctx["wallet"]
        upnl = ctx["upnl"]
        open_pos = ctx["open_positions"]
        today_pnl = ctx["today_pnl"]
        today_closed = ctx.get("today_closed", [])
        peak_equity = 1212.71
        peak_dd = equity - peak_equity
        peak_dd_pct = (peak_dd / peak_equity) * 100

        status_msg = (
            "📊 <b>বাইবিট লাইভ অ্যাকাউন্ট স্ট্যাটাস</b>\n\n"
            f"💰 <b>বর্তমান ইকুইটি:</b> <code>${equity:,.2f} USDT</code>\n"
            f"💼 <b>ওয়ালেট ব্যালেন্স:</b> <code>${wallet:,.2f} USDT</code>\n"
            f"📈 <b>ফ্লোটিং লাভ/লস:</b> <code>{upnl:+,.2f} USDT</code>\n"
            f"⛰️ <b>পিক ইকুইটি:</b> <code>${peak_equity:,.2f} USDT</code>\n"
            f"📉 <b>পিক থেকে ড্রডাউন:</b> <code>{peak_dd_pct:.2f}% ({peak_dd:+,.2f} USDT)</code>\n"
            f"📅 <b>আজকের মোট প্রফিট:</b> <code>{today_pnl:+,.2f} USDT</code> ({len(today_closed)}টি ট্রেড)\n"
            f"⚡ <b>চলমান পজিশন:</b> <code>{len(open_pos)} টি</code>\n\n"
            "🛡️ <i>মোড: Path 1 Lockdown (BTC, ETH, SOL, SUI | ATR 1.5x)</i>"
        )
        send_telegram_reply(chat_id, status_msg, parse_mode="HTML")
        return

    # Command 3: /balance
    if text == "/balance":
        ctx = get_live_account_context()
        equity = ctx["equity"]
        wallet = ctx["wallet"]
        upnl = ctx["upnl"]
        peak_equity = 1212.71
        peak_dd = equity - peak_equity
        peak_dd_pct = (peak_dd / peak_equity) * 100
        bal_msg = (
            "💰 <b>বাইবিট ব্যালেন্স ও মূলধন বিবরণী</b>\n\n"
            f"• <b>বর্তমান ইকুইটি:</b> <code>${equity:,.2f} USDT</code>\n"
            f"• <b>উপলব্ধ ব্যালেন্স:</b> <code>${wallet:,.2f} USDT</code>\n"
            f"• <b>ফ্লোটিং লাভ/লস:</b> <code>{upnl:+,.2f} USDT</code>\n"
            f"• <b>সর্বোচ্চ ইকুইটি (পিক):</b> <code>${peak_equity:,.2f} USDT</code>\n"
            f"• <b>পিক থেকে ড্রডাউন:</b> <code>{peak_dd_pct:.2f}% ({peak_dd:+,.2f} USDT)</code>"
        )
        send_telegram_reply(chat_id, bal_msg, parse_mode="HTML")
        return

    # Command 4: /positions
    if text == "/positions":
        ctx = get_live_account_context()
        open_pos = ctx["open_positions"]
        if not open_pos:
            send_telegram_reply(chat_id, "🟢 <b>বর্তমানে কোনো ওপেন পজিশন নেই।</b>\n\nবট মূলধন সুরক্ষিত রেখে পরবর্তী সেরা সেটআপ স্ক্যান করছে।", parse_mode="HTML")
            return

        lines = ["🟢 <b>চলমান সক্রিয় পজিশন:</b>\n"]
        for p in open_pos:
            sym = p.get("symbol")
            side = p.get("side", "").upper()
            side_bn = "বাই / লং (BUY)" if side in ("BUY", "LONG") else "সেল / শর্ট (SELL)"
            size = p.get("size")
            entry = p.get("entryPrice")
            mark = p.get("markPrice")
            pnl = float(p.get("unrealisedPnl", 0))
            tp = p.get("takeProfit")
            sl = p.get("stopLoss")
            color = "🟢" if pnl >= 0 else "🔴"
            lines.append(
                f"{color} <b>{sym}</b> ({side_bn} {size})\n"
                f"  • এন্ট্রি: <code>${entry}</code> | বর্তমান প্রাইজ: <code>${mark}</code>\n"
                f"  • রানিং লাভ/লস: <code>{pnl:+,.2f} USDT</code>\n"
                f"  • টার্গেট (TP): <code>${tp}</code> | স্টপ লস (SL): <code>${sl}</code>\n"
            )
        send_telegram_reply(chat_id, "\n".join(lines), parse_mode="HTML")
        return

    # Command 5: /trades
    if text == "/trades":
        ctx = get_live_account_context()
        recent = ctx["recent_closed"]
        if not recent:
            send_telegram_reply(chat_id, "ℹ️ কোনো সাম্প্রতিক ক্লোজড ট্রেড পাওয়া যায়নি।", parse_mode="HTML")
            return

        lines = ["📋 <b>সাম্প্রতিক বন্ধ হওয়া ট্রেডসমূহ:</b>\n"]
        for t in recent[:8]:
            sym = t.get("symbol")
            side = t.get("side", "").upper()
            side_bn = "বাই" if side in ("BUY", "LONG") else "সেল"
            pnl = float(t.get("closedPnl", 0))
            icon = "✅ লাভ" if pnl >= 0 else "❌ লস"
            lines.append(f"{icon} <b>{sym}</b> ({side_bn}): <code>{pnl:+,.2f} USDT</code>")
        send_telegram_reply(chat_id, "\n".join(lines), parse_mode="HTML")
        return

    # Natural Language Query: Answer via Groq / Gemini AI
    send_chat_action(chat_id, "typing")
    ctx = get_live_account_context()
    ai_reply = ai_analyst.answer_user_query(text, ctx)
    send_telegram_reply(chat_id, ai_reply, parse_mode="Markdown")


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
    # Clean backlog on startup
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
        except Exception as e:
            time.sleep(3)


if __name__ == "__main__":
    run_telegram_ai_listener()
