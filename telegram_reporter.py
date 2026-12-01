#!/usr/bin/env python3
"""Telegram Reporter & Alert Dispatcher.

Handles:
1. Instant trade entry/exit alerts
2. Hourly automated status & performance summaries
3. Daily trading journal file dispatch
4. Auto-discovery of Chat ID if user sends /start to the bot
"""

import os
import requests
import logging
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("TelegramReporter")

_cached_chat_id = None


def _get_token() -> str:
    return os.getenv("TELEGRAM_BOT_TOKEN", "").strip()


def _get_chat_id() -> str:
    global _cached_chat_id
    env_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if env_id:
        return env_id
    if _cached_chat_id:
        return _cached_chat_id

    # Try auto-discovery via getUpdates if user sent /start
    token = _get_token()
    if not token or "your_" in token:
        return ""
    try:
        resp = requests.get(f"https://api.telegram.org/bot{token}/getUpdates", timeout=8)
        if resp.status_code == 200:
            data = resp.json()
            results = data.get("result", [])
            for item in reversed(results):
                msg = item.get("message") or item.get("my_chat_member") or {}
                chat = msg.get("chat", {})
                if chat.get("id"):
                    _cached_chat_id = str(chat["id"])
                    logger.info(f"Auto-discovered Telegram Chat ID: {_cached_chat_id}")
                    return _cached_chat_id
    except Exception as e:
        logger.debug(f"Chat ID auto-discovery failed: {e}")
    return ""


def is_configured() -> bool:
    """Checks if Telegram token is set (and chat_id is known or discoverable)."""
    token = _get_token()
    return bool(token and "your_" not in token and _get_chat_id())


def send_message(text: str, parse_mode: str = "HTML") -> bool:
    """Sends a text message to Telegram."""
    token = _get_token()
    chat_id = _get_chat_id()
    if not token or not chat_id:
        logger.debug("Telegram token or chat_id missing. Skipping alert.")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": parse_mode,
        "disable_web_page_preview": True,
    }
    try:
        resp = requests.post(url, json=payload, timeout=10)
        return resp.status_code == 200
    except Exception as e:
        logger.error(f"Failed to send Telegram message: {e}")
        return False


def send_trade_alert(symbol: str, side: str, entry_price: float, sl: float, tp: float, qty: float, reason: str = ""):
    """Sends a clean, high-impact alert in Bengali when a trade is executed."""
    side_emoji = "🟢 বাই / লং (BUY)" if side.upper() in ("BUY", "LONG") else "🔴 সেল / শর্ট (SELL)"
    now_str = datetime.now(timezone.utc).strftime("%H:%M UTC")

    # Estimated $ reward / risk
    est_gain_txt = ""
    est_loss_txt = ""
    try:
        if tp and qty:
            gain_usd = abs(float(tp) - float(entry_price)) * float(qty)
            est_gain_txt = f" (সম্ভাব্য লাভ: +${gain_usd:,.2f})"
        if sl and qty:
            loss_usd = abs(float(entry_price) - float(sl)) * float(qty)
            est_loss_txt = f" (সম্ভাব্য ঝুঁকি: -${loss_usd:,.2f})"
    except Exception:
        pass

    text = (
        f"🚨 <b>[V2 ল্যাব] নতুন ট্রেড নেওয়া হয়েছে</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🪙 <b>কয়েন:</b> #{symbol.upper()}\n"
        f"⚡ <b>অ্যাকশন:</b> {side_emoji}\n"
        f"💵 <b>এন্ট্রি প্রাইজ:</b> <code>${entry_price:,.2f}</code> (পরিমাণ: {qty})\n"
        f"🎯 <b>টার্গেট (TP):</b> <code>${tp:,.2f}</code>{est_gain_txt}\n"
        f"🛡️ <b>স্টপ লস (SL):</b> <code>${sl:,.2f}</code>{est_loss_txt}\n"
        f"💡 <b>স্ট্র্যাটেজি:</b> <i>{reason or 'কনফ্লুয়েন্স সেটআপ'}</i>\n"
        f"⏱️ <b>সময়:</b> {now_str}\n"
    )
    return send_message(text)


def send_hourly_report(
    balance: float,
    drawdown_pct: float = 0.0,
    open_positions: list = None,
    daily_pnl: float = 0.0,
    ai_insight: str = "",
    equity: float = None,
    closed_trades_today: list = None,
    recent_closed: list = None,
    peak_equity: float = 1212.71
):
    """Sends a crisp, compact, glanceable hourly report in Bengali with zero fluff."""
    if equity is None:
        equity = balance
    now_str = datetime.now(timezone.utc).strftime("%H:%M UTC")

    # Real Drawdown from Peak Equity (High-Water Mark)
    peak_dd_usd = equity - peak_equity
    peak_dd_pct = (peak_dd_usd / peak_equity) * 100 if peak_equity > 0 else 0.0

    if peak_dd_pct <= -15.0:
        status_badge = "⚠️ রিকভারি মোড"
    elif peak_dd_pct <= -5.0:
        status_badge = "🟡 রিবিল্ডিং"
    else:
        status_badge = "🟢 স্থিতিশীল"

    # Closed Trades Summary Today
    closed_today = closed_trades_today or []
    total_trades_today = len(closed_today)
    wins_today = sum(1 for t in closed_today if float(t.get("closedPnl", 0)) > 0)
    losses_today = sum(1 for t in closed_today if float(t.get("closedPnl", 0)) <= 0)
    win_rate = (wins_today / total_trades_today * 100) if total_trades_today > 0 else 0.0

    # Active Open Positions (Compact & Informative)
    if open_positions:
        pos_lines = []
        for p in open_positions:
            sym = p.get('symbol', '').replace("USDT", "")
            side = p.get('side', '').upper()
            side_bn = "বাই" if side in ("BUY", "LONG") else "সেল"
            size = p.get('size', '')
            upnl = float(p.get('unrealisedPnl', 0.0))
            entry = p.get('avgPrice') or p.get('entryPrice') or ''
            tp = p.get('takeProfit') or ''
            sl = p.get('stopLoss') or ''
            icon = "🟢" if upnl >= 0 else "🔴"
            price_info = f" @ ${float(entry):,.2f}" if entry else ""
            tp_sl_info = f"\n  ↳ TP: <code>${float(tp):,.2f}</code> | SL: <code>${float(sl):,.2f}</code>" if (tp and sl and float(tp) > 0 and float(sl) > 0) else ""
            pos_lines.append(f"• <b>{sym}</b> ({side_bn} {size}{price_info}): <code>{upnl:+,.2f} USDT</code> {icon}{tp_sl_info}")
        pos_text = "\n".join(pos_lines)
    else:
        pos_text = "• <i>কোনো রানিং ট্রেড নেই (বট নতুন সেটআপ খুঁজছে...)</i>"

    # Closed trades (Show ALL trades from last 24h / full day instead of only 3)
    trades_sample = recent_closed if recent_closed is not None else closed_today
    if trades_sample:
        from datetime import timedelta
        bdt_tz = timezone(timedelta(hours=6))
        trade_lines = []
        total_24h_pnl = 0.0
        wins_24h = 0
        for idx, t in enumerate(trades_sample):
            sym = t.get("symbol", "").replace("USDT", "")
            pnl = float(t.get("closedPnl", 0))
            total_24h_pnl += pnl
            if pnl > 0:
                wins_24h += 1
            if idx < 25:
                closing_side = t.get("side", "").upper()
                # In Bybit closed-pnl, closing order Sell = LONG position, Buy = SHORT position
                pos_side_bn = "লং" if closing_side == "SELL" else ("শর্ট" if closing_side == "BUY" else closing_side)
                ts_ms = int(t.get("updatedTime", 0) or 0)
                time_bdt = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).astimezone(bdt_tz).strftime("%I:%M %p") if ts_ms else ""
                icon = "✅" if pnl > 0 else "❌"
                trade_lines.append(f"• {time_bdt} | <b>{sym}</b> ({pos_side_bn}): <code>{pnl:+,.2f} USDT</code> {icon}")
        losses_24h = len(trades_sample) - wins_24h
        extra_note = f"\n<i>(আরও {len(trades_sample) - 25}টি ট্রেড...)</i>" if len(trades_sample) > 25 else ""
        closed_trades_txt = (
            f"\n\n<b>🏁 গত ২৪ ঘণ্টার সকল ট্রেড ({len(trades_sample)}টি | জয়: {wins_24h}, হার: {losses_24h} | মোট: <code>{total_24h_pnl:+,.2f} USDT</code>):</b>\n"
            + "\n".join(trade_lines)
            + extra_note
        )
    else:
        closed_trades_txt = "\n\n<b>🏁 গত ২৪ ঘণ্টার ট্রেড:</b>\n• <i>গত ২৪ ঘণ্টায় কোনো ট্রেড ক্লোজ হয়নি।</i>"

    # Market Bias (Clean 1-liner in Bengali or clear text)
    bias_block = ""
    if ai_insight and "feed failure" not in ai_insight.lower() and "zero" not in ai_insight.lower():
        clean_bias = " ".join(ai_insight.strip().splitlines())
        if len(clean_bias) > 130:
            clean_bias = clean_bias[:127] + "..."
        bias_block = f"\n\n📊 <b>মার্কেট অবস্থা:</b> <i>{clean_bias}</i>"

    pnl_sign = "🟢" if daily_pnl >= 0 else "🔴"

    text = (
        f"⚡ <b>[V2 ল্যাব] বাইবিট বট প্রতি ঘণ্টার আপডেট</b> [{now_str}]\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"💰 <b>বর্তমান ইকুইটি:</b> <code>${equity:,.2f} USDT</code> [{status_badge}]\n"
        f"📉 <b>পিক থেকে ড্রডাউন:</b> <code>{peak_dd_pct:.2f}% ({peak_dd_usd:+,.2f} USDT)</code>\n"
        f"{pnl_sign} <b>আজকের মোট লাভ/লস:</b> <code>{daily_pnl:+,.2f} USDT</code> (জয়: {wins_today}টি | হার: {losses_today}টি | {win_rate:.0f}%)\n\n"
        f"🎯 <b>চলমান পজিশন ({len(open_positions) if open_positions else 0}টি):</b>\n"
        f"{pos_text}"
        f"{closed_trades_txt}"
        f"{bias_block}"
    )
    return send_message(text)


def send_journal_document(file_path: str, caption: str = "Daily Trading Journal"):
    """Sends the trading_journal.csv file directly to the chat."""
    token = _get_token()
    chat_id = _get_chat_id()
    if not token or not chat_id or not os.path.exists(file_path):
        return False

    url = f"https://api.telegram.org/bot{token}/sendDocument"
    try:
        with open(file_path, "rb") as f:
            files = {"document": f}
            data = {"chat_id": chat_id, "caption": caption}
            resp = requests.post(url, data=data, files=files, timeout=15)
            return resp.status_code == 200
    except Exception as e:
        logger.error(f"Failed to send journal document: {e}")
        return False


if __name__ == "__main__":
    if is_configured():
        print("Testing Telegram connection...")
        success = send_message("🤖 <b>Bybit Autonomous Trading Bot</b> connected successfully to Telegram!")
        print("Result:", "Sent!" if success else "Failed to send.")
    else:
        print("Telegram Bot Token set, waiting for user to send /start to @bybit_futurestrading_bot or set TELEGRAM_CHAT_ID.")
