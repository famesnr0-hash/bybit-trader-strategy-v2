#!/usr/bin/env python3
"""AI Market Analyst for Telegram & Dashboard.

Generates concise, natural-language technical market commentary using
Groq (qwen/qwen3.8-27b or openai/gpt-oss-20b) or Google Gemini API.
"""

import os
import json
import logging
import urllib.request
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("AIAnalyst")


def _get_groq_commentary(btc_price: float, eth_price: float, xau_price: float) -> str:
    """Call Groq API for ultra-fast, 1-line Bengali market commentary."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return ""
    
    model = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b").strip()
    url = "https://api.groq.com/openai/v1/chat/completions"
    
    prompt = (
        f"You are a quant crypto market analyst. "
        f"Prices: BTC: ${btc_price:,.1f}, ETH: ${eth_price:,.1f}. "
        f"Provide strictly ONE short sentence in natural BENGALI (বাংলা) summarizing current market momentum (under 15 Bengali words). "
        f"No English sentence, no essays, no gold/geopolitics references, no headers. Just the Bengali sentence."
    )
    
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 60,
        "temperature": 0.3
    }).encode("utf-8")
    
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0"
        }
    )
    with urllib.request.urlopen(req, timeout=8) as r:
        res = json.loads(r.read().decode())
        content = res["choices"][0]["message"].get("content", "").strip()
        return content


def _get_gemini_commentary(btc_price: float, eth_price: float, xau_price: float) -> str:
    """Call Google Gemini API for 1-line Bengali market commentary."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return ""
        
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"

    prompt = (
        f"You are a quant crypto analyst. "
        f"Prices: BTC: ${btc_price:,.1f}, ETH: ${eth_price:,.1f}. "
        f"Provide strictly ONE short sentence in natural BENGALI (বাংলা) summarizing current market momentum (under 15 Bengali words). "
        f"No English sentence, no essays, no gold/geopolitics references, no headers."
    )

    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"maxOutputTokens": 60, "temperature": 0.3}
    }).encode("utf-8")

    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=8) as r:
        res = json.loads(r.read().decode())
        text = res["candidates"][0]["content"]["parts"][0]["text"].strip()
        return text


def get_ai_market_commentary(btc_price: float = 0, eth_price: float = 0, xau_price: float = 0) -> str:
    """Generates a concise 2-line AI market analysis trying Groq then Gemini."""
    # Try Groq first (ultra-fast sub-second latency)
    try:
        groq_text = _get_groq_commentary(btc_price, eth_price, xau_price)
        if groq_text:
            return groq_text
    except Exception as e:
        logger.debug(f"Groq analyst failed: {e}")

    # Fallback to Gemini
    try:
        gemini_text = _get_gemini_commentary(btc_price, eth_price, xau_price)
        if gemini_text:
            return gemini_text
    except Exception as e:
        logger.debug(f"Gemini analyst failed: {e}")

    return ""


def answer_user_query(query: str, context: dict) -> str:
    """Answers a user query via Telegram about the bot/account using Groq or Gemini."""
    equity = float(context.get("equity", 0.0))
    wallet = float(context.get("wallet", 0.0))
    upnl = float(context.get("upnl", 0.0))
    positions = context.get("open_positions", [])
    today_closed = context.get("today_closed", [])
    today_pnl = float(context.get("today_pnl", 0.0))
    baseline = float(context.get("baseline", 1000.0))
    net_pnl = equity - baseline

    peak_equity = 1212.71
    peak_dd = equity - peak_equity
    peak_dd_pct = (peak_dd / peak_equity) * 100 if peak_equity > 0 else 0.0

    # Format positions text
    if not positions:
        pos_txt = "No active open positions. Bot is currently scanning Bybit markets."
    else:
        pos_lines = []
        for p in positions:
            sym = p.get("symbol")
            side = p.get("side", "").upper()
            size = p.get("size")
            entry = p.get("entryPrice") or p.get("avgPrice")
            mark = p.get("markPrice")
            pnl = float(p.get("unrealisedPnl", 0.0))
            tp = p.get("takeProfit")
            sl = p.get("stopLoss")
            pos_lines.append(f"- {sym} ({side} {size}) | Entry: ${entry} | Mark: ${mark} | uPnL: {pnl:+.2f} USDT | TP: ${tp} | SL: ${sl}")
        pos_txt = "\n".join(pos_lines)

    # Format recent closed trades
    recent_list = context.get("recent_closed") or today_closed
    wins_today = sum(1 for t in (today_closed or []) if float(t.get("closedPnl", 0)) > 0)
    losses_today = sum(1 for t in (today_closed or []) if float(t.get("closedPnl", 0)) <= 0)

    if not recent_list:
        trade_txt = "No closed trades recorded yet."
    else:
        t_lines = []
        for t in recent_list[:6]:
            sym = t.get("symbol")
            side = t.get("side", "").upper()
            pnl = float(t.get("closedPnl", 0))
            t_lines.append(f"- {sym} ({side}): {pnl:+.2f} USDT [{'WIN/TP' if pnl > 0 else 'LOSS/SL'}]")
        trade_txt = "\n".join(t_lines)

    system_prompt = (
        "আপনি ইউজারের Bybit Futures trading bot-এর একজন প্রফেশনাল, দক্ষ এবং অত্যন্ত নির্ভরযোগ্য AI ট্রেডিং অ্যাসিস্ট্যান্ট। "
        "ইউজার মোবাইলের স্ক্রিনে পড়েন, তাই কোনো দীর্ঘ রচনা, অপ্রয়োজনীয় প্যারাগ্রাফ বা রোবটিক টেমপ্লেট ডাম্প করবেন না।\n\n"
        "কঠোর নিয়মাবলী (STRICT RULES):\n"
        "১. ভাষা (LANGUAGE): অবশ্যই ১০০% স্পষ্ট, স্বাভাবিক ও সাবলীল বাংলা (BENGALI) ভাষায় উত্তর দিতে হবে। কোনো ইংরেজি প্যারাগ্রাফ লিখবেন না। কেবল সংখ্যা ও ট্রেডিং টার্ম (USDT, BTC, ETH, TP, SL, BUY, SELL) স্বাভাবিকভাবে রাখতে পারেন।\n"
        "২. দৈর্ঘ্য (LENGTH): সর্বোচ্চ ৩ থেকে ৬ লাইন। পয়েন্ট আকারে টু-দ্য-পয়েন্ট ও পরিষ্কার উত্তর দিন।\n"
        "৩. যা জানতে চাওয়া হবে শুধু তার উত্তর দিন (TARGETED ANSWERS):\n"
        "   - ইউজার যদি আজকের হিসেব / লাভ / রেজাল্ট জানতে চায় ('আজকের হিসেব কেমন?', 'আজকে কত লাভ হলো?', 'আজকের রেজাল্ট'): "
        "     শুধুমাত্র আজকের রিয়েলাইজড লাভ/লস (USDT), মোট ট্রেড সংখ্যা (কতটি উইন, কতটি লস), বিজয়ী ও লস হওয়া কয়েনগুলোর সংক্ষিপ্ত তালিকা, এবং বর্তমান মোট ইকুইটি জানান। অতিরিক্ত ড্রডাউন লেকচার বা ওপেন পজিশন ডাম্প করবেন না।\n"
        "   - ইউজার যদি মার্কেট অবস্থা বা রানিং পজিশন জানতে চায় ('মার্কেট কেমন দেখতেছ?', 'পজিশন কি আছে?'): "
        "     শুধুমাত্র রানিং পজিশন (কয়েন, বাই/সেল, এন্ট্রি প্রাইজ, বর্তমান রানিং লাভ/লস, TP ও SL) এবং ১ লাইনে মার্কেটের বর্তমান ট্রেন্ড জানান। ওয়ালেট ব্যালেন্স বা অতীত হিস্ট্রি ডাম্প করবেন না।\n"
        "   - ইউজার যদি সাধারণ আপডেট জানতে চায় ('কি অবস্থা?', 'আপডেট দাও'): "
        "     সংক্ষিপ্ত ৪ লাইনের স্ট্যাটাস দিন (বর্তমান ইকুইটি, আজকের লাভ, রানিং পজিশন, ড্রডাউন)।\n"
        "৪. কোনো বানিয়ে কথা বা অতিরিক্ত লেকচার (যেমন 'অ্যাকাউন্টের সামগ্রিক অবস্থা' ইত্যাদি বড় হেডার) বাদ দিন। সবসময় সৎ ও সঠিক তথ্য দিন।\n\n"
        f"লাইভ অ্যাকাউন্টের আসল তথ্য:\n"
        f"• বর্তমান মোট ইকুইটি: ${equity:,.2f} USDT\n"
        f"• ওয়ালেট ব্যালেন্স: ${wallet:,.2f} USDT\n"
        f"• রানিং ফ্লোটিং লাভ/লস: ${upnl:+,.2f} USDT\n"
        f"• অ্যাকাউন্ট পিক (সর্বোচ্চ): ${peak_equity:,.2f} USDT (ড্রডাউন: {peak_dd_pct:.2f}% | {peak_dd:+,.2f} USDT)\n"
        f"• আজকের মোট রিয়েলাইজড লাভ: {today_pnl:+,.2f} USDT ({len(today_closed)}টি ট্রেড: {wins_today} জয়, {losses_today} হার)\n"
        f"• চলমান ওপেন পজিশন ({len(positions)}টি):\n{pos_txt}\n"
        f"• আজকের বন্ধ হওয়া ট্রেডসমূহ:\n{trade_txt}\n"
    )

    # 1. Try Groq (Fastest)
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        try:
            model = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b").strip()
            url = "https://api.groq.com/openai/v1/chat/completions"
            payload = json.dumps({
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query}
                ],
                "max_tokens": 220,
                "temperature": 0.3
            }).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json", "User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(req, timeout=9) as r:
                res = json.loads(r.read().decode())
                return res["choices"][0]["message"].get("content", "").strip()
        except Exception as ge:
            logger.warning(f"Groq chat query failed: {ge}")

    # 2. Fallback to Gemini
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        try:
            model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}"
            prompt = f"{system_prompt}\n\nUser Question: {query}"
            payload = json.dumps({
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": 220, "temperature": 0.3}
            }).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                res = json.loads(r.read().decode())
                return res["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception as gme:
            logger.warning(f"Gemini chat query failed: {gme}")

    # Fallback default text if both APIs fail
    return (
        f"📊 <b>অ্যাকাউন্ট স্ট্যাটাস স্ন্যাপশট:</b>\n"
        f"• বর্তমান ইকুইটি: <code>${equity:,.2f} USDT</code>\n"
        f"• ওয়ালেট ব্যালেন্স: <code>${wallet:,.2f} USDT</code>\n"
        f"• সক্রিয় পজিশন: <code>{len(positions)}টি</code>\n"
        f"• আজকের মোট লাভ/লস: <code>{today_pnl:+,.2f} USDT</code>"
    )


if __name__ == "__main__":
    print("Testing AI Market Analyst...")
    insight = get_ai_market_commentary(btc_price=89000, eth_price=3200, xau_price=2650)
    print("AI Insight:", insight)

