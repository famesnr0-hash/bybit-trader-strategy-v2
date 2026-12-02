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


def _clean_llm_reply(text: str) -> str:
    """Removes <think>...</think> blocks and converts Markdown bold **x** to Telegram HTML <b>x</b>."""
    import re
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", cleaned)
    return cleaned or text.strip()


def answer_user_query(query: str, context: dict) -> str:
    """Answers a user query via Telegram about the bot, history, URLs, or live market using Groq or Gemini."""
    app_name = context.get("app_name", "Bybit Trading Bot")
    app_url = context.get("app_url", "https://bybit-autonomous-trader-uvut.onrender.com")
    login_user = context.get("login_user", "admin")
    login_pass = context.get("login_pass", "Admin12345!")
    is_v2 = context.get("is_v2", False)

    equity = float(context.get("equity", 0.0))
    wallet = float(context.get("wallet", 0.0))
    upnl = float(context.get("upnl", 0.0))
    positions = context.get("open_positions", [])
    today_closed = context.get("today_closed", [])
    recent_closed = context.get("recent_closed", [])
    today_pnl = float(context.get("today_pnl", 0.0))
    baseline = float(context.get("baseline", 1000.0))
    peak_equity = float(context.get("peak_equity", 1212.71))
    peak_dd = equity - peak_equity
    peak_dd_pct = (peak_dd / peak_equity) * 100 if peak_equity > 0 else 0.0
    risk_status = context.get("risk_status", "Active")

    s7 = context.get("stats_7d", {"count": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "pnl": 0.0})
    s15 = context.get("stats_15d", {"count": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "pnl": 0.0})
    s_all = context.get("stats_all", {"count": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "pnl": 0.0})

    # Format open positions
    if not positions:
        pos_txt = "None (0 open positions)"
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

    # Format detailed today's trades (with entry, exit, open/close BDT time, duration, PnL)
    wins_today = sum(1 for t in today_closed if float(t.get("pnl", t.get("closedPnl", 0))) > 0)
    losses_today = len(today_closed) - wins_today
    if not today_closed:
        today_txt = "No closed trades today (BDT)."
    else:
        t_lines = []
        for t in today_closed:
            pnl = float(t.get("pnl", t.get("closedPnl", 0)))
            res_tag = "WIN" if pnl > 0 else "LOSS"
            t_lines.append(
                f"- {t.get('symbol')} {t.get('pos_side', t.get('side'))} (Qty {t.get('qty')}): "
                f"Entry ${t.get('entry')} -> Exit ${t.get('exit')} | "
                f"Time: {t.get('open_bdt')} to {t.get('close_bdt')} (Duration: {t.get('duration')}) | "
                f"PnL: {pnl:+.2f} USDT [{res_tag}]"
            )
        today_txt = "\n".join(t_lines)

    # Format recent multi-day history (up to 20 trades)
    if not recent_closed:
        hist_txt = "No closed trade history."
    else:
        h_lines = []
        for t in recent_closed[:20]:
            pnl = float(t.get("pnl", t.get("closedPnl", 0)))
            h_lines.append(
                f"- {t.get('close_bdt', 'N/A')} | {t.get('symbol')} {t.get('pos_side', t.get('side'))}: "
                f"${t.get('entry')} -> ${t.get('exit')} ({t.get('duration')}) | PnL: {pnl:+.2f} USDT"
            )
        hist_txt = "\n".join(h_lines)

    # Format live market snapshot
    mkt = context.get("market_snapshot", [])
    if not mkt:
        mkt_txt = "Live market feed unavailable."
    else:
        m_lines = []
        for m in mkt:
            m_lines.append(
                f"- {m['symbol']}: Price ${m['price']:,.4f} | 24h: {m['chg_24h_pct']:+.2f}% | "
                f"15m Trend: {m['trend']} | RSI14: {m['rsi14']} | ADX14: {m['adx14']} ({m['regime']})"
            )
        mkt_txt = "\n".join(m_lines)

    strategy_desc = (
        "V2 Strategy: Gold (XAUUSDT) Mandatory + Flat Market Guard (ADX<20 chop filter) + Dynamic Trailing Stop (+1.5R) + Active XGBoost AI Trade Manager"
        if is_v2 else
        "V1 Main Strategy: Closed-candle EMA/RSI/Breakout + $15 max risk/trade + Dynamic Trailing Stop (+1.5R) + 2h Loss Cooldown + 5% Daily Circuit Breaker (No Flat Market Guard)"
    )

    system_prompt = (
        f"You are the official AI Assistant for '{app_name}'. Answer ONLY in natural, clear BENGALI (বাংলা), "
        "keeping trading terms/numbers (USDT, BTC, ETH, SOL, SUI, XAU, Entry, Exit, RSI, ADX, URL) readable.\n\n"
        "STRICT RULES:\n"
        "1. ANSWER EXACTLY WHAT THE USER ASKED using ONLY the verified data below. Never invent numbers.\n"
        "2. MARKET QUESTIONS (e.g., 'মার্কেট কেমন?', 'BTC/ETH/Gold অবস্থা কি?'): "
        "ONLY analyze the LIVE MARKET SNAPSHOT (prices, 24h %, Trend, RSI14, ADX14, Sideways Chop vs Trending). "
        "Do NOT mention how many trades the bot took or account balance unless asked.\n"
        "3. TRADE HISTORY / DURATION / ENTRY-EXIT QUESTIONS (e.g., 'কততে ওপেন/ক্লোজ হয়েছে', 'কতক্ষণ ছিল', '৭ দিন/১৫ দিন/ডে ১'): "
        "Give the exact list with Entry, Exit, Duration, BDT time, and exact PnL/Win-Rate from the data below.\n"
        "4. WHY LOSS / WHY NO TRADES: Explain honestly using actual data (e.g., ADX < 20 sideways chop / fakeouts, or Circuit Breaker / Cooldown status).\n"
        "5. APP URL / PASSWORD: Provide the exact Dashboard URL and credentials below.\n"
        "6. Formatting: Use clean Telegram HTML tags (<b>, <code>) or plain bullets. Do NOT output <think> tags.\n\n"
        f"=== APP & SYSTEM INFO ===\n"
        f"App: {app_name}\n"
        f"Dashboard URL: {app_url}\n"
        f"Login: Username={login_user} | Password={login_pass}\n"
        f"Strategy: {strategy_desc}\n"
        f"Bot State / Risk Guard: {risk_status}\n\n"
        f"=== ACCOUNT & MULTI-DAY PERFORMANCE ===\n"
        f"Current Equity: ${equity:,.2f} USDT | Wallet: ${wallet:,.2f} USDT | Floating uPnL: {upnl:+.2f} USDT\n"
        f"Baseline Capital: ${baseline:,.2f} USDT | Peak Equity: ${peak_equity:,.2f} USDT (Drawdown from peak: {peak_dd_pct:.2f}% / {peak_dd:+.2f} USDT)\n"
        f"Today (BDT): {today_pnl:+.2f} USDT ({len(today_closed)} trades: {wins_today}W / {losses_today}L)\n"
        f"Last 7 Days: {s7['pnl']:+.2f} USDT ({s7['count']} trades: {s7['wins']}W / {s7['losses']}L | WinRate: {s7['win_rate']}%)\n"
        f"Last 15 Days: {s15['pnl']:+.2f} USDT ({s15['count']} trades: {s15['wins']}W / {s15['losses']}L | WinRate: {s15['win_rate']}%)\n"
        f"Since Day 1 (Available History up to 150 trades): {s_all['pnl']:+.2f} USDT ({s_all['count']} trades: {s_all['wins']}W / {s_all['losses']}L | WinRate: {s_all['win_rate']}%)\n\n"
        f"=== OPEN POSITIONS ({len(positions)}) ===\n{pos_txt}\n\n"
        f"=== TODAY'S CLOSED TRADES (FULL DETAIL) ===\n{today_txt}\n\n"
        f"=== RECENT MULTI-DAY CLOSED TRADES (UP TO 20) ===\n{hist_txt}\n\n"
        f"=== LIVE MARKET SNAPSHOT (REAL-TIME BYBIT 15M) ===\n{mkt_txt}\n"
    )

    # 1. Try Groq (Primary)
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
                "max_tokens": 900,
                "temperature": 0.25
            }).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json", "User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(req, timeout=14) as r:
                res = json.loads(r.read().decode())
                reply = _clean_llm_reply(res["choices"][0]["message"].get("content", ""))
                if reply:
                    return reply
        except Exception as ge:
            logger.warning(f"Groq chat query failed: {ge}")

    # 2. Fallback to Gemini
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        try:
            model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}"
            prompt = f"{system_prompt}\n\nUser Question: {query}"
            payload = json.dumps({
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": 900, "temperature": 0.25}
            }).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=14) as r:
                res = json.loads(r.read().decode())
                reply = _clean_llm_reply(res["candidates"][0]["content"]["parts"][0]["text"])
                if reply:
                    return reply
        except Exception as gme:
            logger.warning(f"Gemini chat query failed: {gme}")

    return (
        f"📊 <b>{app_name} স্ট্যাটাস:</b>\n"
        f"• ইকুইটি: <code>${equity:,.2f} USDT</code> | আজকে: <code>{today_pnl:+,.2f} USDT</code>\n"
        f"• ৭ দিন: <code>{s7['pnl']:+,.2f} USDT</code> ({s7['wins']}W/{s7['losses']}L)\n"
        f"• ওপেন পজিশন: {len(positions)}টি | {risk_status}\n"
        f"• ড্যাশবোর্ড: {app_url}"
    )


if __name__ == "__main__":
    print("Testing AI Market Analyst...")
    insight = get_ai_market_commentary(btc_price=89000, eth_price=3200, xau_price=2650)
    print("AI Insight:", insight)

