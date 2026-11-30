#!/usr/bin/env python3
"""FastAPI Web Server for Render Keep-Alive, Public Kline Proxy & Pro Trading Terminal Dashboard.

Provides:
- Pro TradingView-Style Unified Layout: 100vh Single-Screen View (No Endless Scrolling)
- Integrated Volume Overlay: Volume histogram cleanly rendered on the bottom 20% of Candlestick chart
- Single Sub-Indicator Pane with Instant Pill Switcher: [ RSI (14) ] | [ MACD (12,26,9) ] | [ Hide ]
- Frame-Perfect Unbroken Indicator Lines: 250-bar warmup guarantee so indicator lines never truncate
- Live On-Chart Trade Markers: Solid Blue Entry, Dashed Emerald Take Profit, Dashed Rose Stop Loss
- Compact Live Open Position Table: Directly visible beneath the chart with real-time mark, entry, and PnL
- 6-Tab Slide-Over Drawer: Portfolio, Active Trade, Watchlist, Engine Safety, BTC & Gold Stats, Trading Journal
"""

import os
import sys
import json
import csv
import io
import time
import urllib.request
import urllib.parse
import hashlib
import hmac
from datetime import datetime, timezone
from collections import defaultdict
from fastapi import FastAPI, Response, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

# Add repo root and broker to sys.path
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
broker_dir = os.path.join(REPO_ROOT, "trader-broker")
if broker_dir not in sys.path:
    sys.path.insert(0, broker_dir)

# Load HTML template from templates/index.html
TEMPLATE_PATH = os.path.join(REPO_ROOT, "templates", "index.html")
HTML_TEMPLATE = ""
if os.path.exists(TEMPLATE_PATH):
    with open(TEMPLATE_PATH, "r", encoding="utf-8") as f:
        HTML_TEMPLATE = f.read()

app = FastAPI(title="Bybit Trading Bot Live Dashboard", docs_url=None, redoc_url=None)

# ---------------------------------------------------------------------------
# SECURE PASSWORD AUTHENTICATION CONFIGURATION
# ---------------------------------------------------------------------------
DASHBOARD_USERNAME = os.getenv("DASHBOARD_USERNAME", "admin").strip()
DASHBOARD_PASSWORD = os.getenv("DASHBOARD_PASSWORD", os.getenv("APP_PASSWORD", "Admin12345!")).strip()
AUTH_SECRET = os.getenv("AUTH_SECRET", os.getenv("AUTH_SALT", "bybit_terminal_auth_secret_key_2026")).strip()
SESSION_MAX_AGE_SECONDS = 7 * 24 * 3600  # 7 days

# Login rate limiting: Max 5 failed attempts per 5-minute sliding window per IP
LOGIN_RATE_LIMIT_MAX_ATTEMPTS = 5
LOGIN_RATE_LIMIT_WINDOW_SECONDS = 300
_login_failed_attempts = defaultdict(list)


def create_session_token(username: str) -> str:
    """Generates a cryptographically signed session token with embedded timestamp and expiration."""
    now_ts = int(time.time())
    exp_ts = now_ts + SESSION_MAX_AGE_SECONDS
    payload = f"{username}:{now_ts}:{exp_ts}"
    signature = hmac.new(
        AUTH_SECRET.encode("utf-8"),
        f"{payload}:{DASHBOARD_PASSWORD}".encode("utf-8"),
        hashlib.sha256
    ).hexdigest()
    return f"{payload}:{signature}"


def verify_session_token(token: str) -> tuple[bool, str]:
    """Validates session token signature, structure, and expiration."""
    if not token or not DASHBOARD_PASSWORD:
        return False, "Unconfigured password or missing token"
    parts = token.split(":")
    if len(parts) != 4:
        # Legacy static hash support for smooth migration
        legacy_expected = hashlib.sha256(f"{DASHBOARD_USERNAME}:{DASHBOARD_PASSWORD}:{AUTH_SECRET}".encode("utf-8")).hexdigest()
        if hmac.compare_digest(token, legacy_expected):
            return True, DASHBOARD_USERNAME
        return False, "Malformed token"
    
    username, issued_str, exp_str, sig = parts
    try:
        exp_ts = int(exp_str)
        now_ts = int(time.time())
        if now_ts > exp_ts:
            return False, "Session expired"
        
        expected_sig = hmac.new(
            AUTH_SECRET.encode("utf-8"),
            f"{username}:{issued_str}:{exp_str}:{DASHBOARD_PASSWORD}".encode("utf-8"),
            hashlib.sha256
        ).hexdigest()
        
        if not hmac.compare_digest(sig, expected_sig):
            return False, "Invalid signature"
            
        if username != DASHBOARD_USERNAME:
            return False, "Invalid user"
            
        return True, username
    except Exception as e:
        return False, f"Verification error: {e}"


def _get_client_ip(request: Request) -> str:
    """Extracts client real IP, accounting for reverse proxies (Render, Cloudflare, etc.)."""
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        return forwarded_for.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _is_rate_limited(ip: str) -> bool:
    """Checks if IP has exceeded failed login attempt threshold in sliding window."""
    now = time.time()
    cutoff = now - LOGIN_RATE_LIMIT_WINDOW_SECONDS
    _login_failed_attempts[ip] = [t for t in _login_failed_attempts[ip] if t > cutoff]
    return len(_login_failed_attempts[ip]) >= LOGIN_RATE_LIMIT_MAX_ATTEMPTS


def _record_failed_attempt(ip: str):
    """Records a failed login attempt timestamp for the IP."""
    now = time.time()
    _login_failed_attempts[ip].append(now)


def _reset_failed_attempts(ip: str):
    """Clears failed attempts on successful login."""
    _login_failed_attempts.pop(ip, None)


def _is_authenticated(request: Request) -> bool:
    """Validates session cookie, Bearer token, or HTTP Basic authentication."""
    if not DASHBOARD_PASSWORD:
        return False

    # 1. Check Session Cookie
    cookie_token = request.cookies.get("bybit_session")
    if cookie_token:
        valid, _ = verify_session_token(cookie_token)
        if valid:
            return True

    # 2. Check Authorization Header (Bearer or Basic)
    auth_header = request.headers.get("Authorization", "").strip()
    if auth_header.startswith("Bearer "):
        token = auth_header[7:].strip()
        valid, _ = verify_session_token(token)
        if valid or hmac.compare_digest(token, DASHBOARD_PASSWORD):
            return True
    elif auth_header.startswith("Basic "):
        import base64
        try:
            decoded = base64.b64decode(auth_header[6:].strip()).decode("utf-8")
            if ":" in decoded:
                u, p = decoded.split(":", 1)
                if (u == DASHBOARD_USERNAME or not u) and hmac.compare_digest(p, DASHBOARD_PASSWORD):
                    return True
        except Exception:
            pass

    return False


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    """Enforces authentication across all dashboard and data endpoints while exempting health checks."""
    path = request.url.path

    # Public whitelist: health check, ping, login page, logout, favicon
    if path in ("/healthz", "/ping", "/login", "/logout", "/favicon.ico"):
        return await call_next(request)

    if not _is_authenticated(request):
        # API or data download endpoints receive 401 JSON
        if path.startswith("/api/") or path.startswith("/download-"):
            return JSONResponse(
                {"error": "Unauthorized", "message": "Authentication required. Please log in at /login"},
                status_code=401,
                headers={"WWW-Authenticate": "Basic realm='Bybit Terminal'"}
            )
        # Web browser page requests are redirected to /login
        return RedirectResponse(url="/login", status_code=303)

    return await call_next(request)


LOGIN_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Sign In • Bybit Autonomous Terminal</title>
<link rel="icon" type="image/x-icon" href="/favicon.ico">
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background-color: #0c0d14;
    color: #d1d4dc;
    font-family: -apple-system, BlinkMacSystemFont, 'Trebuchet MS', Roboto, Ubuntu, sans-serif;
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 100vh;
    padding: 16px;
  }
  .login-card {
    background: #141722;
    border: 1px solid #242938;
    border-radius: 12px;
    width: 100%;
    max-width: 400px;
    padding: 36px 32px;
    box-shadow: 0 24px 48px rgba(0, 0, 0, 0.7);
  }
  .brand-header {
    text-align: center;
    margin-bottom: 28px;
  }
  .brand-logo {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 52px;
    height: 52px;
    border-radius: 12px;
    background: linear-gradient(135deg, #f59e0b 0%, #10b981 100%);
    box-shadow: 0 8px 20px rgba(245, 158, 11, 0.3);
    margin-bottom: 14px;
    font-size: 26px;
  }
  .brand-title {
    font-size: 18px;
    font-weight: 700;
    color: #f0f3fa;
    letter-spacing: -0.3px;
    margin-bottom: 6px;
  }
  .brand-sub {
    font-size: 12px;
    color: #787b86;
    letter-spacing: 0.5px;
    text-transform: uppercase;
  }
  .error-box {
    background: rgba(239, 68, 68, 0.12);
    border: 1px solid rgba(239, 68, 68, 0.4);
    color: #f87171;
    font-size: 12.5px;
    padding: 10px 14px;
    border-radius: 6px;
    margin-bottom: 20px;
    text-align: center;
  }
  .form-group {
    margin-bottom: 18px;
  }
  .form-label {
    display: block;
    font-size: 11.5px;
    font-weight: 600;
    color: #9aa0a6;
    margin-bottom: 6px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }
  .form-input {
    width: 100%;
    background: #1e222d;
    border: 1px solid #2a2e39;
    color: #f0f3fa;
    padding: 11px 14px;
    border-radius: 6px;
    font-size: 14px;
    outline: none;
    transition: border-color 0.2s, box-shadow 0.2s;
  }
  .form-input:focus {
    border-color: #2962ff;
    box-shadow: 0 0 0 3px rgba(41, 98, 255, 0.2);
  }
  .btn-submit {
    width: 100%;
    background: #2962ff;
    color: #ffffff;
    font-size: 13.5px;
    font-weight: 700;
    padding: 12px;
    border: none;
    border-radius: 6px;
    cursor: pointer;
    transition: background 0.2s, transform 0.1s;
    margin-top: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
  }
  .btn-submit:hover {
    background: #1e53e5;
  }
  .btn-submit:active {
    transform: scale(0.99);
  }
  .footer-note {
    text-align: center;
    font-size: 11px;
    color: #555b6d;
    margin-top: 24px;
  }
</style>
</head>
<body>
<div class="login-card">
  <div class="brand-header">
    <div class="brand-logo">⚡</div>
    <div class="brand-title">Bybit Autonomous Terminal</div>
    <div class="brand-sub">Protected Quantitative System</div>
  </div>
  {error_html}
  <form method="POST" action="/login">
    <div class="form-group">
      <label class="form-label" for="username">Username</label>
      <input type="text" id="username" name="username" class="form-input" value="admin" autocomplete="username" required>
    </div>
    <div class="form-group">
      <label class="form-label" for="password">Password</label>
      <input type="password" id="password" name="password" class="form-input" placeholder="••••••••••••" autocomplete="current-password" autofocus required>
    </div>
    <button type="submit" class="btn-submit">
      <span>🔒 Sign In to Terminal</span>
    </button>
  </form>
  <div class="footer-note">End-to-End Encrypted Session • Cookie Active 30 Days</div>
</div>
</body>
</html>
"""


@app.get("/login", response_class=HTMLResponse)
def login_get(request: Request):
    """Renders the secure dark-mode login page."""
    if _is_authenticated(request):
        return RedirectResponse(url="/", status_code=303)
    return LOGIN_HTML.replace("{error_html}", "")


@app.post("/login", response_class=HTMLResponse)
async def login_post(request: Request):
    """Handles authentication submission, setting secure cookie on success with rate limiting."""
    client_ip = _get_client_ip(request)
    if _is_rate_limited(client_ip):
        err = '<div class="error-box">🚨 Too many failed login attempts. Please wait 5 minutes before trying again.</div>'
        return HTMLResponse(content=LOGIN_HTML.replace("{error_html}", err), status_code=429)

    username = ""
    password = ""
    try:
        content_type = request.headers.get("content-type", "")
        if "application/json" in content_type:
            body = await request.json()
            username = body.get("username", "").strip()
            password = body.get("password", "").strip()
        else:
            try:
                form = await request.form()
                username = form.get("username", "").strip()
                password = form.get("password", "").strip()
            except Exception:
                body_bytes = await request.body()
                parsed = urllib.parse.parse_qs(body_bytes.decode("utf-8"))
                username = parsed.get("username", [""])[0].strip()
                password = parsed.get("password", [""])[0].strip()
    except Exception:
        pass

    user_ok = (username == DASHBOARD_USERNAME) or (not username and DASHBOARD_PASSWORD and hmac.compare_digest(password, DASHBOARD_PASSWORD))
    pass_ok = bool(DASHBOARD_PASSWORD) and hmac.compare_digest(password, DASHBOARD_PASSWORD)

    if user_ok and pass_ok:
        _reset_failed_attempts(client_ip)
        token = create_session_token(username or DASHBOARD_USERNAME)
        is_https = (
            request.headers.get("x-forwarded-proto", "").lower() == "https"
            or request.url.scheme == "https"
            or bool(os.getenv("RENDER"))
            or os.getenv("ENVIRONMENT") == "production"
        )
        resp = RedirectResponse(url="/", status_code=303)
        resp.set_cookie(
            key="bybit_session",
            value=token,
            max_age=SESSION_MAX_AGE_SECONDS,
            httponly=True,
            secure=is_https,
            samesite="lax",
            path="/"
        )
        return resp

    _record_failed_attempt(client_ip)
    attempts_left = max(0, LOGIN_RATE_LIMIT_MAX_ATTEMPTS - len(_login_failed_attempts[client_ip]))
    err = f'<div class="error-box">⚠️ Invalid username or password. ({attempts_left} attempts remaining before temporary lockout)</div>'
    return HTMLResponse(content=LOGIN_HTML.replace("{error_html}", err), status_code=401)


@app.get("/logout")
def logout():
    """Logs the user out by clearing session cookie."""
    resp = RedirectResponse(url="/login", status_code=303)
    resp.delete_cookie(key="bybit_session", path="/")
    return resp


_broker_instance = None


def get_broker():
    """Lazily initializes Bybit broker once to fetch account data."""
    global _broker_instance
    if _broker_instance is not None:
        return _broker_instance

    api_key = os.getenv("BYBIT_API_KEY", "").strip()
    api_secret = os.getenv("BYBIT_API_SECRET", "").strip()
    is_testnet = os.getenv("BYBIT_TESTNET", "False").strip().lower() in ("true", "1", "yes")
    is_demo = os.getenv("BYBIT_DEMO", "True").strip().lower() in ("true", "1", "yes")

    if not api_key or not api_secret:
        return None

    try:
        from ticket import BybitBroker
        _broker_instance = BybitBroker(
            api_key=api_key,
            api_secret=api_secret,
            testnet=is_testnet,
            demo=is_demo
        )
        return _broker_instance
    except Exception as e:
        print(f"Error initializing broker for web dashboard: {e}", file=sys.stderr)
        return None


def fetch_live_tickers():
    """Fetches real-time Bybit linear 24h ticker data for active watchlist assets."""
    try:
        url = "https://api.bybit.com/v5/market/tickers?category=linear"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5) as res:
            d = json.loads(res.read().decode())
            target_syms = {"BTCUSDT", "XAUUSDT", "ETHUSDT", "SOLUSDT", "SUIUSDT", "DOGEUSDT"}
            return {
                t["symbol"]: t for t in d.get("result", {}).get("list", [])
                if t.get("symbol") in target_syms
            }
    except Exception as e:
        print(f"Error fetching tickers: {e}", file=sys.stderr)
        return {}


def get_dashboard_data():
    """Fetches real-time equity, positions, tickers, and separated closed trades from Bybit."""
    broker = get_broker()
    tickers = fetch_live_tickers()
    if not broker:
        return {
            "equity": 0.0,
            "wallet": 0.0,
            "upnl": 0.0,
            "positions": [],
            "closed_trades": [],
            "today_closed": [],
            "tickers": tickers,
            "status": "Broker not configured"
        }

    try:
        balance_info = broker.get_wallet_balance()
        equity = float(balance_info.get("totalEquity", balance_info.get("equity", 0.0)))
        wallet = float(balance_info.get("walletBalance", balance_info.get("wallet", 0.0)))
        upnl = float(balance_info.get("unrealisedPnl", balance_info.get("upnl", 0.0)))

        positions = broker.get_positions()
        closed_trades = []
        try:
            resp = broker.session.get_closed_pnl(category="linear", limit=100)
            closed_trades = resp.get("result", {}).get("list", [])
        except Exception as ce:
            print(f"Error fetching closed trades: {ce}", file=sys.stderr)

        today_midnight = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        today_closed = [
            t for t in closed_trades
            if (int(t.get("updatedTime", 0)) / 1000) >= today_midnight
        ]

        return {
            "equity": equity,
            "wallet": wallet,
            "upnl": upnl,
            "positions": positions,
            "closed_trades": closed_trades,
            "today_closed": today_closed,
            "tickers": tickers,
            "status": "Online"
        }
    except Exception as e:
        return {
            "equity": 0.0,
            "wallet": 0.0,
            "upnl": 0.0,
            "positions": [],
            "closed_trades": [],
            "today_closed": [],
            "tickers": tickers,
            "status": f"Error: {e}"
        }


@app.api_route("/ping", methods=["GET", "HEAD"])
def ping():
    """Ultra-lightweight keep-alive ping for cron-job.org (4 bytes)."""
    return "pong"


@app.api_route("/healthz", methods=["GET", "HEAD"])
def healthz():
    """Health check for Render keep-alive."""
    return {"status": "ok"}


@app.get("/api/kline")
def get_kline(symbol: str = "BTCUSDT", interval: str = "15", limit: int = 250):
    """Fetches public Bybit linear klines and formats for Lightweight Charts.
    Fetches 250 bars so that indicator warmups (EMA, RSI, MACD) complete fully,
    preventing any premature truncation or cutoff on the right edge.
    """
    clean_sym = symbol.strip().upper()
    url = f"https://api.bybit.com/v5/market/kline?category=linear&symbol={clean_sym}&interval={interval}&limit={limit}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as res:
            d = json.loads(res.read().decode())
            klines = d.get("result", {}).get("list", [])
            formatted = []
            for k in reversed(klines):
                formatted.append({
                    "time": int(k[0]) // 1000,
                    "open": float(k[1]),
                    "high": float(k[2]),
                    "low": float(k[3]),
                    "close": float(k[4]),
                    "volume": float(k[5])
                })
            return JSONResponse(content={"symbol": clean_sym, "interval": interval, "candles": formatted})
    except Exception as e:
        return JSONResponse(content={"symbol": clean_sym, "candles": [], "error": str(e)}, status_code=500)


@app.get("/download-executions")
def download_executions():
    """Direct one-click download of all execution fills from Bybit Demo."""
    broker = get_broker()
    all_execs = []
    if broker:
        cursor = None
        for _ in range(10):
            kwargs = {'category': 'linear', 'limit': 100}
            if cursor:
                kwargs['cursor'] = cursor
            resp = broker.session.get_executions(**kwargs)
            lst = resp.get('result', {}).get('list', [])
            if not lst:
                break
            all_execs.extend(lst)
            cursor = resp.get('result', {}).get('nextPageCursor')
            if not cursor:
                break

    all_execs.sort(key=lambda x: int(x.get('execTime', 0)))

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Execution_ID", "Order_ID", "Time_UTC", "Symbol", "Side",
        "Order_Type", "Exec_Price", "Exec_Qty", "Exec_Value_USDT", "Fee_Paid_USDT"
    ])
    for e in all_execs:
        ts = int(e.get("execTime", 0)) / 1000
        dt_str = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S") if ts else ""
        writer.writerow([
            e.get("execId", ""),
            e.get("orderId", ""),
            dt_str,
            e.get("symbol", ""),
            e.get("side", ""),
            e.get("orderType", ""),
            e.get("execPrice", ""),
            e.get("execQty", ""),
            e.get("execValue", ""),
            e.get("execFee", "")
        ])

    csv_content = output.getvalue()
    filename = f"bybit_all_executions_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv"
    return Response(
        content=csv_content,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


@app.get("/download-journal")
def download_journal():
    """Direct one-click download of all closed trades from Bybit as CSV."""
    data = get_dashboard_data()
    closed = data.get("closed_trades", [])

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Order_ID", "Time_UTC", "Symbol", "Position_Side", "Closing_Order_Side", "Qty",
        "Avg_Entry_Price", "Avg_Exit_Price", "Closed_PnL_USDT",
        "Entry_Value", "Exit_Value", "Leverage"
    ])

    for t in closed:
        ts = int(t.get("updatedTime", 0)) / 1000
        dt_str = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S") if ts else ""
        closing_side = t.get("side", "").upper()
        pos_side = "SHORT" if closing_side == "BUY" else "LONG"
        writer.writerow([
            t.get("orderId", ""),
            dt_str,
            t.get("symbol", ""),
            pos_side,
            closing_side,
            t.get("closedSize", ""),
            t.get("avgEntryPrice", ""),
            t.get("avgExitPrice", ""),
            t.get("closedPnl", ""),
            t.get("cumEntryValue", ""),
            t.get("cumExitValue", ""),
            f"{t.get('leverage', 5)}x"
        ])

    csv_content = output.getvalue()
    filename = f"bybit_trading_journal_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv"
    return Response(
        content=csv_content,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


@app.get("/download-daily-ledger")
def download_daily_ledger():
    """Direct one-click download of Day-Wise Ledger summary as CSV."""
    data = get_dashboard_data()
    closed = data.get("closed_trades", [])

    daily_groups = defaultdict(list)
    for t in closed:
        ts = int(t.get("updatedTime", 0)) / 1000
        d_key = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d") if ts else "Unknown"
        daily_groups[d_key].append(t)

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Date", "Total_Trades", "TP_Count", "SL_Count", "BE_Count",
        "Gross_Inflow_USDT", "Gross_Outflow_USDT", "Net_PnL_USDT"
    ])

    for d_str in sorted(daily_groups.keys(), reverse=True):
        d_trades = daily_groups[d_str]
        tp_cnt = sum(1 for t in d_trades if float(t.get("closedPnl", 0)) > 1.5)
        sl_cnt = sum(1 for t in d_trades if float(t.get("closedPnl", 0)) < -1.5)
        be_cnt = sum(1 for t in d_trades if -1.5 <= float(t.get("closedPnl", 0)) <= 1.5)
        gw = sum(float(t.get("closedPnl", 0)) for t in d_trades if float(t.get("closedPnl", 0)) > 0)
        gl = sum(abs(float(t.get("closedPnl", 0))) for t in d_trades if float(t.get("closedPnl", 0)) < 0)
        net_pnl = gw - gl
        writer.writerow([
            d_str, len(d_trades), tp_cnt, sl_cnt, be_cnt,
            f"{gw:.2f}", f"{gl:.2f}", f"{net_pnl:.2f}"
        ])

    csv_content = output.getvalue()
    filename = f"bybit_daily_ledger_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv"
    return Response(
        content=csv_content,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


@app.get("/download-ai-predictions")
def download_ai_predictions():
    """Direct one-click download of all AI Trade Advisor predictions as CSV."""
    import journal
    predictions = journal.get_recent_ai_predictions(limit=1000)
    
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "ID", "Timestamp_UTC", "Symbol", "Side", "Entry_Price", "Current_Price",
        "Cur_R", "Action_ID", "Action_Name", "Action_Short", "Confidence_Pct",
        "Rationale", "Inference_Mode"
    ])
    for p in predictions:
        writer.writerow([
            p.get("id"), p.get("timestamp"), p.get("symbol"), p.get("side"),
            f"{float(p.get('entry_price', 0)):.4f}", f"{float(p.get('current_price', 0)):.4f}",
            f"{float(p.get('cur_r', 0)):.2f}", p.get("action_id"), p.get("action_name"),
            p.get("action_short"), f"{float(p.get('confidence', 0)):.1f}",
            p.get("rationale"), p.get("inference_mode")
        ])
    
    csv_content = output.getvalue()
    filename = f"bybit_ai_predictions_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv"
    return Response(
        content=csv_content,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
@app.get("/journal", response_class=HTMLResponse)
def index():
    """Single-Screen Pro Trading Terminal with Integrated Volume, Sub-Indicator Switcher & Slide-Over Drawer."""
    global HTML_TEMPLATE
    if not HTML_TEMPLATE and os.path.exists(TEMPLATE_PATH):
        with open(TEMPLATE_PATH, "r", encoding="utf-8") as f:
            HTML_TEMPLATE = f.read()

    data = get_dashboard_data()
    equity = data.get("equity", 0.0)
    wallet = data.get("wallet", 0.0)
    upnl = data.get("upnl", 0.0)
    positions = data.get("positions", [])
    closed_trades = data.get("closed_trades", [])
    today_closed = data.get("today_closed", [])
    tickers = data.get("tickers", {})

    # All-Time calculations
    all_time_wins = sum(1 for t in closed_trades if float(t.get("closedPnl", 0)) > 0)
    all_time_total = len(closed_trades)
    all_time_losses = all_time_total - all_time_wins
    all_time_win_rate = (all_time_wins / all_time_total * 100) if all_time_total else 0.0
    all_time_realized_pnl = sum(float(t.get("closedPnl", 0)) for t in closed_trades)

    starting_cap = float(os.getenv("STARTING_CAPITAL", "1000.0"))
    total_net_gain = equity - starting_cap
    total_roi_pct = (total_net_gain / starting_cap * 100) if starting_cap else 0.0

    # Today's separated calculations (since 00:00 UTC)
    today_wins = sum(1 for t in today_closed if float(t.get("closedPnl", 0)) > 0)
    today_total = len(today_closed)
    today_losses = today_total - today_wins
    today_win_rate = (today_wins / today_total * 100) if today_total else 0.0
    today_realized_pnl = sum(float(t.get("closedPnl", 0)) for t in today_closed)
    today_roi_pct = (today_realized_pnl / starting_cap * 100) if starting_cap else 0.0

    today_pnl_color = "#10b981" if today_realized_pnl >= 0 else "#ef4444"
    upnl_color = "#10b981" if upnl >= 0 else "#ef4444"
    net_gain_color = "#10b981" if total_net_gain >= 0 else "#ef4444"

    # Positions mapping for JavaScript chart overlay & markers
    pos_map = {}
    active_syms = set()
    for p in positions:
        sym = p.get("symbol")
        active_syms.add(sym)
        p_entry = float(p.get("entryPrice", 0))
        p_mark = float(p.get("markPrice", 0))
        p_side = p.get("side", "BUY")

        # Evaluate AI Trade Advisor (Shadow Mode)
        ai_adv_data = None
        try:
            import ai_trade_advisor
            adv = ai_trade_advisor.get_latest_advice(sym)
            if not adv:
                adv = ai_trade_advisor.evaluate_open_position(sym, p_side, p_entry, p_mark)
            if adv:
                ai_adv_data = {
                    "action_id": adv["action_id"],
                    "action_name": adv["action_name"],
                    "action_short": adv["action_short"],
                    "confidence": round(adv["confidence"], 1),
                    "rationale": adv["rationale"],
                    "cur_r": round(adv["cur_r"], 2)
                }
        except Exception:
            pass

        pos_map[sym] = {
            "side": p_side,
            "size": p.get("size"),
            "entry": p_entry,
            "mark": p_mark,
            "tp": float(p.get("takeProfit", 0)) if p.get("takeProfit") else 0.0,
            "sl": float(p.get("stopLoss", 0)) if p.get("stopLoss") else 0.0,
            "liq": float(p.get("liqPrice", 0)) if p.get("liqPrice") else 0.0,
            "pnl": float(p.get("unrealisedPnl", 0)),
            "ai_advice": ai_adv_data
        }
    pos_map_json = json.dumps(pos_map)

    # 1. Build Compact Live Positions Table (TradingView / Binance style)
    pos_rows_html = ""
    if not positions:
        pos_rows_html = """
        <tr>
            <td colspan="9" style="text-align:center; padding: 14px; color: #64748b; font-size:12px;">
                ⚡ No open positions. Bot is scanning BTC, ETH, SOL, SUI, XAU for high-probability setups (1.5x ATR, R:R 2.0).
            </td>
        </tr>
        """
    else:
        for p in positions:
            side = p.get("side", "").upper()
            is_long = side in ("BUY", "LONG")
            side_badge = f"<span class='pos-pill {'pill-buy' if is_long else 'pill-sell'}'>{side}</span>"
            p_upnl = float(p.get("unrealisedPnl", 0.0))
            p_upnl_color = "#10b981" if p_upnl >= 0 else "#ef4444"
            p_upnl_bg = "rgba(16, 185, 129, 0.12)" if p_upnl >= 0 else "rgba(239, 68, 68, 0.12)"
            liq = f"${float(p.get('liqPrice', 0)):,.2f}" if p.get("liqPrice") else "Safe"
            entry_p = float(p.get('entryPrice', 0))
            mark_p = float(p.get('markPrice', 0))
            tp_p = float(p.get('takeProfit', 0))
            sl_p = float(p.get('stopLoss', 0))

            tp_diff_pct = ((tp_p - entry_p) / entry_p * 100) if entry_p and tp_p else 0.0
            sl_diff_pct = ((sl_p - entry_p) / entry_p * 100) if entry_p and sl_p else 0.0
            if not is_long:
                tp_diff_pct = -tp_diff_pct
                sl_diff_pct = -sl_diff_pct

            pos_rows_html += f"""
            <tr class="pos-row" onclick="switchSymbol('{p.get('symbol')}', null)">
                <td><strong style="color:#38bdf8; font-size:12.5px;">#{p.get('symbol')}</strong></td>
                <td>{side_badge}</td>
                <td style="font-weight:600; font-size:12px;">{p.get('size')}</td>
                <td style="font-size:12px;">${entry_p:,.2f}</td>
                <td style="color:#f8fafc; font-weight:700; font-size:12px;">${mark_p:,.2f}</td>
                <td>
                    <span style="background:{p_upnl_bg}; color:{p_upnl_color}; padding:2px 7px; border-radius:4px; font-weight:800; font-size:12px;">
                        {p_upnl:+,.2f} USDT
                    </span>
                </td>
                <td style="color:#34d399; font-size:11.5px; font-weight:600;">${tp_p:,.2f} <span style="font-size:10px;">({tp_diff_pct:+.1f}%)</span></td>
                <td style="color:#f87171; font-size:11.5px; font-weight:600;">${sl_p:,.2f} <span style="font-size:10px;">({sl_diff_pct:+.1f}%)</span></td>
                <td style="color:#94a3b8; font-size:11px;">{liq}</td>
            </tr>
            """

    # 2. Build Day-Wise Ledger for Drawer
    daily_groups = defaultdict(list)
    for t in closed_trades:
        ts = int(t.get("updatedTime", 0)) / 1000
        d_key = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d") if ts else "Unknown"
        daily_groups[d_key].append(t)

    all_tp = all_sl = all_be = 0
    all_gw = all_gl = 0.0
    daily_ledger_rows_html = ""

    if not daily_groups:
        daily_ledger_rows_html = "<tr><td colspan='4' style='text-align:center; padding:14px; color:#787b86;'>No daily trading data available yet.</td></tr>"
    else:
        for d_str in sorted(daily_groups.keys(), reverse=True):
            d_trades = daily_groups[d_str]
            tp_cnt = sum(1 for t in d_trades if float(t.get("closedPnl", 0)) > 1.5)
            sl_cnt = sum(1 for t in d_trades if float(t.get("closedPnl", 0)) < -1.5)
            be_cnt = sum(1 for t in d_trades if -1.5 <= float(t.get("closedPnl", 0)) <= 1.5)
            gw = sum(float(t.get("closedPnl", 0)) for t in d_trades if float(t.get("closedPnl", 0)) > 0)
            gl = sum(abs(float(t.get("closedPnl", 0))) for t in d_trades if float(t.get("closedPnl", 0)) < 0)
            net_pnl = gw - gl
            all_tp += tp_cnt
            all_sl += sl_cnt
            all_be += be_cnt
            all_gw += gw
            all_gl += gl

            net_color = "#089981" if net_pnl >= 0 else "#f23645"
            badge_bg = "#08998122" if net_pnl >= 0 else "#f2364522"
            badge_color = "#089981" if net_pnl >= 0 else "#f23645"
            badge_border = "#08998144" if net_pnl >= 0 else "#f2364544"
            day_badge = f"<span style='background:{badge_bg}; color:{badge_color}; border:1px solid {badge_border}; padding:1px 5px; border-radius:3px; font-weight:700; font-size:9.5px;'>{'PROFIT' if net_pnl>=0 else 'LOSS'}</span>"

            try:
                display_date = datetime.strptime(d_str, "%Y-%m-%d").strftime("%b %d")
            except:
                display_date = d_str

            be_str = f" / {be_cnt} BE" if be_cnt else ""

            daily_ledger_rows_html += f"""
            <tr style="border-bottom: 1px solid #1e222d;">
                <td style="padding:6px 4px; font-weight:700; color:#f0f3fa; font-size:11px; white-space:nowrap;">
                    <div>{display_date}</div>
                    <div style="font-size:9.5px; color:#787b86; font-weight:500;">{len(d_trades)} trade{'s' if len(d_trades)!=1 else ''}</div>
                </td>
                <td style="padding:6px 4px; text-align:center; font-size:10px; white-space:nowrap;">
                    <span style="color:#089981; font-weight:700;">{tp_cnt} TP</span>
                    <span style="color:#787b86;"> / </span>
                    <span style="color:#f23645; font-weight:700;">{sl_cnt} SL</span>
                    <span style="color:#787b86;">{be_str}</span>
                </td>
                <td style="padding:6px 4px; text-align:right; font-size:10px; white-space:nowrap;">
                    <div style="color:#089981; font-weight:600;">+${gw:,.2f}</div>
                    <div style="color:#f23645; font-weight:600;">-${gl:,.2f}</div>
                </td>
                <td style="padding:6px 4px; text-align:right; white-space:nowrap;">
                    <div style="color:{net_color}; font-size:11.5px; font-weight:800;">{net_pnl:+,.2f}</div>
                    <div style="margin-top:2px;">{day_badge}</div>
                </td>
            </tr>
            """

    all_net_pnl = all_gw - all_gl
    all_net_color = "#089981" if all_net_pnl >= 0 else "#f23645"
    all_trades_count = len(closed_trades)

    # 3. Build Individual Closed Trades Table for Drawer
    closed_rows_html = ""
    if not closed_trades:
        closed_rows_html = "<tr><td colspan='4' style='text-align:center; padding: 14px; color: #787b86;'>No closed trades recorded yet.</td></tr>"
    else:
        for t in closed_trades[:35]:
            ts = int(t.get("updatedTime", 0)) / 1000
            dt_str = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%m-%d %H:%M") if ts else "-"
            sym = t.get("symbol", "").replace("USDT", "")
            closing_side = t.get("side", "").upper()
            # In Bybit v5 closed_pnl, 'side' is the closing order:
            # closing order BUY means original position was SHORT; closing order SELL means original was LONG.
            pos_side = "SHORT" if closing_side == "BUY" else "LONG"
            is_long = pos_side == "LONG"
            side_badge = f"<span style='background:{'#08998122' if is_long else '#f2364522'}; color:{'#089981' if is_long else '#f23645'}; border:1px solid {'#08998144' if is_long else '#f2364544'}; padding:1px 4px; border-radius:3px; font-size:9.5px; font-weight:700;'>{pos_side}</span>"
            pnl = float(t.get("closedPnl", 0))
            pnl_color = "#089981" if pnl > 0 else "#f23645"

            if pnl > 1.5:
                tag = "<span style='background:#08998122; color:#089981; border:1px solid #08998144; padding:1px 4px; border-radius:3px; font-weight:700; font-size:9.5px;'>TP</span>"
            elif pnl < -1.5:
                tag = "<span style='background:#f2364522; color:#f23645; border:1px solid #f2364544; padding:1px 4px; border-radius:3px; font-weight:700; font-size:9.5px;'>SL</span>"
            else:
                tag = "<span style='background:#1e293b; color:#787b86; border:1px solid #334155; padding:1px 4px; border-radius:3px; font-weight:700; font-size:9.5px;'>BE</span>"

            closed_rows_html += f"""
            <tr style="border-bottom: 1px solid #1e222d;">
                <td style='padding:5px 4px; color:#787b86; font-size:10px; white-space:nowrap;'>{dt_str}</td>
                <td style='padding:5px 4px; white-space:nowrap;'><strong style='color:#f0f3fa; font-size:11px;'>{sym}</strong> {side_badge}</td>
                <td style='padding:5px 4px; text-align:right; color:{pnl_color}; font-weight:800; font-size:11px; white-space:nowrap;'>{pnl:+,.2f}</td>
                <td style='padding:5px 4px; text-align:center;'>{tag}</td>
            </tr>
            """

    # Watchlist items for Top Bar and Drawer
    watchlist_symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "SUIUSDT", "XAUUSDT"]
    for asym in active_syms:
        if asym not in watchlist_symbols and asym not in ("1000PEPEUSDT", "PEPEUSDT"):
            watchlist_symbols.insert(-1, asym)

    symbol_tabs_html = ""
    for ws in watchlist_symbols:
        active_cls = "active" if ws == "BTCUSDT" else ""
        dname = "🥇 Gold" if ws == "XAUUSDT" else ws.replace("USDT", "")
        symbol_tabs_html += f'<button class="sym-pill {active_cls}" onclick="switchSymbol(\'{ws}\', this)">{dname}</button>\n'

    watchlist_rows_html = ""
    for ws in watchlist_symbols:
        is_active = ws in active_syms
        badge_style = "background:#065f46; color:#34d399;" if is_active else "background:#1e293b; color:#94a3b8;"
        badge_txt = "ACTIVE" if is_active else "SCANNING"
        t_data = tickers.get(ws, {})
        last_price = float(t_data.get("lastPrice", 0))
        chg_pcnt = float(t_data.get("price24hPcnt", 0)) * 100
        chg_color = "#34d399" if chg_pcnt >= 0 else "#ef4444"
        display_name = "🥇 XAU (Gold)" if ws == "XAUUSDT" else ws

        active_cls = "active" if ws == "BTCUSDT" else ""
        watchlist_rows_html += f"""
        <tr class="{active_cls}" data-sym="{ws}" onclick="switchSymbol('{ws}', this)">
            <td>
                <div style="font-weight:700; color:#f0f3fa; font-size:12px;">{display_name}</div>
                <div style="font-size:10px; color:#787b86;">Bybit Perp</div>
            </td>
            <td style="text-align:right; font-weight:700; font-size:12px; color:#f0f3fa;">${last_price:,.2f}</td>
            <td style="text-align:right; font-weight:700; font-size:11.5px; color:{chg_color};">{chg_pcnt:+.2f}%</td>
        </tr>
        """

    # BTC & Gold Stats Tickers for Drawer Tab 5
    btc_t = tickers.get("BTCUSDT", {})
    btc_last = float(btc_t.get("lastPrice", 66000.0))
    btc_chg = float(btc_t.get("price24hPcnt", 0)) * 100
    btc_high = float(btc_t.get("highPrice24h", 0))
    btc_low = float(btc_t.get("lowPrice24h", 0))
    btc_open = float(btc_t.get("prevPrice24h", 0))
    btc_vol = float(btc_t.get("volume24h", 0))
    btc_turnover = float(btc_t.get("turnover24h", 0)) / 1_000_000_000.0
    btc_diff = btc_last - btc_open
    btc_span = (btc_high - btc_low) if (btc_high - btc_low) > 0 else 1.0
    btc_day_pct = max(0.0, min(100.0, ((btc_last - btc_low) / btc_span) * 100.0))

    xau_t = tickers.get("XAUUSDT", {})
    xau_last = float(xau_t.get("lastPrice", 3850.0))
    xau_chg = float(xau_t.get("price24hPcnt", 0)) * 100
    xau_high = float(xau_t.get("highPrice24h", 0))
    xau_low = float(xau_t.get("lowPrice24h", 0))
    xau_open = float(xau_t.get("prevPrice24h", 0))
    xau_vol = float(xau_t.get("volume24h", 0))
    xau_turnover = float(xau_t.get("turnover24h", 0)) / 1_000_000.0
    xau_diff = xau_last - xau_open
    xau_span = (xau_high - xau_low) if (xau_high - xau_low) > 0 else 1.0
    xau_day_pct = max(0.0, min(100.0, ((xau_last - xau_low) / xau_span) * 100.0))

    # Active Position Sidebar Card (Dynamic, zero mock/dummy data)
    if positions:
        p0 = positions[0]
        sym0 = p0.get("symbol", "BTCUSDT")
        side0 = p0.get("side", "BUY").upper()
        is_buy0 = side0 in ("BUY", "LONG")
        entry0 = float(p0.get("entryPrice") or p0.get("avgPrice") or 0.0)
        mark0 = float(p0.get("markPrice") or 0.0)
        tp0 = float(p0.get("takeProfit") or 0.0)
        sl0 = float(p0.get("stopLoss") or 0.0)
        pnl0 = float(p0.get("unrealisedPnl") or 0.0)
        pnl_col0 = "#089981" if pnl0 >= 0 else "#f23645"

        active_badge_html = f'<span id="active_side_badge" class="pos-badge {"pos-buy" if is_buy0 else "pos-sell"}">{side0}</span>'
        active_pos_html = f"""
            <div class="panel-row"><span class="panel-lbl">Symbol</span><span class="panel-val" id="sb_sym" style="color:#2962ff; font-weight:800;">{sym0}</span></div>
            <div class="panel-row"><span class="panel-lbl">Entry Price</span><span class="panel-val" id="sb_entry">${entry0:,.2f}</span></div>
            <div class="panel-row"><span class="panel-lbl">Mark Price</span><span class="panel-val" id="sb_mark">${mark0:,.2f}</span></div>
            <div class="panel-row"><span class="panel-lbl">Take Profit</span><span class="panel-val" style="color:#089981;" id="sb_tp">${tp0:,.2f}</span></div>
            <div class="panel-row"><span class="panel-lbl">Stop Loss</span><span class="panel-val" style="color:#f23645;" id="sb_sl">${sl0:,.2f}</span></div>
            <div class="panel-row" style="margin-top:2px; padding-top:4px; border-top:1px solid #2a2e39;">
                <span class="panel-lbl">Unrealized PnL</span>
                <span class="panel-val" id="sb_upnl" style="font-size:13px; font-weight:800; color:{pnl_col0};">{pnl0:+,.2f} USDT</span>
            </div>
        """
    else:
        active_badge_html = '<span id="active_side_badge" class="pos-badge" style="background:#2a2e39; color:#787b86;">FLAT</span>'
        active_pos_html = """
            <div style="padding:16px 8px; text-align:center; color:#787b86; font-size:12px;">
                <span>⚡ No Active Open Positions</span><br>
                <span style="font-size:11px; color:#555b6d; margin-top:4px; display:inline-block;">Bot is actively scanning markets for setups.</span>
            </div>
        """

    replacements = {
        "__ACTIVE_SIDE_BADGE__": active_badge_html,
        "__ACTIVE_POS_HTML__": active_pos_html,
        "__EQUITY__": f"{equity:,.2f}",
        "__WALLET__": f"{wallet:,.2f}",
        "__UPNL__": f"{upnl:+,.2f}",
        "__UPNL_COLOR__": upnl_color,
        "__STARTING_CAP__": f"{starting_cap:,.2f}",
        "__TOTAL_NET_GAIN__": f"{total_net_gain:+,.2f}",
        "__TOTAL_ROI_PCT__": f"{total_roi_pct:+.2f}",
        "__NET_GAIN_COLOR__": net_gain_color,
        "__ALL_TIME_WINS__": str(all_time_wins),
        "__ALL_TIME_TOTAL__": str(all_time_total),
        "__ALL_TIME_LOSSES__": str(all_time_losses),
        "__ALL_TIME_WIN_RATE__": f"{all_time_win_rate:.1f}",
        "__TODAY_WINS__": str(today_wins),
        "__TODAY_TOTAL__": str(today_total),
        "__TODAY_LOSSES__": str(today_losses),
        "__TODAY_WIN_RATE__": f"{today_win_rate:.1f}",
        "__TODAY_REALIZED_PNL__": f"{today_realized_pnl:+,.2f}",
        "__TODAY_ROI_PCT__": f"{today_roi_pct:+.2f}",
        "__TODAY_PNL_COLOR__": today_pnl_color,
        "__POS_MAP_JSON__": pos_map_json,
        "__TICKERS_JSON__": json.dumps(tickers),
        "__POS_ROWS_HTML__": pos_rows_html,
        "__POS_COUNT__": str(len(positions)),
        "__DAILY_LEDGER_ROWS_HTML__": daily_ledger_rows_html,
        "__CLOSED_ROWS_HTML__": closed_rows_html,
        "__SYMBOL_TABS_HTML__": symbol_tabs_html,
        "__WATCHLIST_ROWS_HTML__": watchlist_rows_html,
        "__ALL_NET_PNL__": f"{all_net_pnl:+,.2f}",
        "__ALL_NET_COLOR__": all_net_color,
        "__ALL_TRADES_COUNT__": str(all_trades_count),
        "__ALL_TP__": str(all_tp),
        "__ALL_SL__": str(all_sl),
        "__ALL_BE__": str(all_be),
        "__ALL_GW__": f"{all_gw:,.2f}",
        "__ALL_GL__": f"{all_gl:,.2f}",
        "__BTC_LAST__": f"{btc_last:,.1f}",
        "__BTC_DIFF__": f"{btc_diff:+,.1f}",
        "__BTC_CHG__": f"{btc_chg:+.2f}",
        "__BTC_CHG_COLOR__": "#34d399" if btc_chg >= 0 else "#ef4444",
        "__BTC_LOW__": f"{btc_low:,.0f}",
        "__BTC_HIGH__": f"{btc_high:,.0f}",
        "__BTC_OPEN__": f"{btc_open:,.0f}",
        "__BTC_VOL__": f"{btc_vol:,.0f}",
        "__BTC_TURNOVER__": f"{btc_turnover:.2f}",
        "__BTC_DAY_PCT__": f"{btc_day_pct:.1f}",
        "__XAU_LAST__": f"{xau_last:,.2f}",
        "__XAU_DIFF__": f"{xau_diff:+,.2f}",
        "__XAU_CHG__": f"{xau_chg:+.2f}",
        "__XAU_CHG_COLOR__": "#34d399" if xau_chg >= 0 else "#ef4444",
        "__XAU_LOW__": f"{xau_low:,.2f}",
        "__XAU_HIGH__": f"{xau_high:,.2f}",
        "__XAU_OPEN__": f"{xau_open:,.2f}",
        "__XAU_VOL__": f"{xau_vol:,.0f}",
        "__XAU_TURNOVER__": f"{xau_turnover:.1f}",
        "__XAU_DAY_PCT__": f"{xau_day_pct:.1f}",
    }

    rendered_html = HTML_TEMPLATE
    for placeholder, val in replacements.items():
        rendered_html = rendered_html.replace(placeholder, str(val))

    return HTMLResponse(content=rendered_html)


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)
