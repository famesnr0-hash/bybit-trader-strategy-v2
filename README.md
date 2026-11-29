# Bybit Autonomous Futures Trading Bot - Quantitative V2 (Dynamic Trailing Stop)

Autonomous futures trading bot for Bybit Linear USDT Perpetuals (Crypto & Gold) featuring **Quantitative Strategy V2: Dynamic Trailing Stop**.

## 🚀 Key Strategy Innovations (V2)
- **Dynamic Trailing Stop**: When open profit reaches `>= 1.5R`, automatically ratchets a trailing stop `1.0 * ATR` behind mark price.
- **Breakeven Protection**: When open profit reaches `1.0R`, stop loss moves to entry.
- **Fixed Risk Cap**: Strict $15 USDT max loss per trade (`MAX_RISK_DOLLARS=15.0`).
- **Closed-Candle Guard**: Evaluates setups strictly on confirmed, closed candles (`iloc[-2]`).
- **Consecutive Loss Cooldown**: Automatically pauses trading for 2 hours if 2 consecutive trades hit stop loss.
- **Dual Support**: Supports **Bybit Demo Trading API** and **Bybit Subaccounts**.

---

## 🛠️ Environment Variables (.env)

```env
# Mode Settings
BYBIT_DEMO=True          # Set True for Bybit Demo Trading, False for Subaccount/Live
BYBIT_TESTNET=False      # False

# Bybit Credentials (Demo or Subaccount)
BYBIT_API_KEY=your_bybit_api_key
BYBIT_API_SECRET=your_bybit_api_secret

# Risk Management
MAX_RISK_DOLLARS=15.0    # Strict risk cap per trade in USDT
DEFAULT_LEVERAGE=5       # Isolated margin leverage
TIMEFRAME=15             # 15m candle evaluation
TRADING_SYMBOLS=BTCUSDT,ETHUSDT,SOLUSDT,SUIUSDT,XAUUSDT

# Dashboard & Security
APP_PASSWORD=YourSecurePassword123!
FLASK_SECRET_KEY=generate_random_secret_here

# Telegram Notifications (Optional)
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=
```

---

## 🌐 1-Click Render Deployment
1. Connect this GitHub repository to [Render Dashboard](https://dashboard.render.com).
2. Render will automatically read `render.yaml` and configure the Web Service in **Frankfurt (EU)**.
3. Add your `BYBIT_API_KEY` and `BYBIT_API_SECRET` in the Environment Variables tab.
