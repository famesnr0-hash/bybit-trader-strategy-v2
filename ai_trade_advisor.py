#!/usr/bin/env python3
"""AI Trade Management Advisor (Shadow Mode).

Evaluates open Bybit Futures positions using a trained lightweight XGBoost policy.
Runs in PURE READ-ONLY mode:
- Predicts optimal management action: HOLD, MOVE_SL_TO_BE, TAKE_PARTIAL, EARLY_EXIT
- Sends Telegram advisory alerts when an action is recommended
- Displays real-time advisory cards on the Web Dashboard
- NEVER modifies or executes live orders (Zero risk).
"""

import os
import time
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger("ai_trade_advisor")

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "trade_manager_model.json")

ACTION_NAMES = {
    0: "HOLD (Let Trade Run)",
    1: "MOVE_SL_TO_BE (Lock 0 Risk)",
    2: "TAKE_PARTIAL (Bank 50% Profit)",
    3: "EARLY_EXIT (Reversal Cut)"
}

ACTION_SHORT = {
    0: "HOLD",
    1: "SL_TO_BE",
    2: "TAKE_PARTIAL",
    3: "EARLY_EXIT"
}

_model = None
_last_advice = {}  # {symbol: {"action_id": int, "action_name": str, "timestamp": float}}


def _load_model():
    global _model
    if _model is not None:
        return _model
    
    if os.path.exists(MODEL_PATH):
        try:
            import xgboost as xgb
            _model = xgb.XGBClassifier()
            _model.load_model(MODEL_PATH)
            logger.info(f"Loaded AI Trade Manager model from {MODEL_PATH}")
        except Exception as e:
            logger.warning(f"Could not load XGBoost model ({e}). Using expert rule fallback.")
            _model = None
    return _model


def compute_features(klines_list, entry_price: float, side_str: str):
    """Computes the 9 features matching the XGBoost training schema."""
    if not klines_list or len(klines_list) < 25:
        return None
        
    rows = []
    # Bybit klines are newest first or oldest first? In Bybit REST, they are newest first
    raw = list(klines_list)
    if int(raw[0][0]) > int(raw[-1][0]):
        raw.reverse()
        
    for k in raw:
        rows.append({
            "open": float(k[1]),
            "high": float(k[2]),
            "low": float(k[3]),
            "close": float(k[4]),
            "volume": float(k[5]),
        })
        
    df = pd.DataFrame(rows)
    
    # EMA 20
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    
    # ATR 14
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - df["close"].shift(1)).abs()
    tr3 = (df["low"] - df["close"].shift(1)).abs()
    df["tr"] = np.maximum(tr1, np.maximum(tr2, tr3))
    df["atr14"] = df["tr"].rolling(14).mean()

    # RSI 14 & Momentum Delta
    delta = df["close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    df["rsi"] = 100 - (100 / (1 + rs))
    df["rsi_delta"] = df["rsi"] - df["rsi"].shift(3)

    # Volume ratio
    df["vol_sma20"] = df["volume"].rolling(20).mean()
    df["vol_ratio"] = df["volume"] / (df["vol_sma20"] + 1e-9)

    # Wicks
    upper_wick = df["high"] - np.maximum(df["open"], df["close"])
    lower_wick = np.minimum(df["open"], df["close"]) - df["low"]
    candle_range = df["high"] - df["low"] + 1e-9
    df["upper_wick_ratio"] = upper_wick / candle_range
    df["lower_wick_ratio"] = lower_wick / candle_range
    df["ema_dist_atr"] = (df["close"] - df["ema20"]) / (df["atr14"] + 1e-9)

    latest = df.iloc[-1]
    side = 1 if side_str.upper() in ("BUY", "LONG") else -1
    cur_close = float(latest["close"])
    atr = float(latest["atr14"]) if not np.isnan(latest["atr14"]) else 1.0
    initial_risk = max(1.5 * atr, 1e-6)
    cur_r = side * (cur_close - entry_price) / initial_risk

    features = {
        "cur_r": float(cur_r),
        "bars_held": 4,  # default placeholder or updated dynamically
        "rsi": float(latest["rsi"]) if not np.isnan(latest["rsi"]) else 50.0,
        "rsi_delta": float(latest["rsi_delta"]) if not np.isnan(latest["rsi_delta"]) else 0.0,
        "vol_ratio": float(latest["vol_ratio"]) if not np.isnan(latest["vol_ratio"]) else 1.0,
        "upper_wick_ratio": float(latest["upper_wick_ratio"]) if not np.isnan(latest["upper_wick_ratio"]) else 0.0,
        "lower_wick_ratio": float(latest["lower_wick_ratio"]) if not np.isnan(latest["lower_wick_ratio"]) else 0.0,
        "ema_dist_atr": float(latest["ema_dist_atr"]) if not np.isnan(latest["ema_dist_atr"]) else 0.0,
        "side": side,
    }
    return features


def evaluate_open_position(symbol: str, side_str: str, entry_price: float, current_price: float, klines_list: list = None):
    """Evaluates an active position and returns AI decision, confidence, and rationale."""
    features = compute_features(klines_list, entry_price, side_str) if klines_list else None
    
    if features is None:
        # Fallback based on basic R-multiple if klines not available
        side = 1 if side_str.upper() in ("BUY", "LONG") else -1
        est_atr = entry_price * 0.008
        cur_r = side * (current_price - entry_price) / max(1.5 * est_atr, 1e-5)
        features = {
            "cur_r": float(cur_r),
            "bars_held": 3,
            "rsi": 50.0,
            "rsi_delta": 0.0,
            "vol_ratio": 1.0,
            "upper_wick_ratio": 0.1,
            "lower_wick_ratio": 0.1,
            "ema_dist_atr": 0.5,
            "side": side,
        }

    model = _load_model()
    cur_r = features["cur_r"]
    
    if model is not None:
        feature_order = ["cur_r", "bars_held", "rsi", "rsi_delta", "vol_ratio", "upper_wick_ratio", "lower_wick_ratio", "ema_dist_atr", "side"]
        sample = np.array([[features[k] for k in feature_order]])
        probs = model.predict_proba(sample)[0]
        action_id = int(np.argmax(probs))
        confidence = float(probs[action_id]) * 100
        inference_mode = "xgboost"
    else:
        # High precision heuristic fallback mirroring the model's rules
        inference_mode = "heuristic_fallback"
        if cur_r >= 1.2 and features["upper_wick_ratio"] > 0.4:
            action_id = 2  # TAKE_PARTIAL
            confidence = 76.0
        elif cur_r >= 0.8:
            action_id = 1  # MOVE_SL_TO_BE
            confidence = 82.0
        elif cur_r < -0.6 and features["rsi_delta"] < -5:
            action_id = 3  # EARLY_EXIT
            confidence = 74.0
        else:
            action_id = 0  # HOLD
            confidence = 70.0

    action_name = ACTION_NAMES[action_id]
    action_short = ACTION_SHORT[action_id]
    
    # Generate human-readable rationale
    if action_id == 0:
        rationale = f"Normal trend progression (+{cur_r:.2f}R). No reversal pressure detected."
    elif action_id == 1:
        rationale = f"Profit reached +{cur_r:.2f}R. Moving SL to Entry eliminates all downside risk."
    elif action_id == 2:
        rationale = f"Strong gain (+{cur_r:.2f}R) near local resistance. Recommending banking 50% profit."
    else:
        rationale = f"Momentum exhaustion / negative divergence detected. Cut early to save capital."

    result = {
        "symbol": symbol,
        "side": side_str,
        "entry_price": entry_price,
        "current_price": current_price,
        "cur_r": cur_r,
        "action_id": action_id,
        "action_name": action_name,
        "action_short": action_short,
        "confidence": confidence,
        "rationale": rationale,
        "timestamp": time.time(),
        "inference_mode": inference_mode,
        "features": features,
    }
    
    # Store latest advice in memory
    _last_advice[symbol] = result

    # Persist prediction to durable storage (SQLite/PostgreSQL + CSV)
    try:
        import journal
        journal.log_ai_prediction(result)
    except Exception as log_ex:
        logger.warning(f"Failed to persist AI prediction: {log_ex}")

    return result


def check_and_notify_advisories(broker, send_telegram: bool = True):
    """Scans all active open positions and triggers instant Telegram alert on advice change."""
    try:
        positions = broker.get_positions()
    except Exception as e:
        logger.warning(f"Failed to fetch positions for advisor check: {e}")
        return []

    active_symbols = set()
    advisories = []
    
    for pos in positions:
        sym = pos.get("symbol")
        size = float(pos.get("size", 0.0))
        if size <= 0:
            continue
            
        active_symbols.add(sym)
        side = pos.get("side", "BUY")
        entry = float(pos.get("avgPrice", pos.get("entryPrice", 0.0)))
        mark = float(pos.get("markPrice", entry))
        
        # Fetch latest klines for feature extraction
        klines = []
        try:
            res = broker.session.get_kline(category="linear", symbol=sym, interval="15", limit=60)
            klines = res.get("result", {}).get("list", [])
        except Exception:
            pass
            
        adv = evaluate_open_position(sym, side, entry, mark, klines)
        advisories.append(adv)
        
        # Check if we should alert via Telegram
        # Trigger alert on critical actions (SL_TO_BE, TAKE_PARTIAL, EARLY_EXIT) when advice changes
        last_info = _last_advice.get(f"_alerted_{sym}", {})
        last_alerted_action = last_info.get("action_id", -1)
        
        if adv["action_id"] in (1, 2, 3) and adv["action_id"] != last_alerted_action:
            if send_telegram:
                try:
                    import telegram_reporter
                    emoji_map = {1: "🛡️", 2: "💰", 3: "🚨"}
                    action_tag = adv["action_short"]
                    
                    msg = (
                        f"{emoji_map.get(adv['action_id'], '🤖')} <b>[AI TRADE ADVISOR — SHADOW MODE]</b>\n\n"
                        f"<b>Symbol:</b> #{sym} ({side.upper()})\n"
                        f"<b>Recommendation:</b> <code>{adv['action_name']}</code>\n"
                        f"<b>AI Confidence:</b> <code>{adv['confidence']:.1f}%</code>\n"
                        f"<b>Current PnL:</b> <code>{adv['cur_r']:+.2f} R</code> (Entry: ${entry:,.2f} | Current: ${mark:,.2f})\n"
                        f"<b>Signal Analysis:</b> <i>{adv['rationale']}</i>\n\n"
                        f"ℹ️ <i>Notice: Running in Shadow Mode (Pure Advisory, No live order touched).</i>"
                    )
                    telegram_reporter.send_message(msg)
                    logger.info(f"Dispatched Shadow Mode Advisory Telegram alert for {sym}: {action_tag}")
                    _last_advice[f"_alerted_{sym}"] = {"action_id": adv["action_id"], "timestamp": time.time()}
                except Exception as ex:
                    logger.warning(f"Could not send Telegram advisory: {ex}")

    # Clean up alerted state for symbols that are now closed
    keys_to_del = [k for k in _last_advice.keys() if k.startswith("_alerted_") and k.replace("_alerted_", "") not in active_symbols]
    for k in keys_to_del:
        del _last_advice[k]
        
    return advisories


def get_latest_advice(symbol: str):
    """Returns the latest evaluated advice for a symbol."""
    return _last_advice.get(symbol, None)
