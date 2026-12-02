#!/usr/bin/env python3
"""AI Trade Management Advisor (Active Execution Engine for V2).

Evaluates open Bybit Futures positions using a trained lightweight XGBoost policy.
Supports Active Execution Mode in Strategy V2:
- Predicts optimal management action: HOLD, MOVE_SL_TO_BE, TAKE_PARTIAL, EARLY_EXIT
- Executes high-confidence SL-to-Breakeven, 50% Partial Profit, and Early Reversal Cuts
- Sends Telegram alerts when an action is recommended or executed
- Displays real-time advisory cards on the Web Dashboard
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
_model_type = None  # "sklearn" or "booster"
_last_advice = {}  # {symbol: {"action_id": int, "action_name": str, "timestamp": float}}
_partial_taken_symbols = set()


def _load_model():
    """Loads XGBoost trade manager model cleanly without requiring scikit-learn."""
    global _model, _model_type
    if _model is not None:
        return _model

    if os.path.exists(MODEL_PATH):
        try:
            import xgboost as xgb
            try:
                clf = xgb.XGBClassifier()
                clf.load_model(MODEL_PATH)
                _model = clf
                _model_type = "sklearn"
                logger.info(f"Loaded AI Trade Manager XGBClassifier from {MODEL_PATH}")
            except Exception:
                booster = xgb.Booster()
                booster.load_model(MODEL_PATH)
                _model = booster
                _model_type = "booster"
                logger.info(f"Loaded AI Trade Manager XGBoost Booster (sklearn-free) from {MODEL_PATH}")
        except Exception as e:
            logger.warning(f"Could not load XGBoost model ({e}). Using expert rule fallback.")
            _model = None
            _model_type = None
    return _model


def compute_features(klines_list, entry_price: float, side_str: str, symbol: str = "", bars_held: int = 4):
    """Computes the 12 features matching the upgraded XGBoost V2 training schema."""
    if not klines_list or len(klines_list) < 25:
        return None
        
    rows = []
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
    
    # EMA 20 & EMA 50
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    
    # ATR 14
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - df["close"].shift(1)).abs()
    tr3 = (df["low"] - df["close"].shift(1)).abs()
    df["tr"] = np.maximum(tr1, np.maximum(tr2, tr3))
    df["atr14"] = df["tr"].rolling(14).mean()

    # Wilder ADX 14
    up = df["high"] - df["high"].shift(1)
    dn = df["low"].shift(1) - df["low"]
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
    trs = df["tr"].ewm(alpha=1/14, adjust=False).mean()
    pdi = 100.0 * (pd.Series(pdm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / (trs + 1e-9))
    ndi = 100.0 * (pd.Series(ndm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / (trs + 1e-9))
    dx = 100.0 * ((pdi - ndi).abs() / (pdi + ndi + 1e-9))
    df["adx14"] = dx.ewm(alpha=1/14, adjust=False).mean()

    # RSI 14 & Momentum Delta
    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / (loss + 1e-9)
    df["rsi"] = 100 - (100 / (1 + rs))
    df["rsi_delta"] = df["rsi"] - df["rsi"].shift(3)

    # Volume ratio
    df["vol_sma20"] = df["volume"].rolling(20).mean()
    df["vol_ratio"] = df["volume"] / (df["vol_sma20"] + 1e-9)

    # Wicks & EMA spread
    upper_wick = df["high"] - np.maximum(df["open"], df["close"])
    lower_wick = np.minimum(df["open"], df["close"]) - df["low"]
    candle_range = df["high"] - df["low"] + 1e-9
    df["upper_wick_ratio"] = upper_wick / candle_range
    df["lower_wick_ratio"] = lower_wick / candle_range
    df["ema_dist_atr"] = (df["close"] - df["ema20"]) / (df["atr14"] + 1e-9)
    df["ema_spread_pct"] = (df["ema20"] - df["ema50"]).abs() / (df["ema50"] + 1e-9) * 100.0

    latest = df.iloc[-1]
    side = 1 if side_str.upper() in ("BUY", "LONG") else -1
    cur_close = float(latest["close"])
    atr = float(latest["atr14"]) if not np.isnan(latest["atr14"]) else 1.0
    initial_risk = max(1.5 * atr, 1e-6)
    cur_r = side * (cur_close - entry_price) / initial_risk

    features = {
        "cur_r": float(cur_r),
        "bars_held": max(1, int(bars_held)),
        "rsi": float(latest["rsi"]) if not np.isnan(latest["rsi"]) else 50.0,
        "rsi_delta": float(latest["rsi_delta"]) if not np.isnan(latest["rsi_delta"]) else 0.0,
        "vol_ratio": float(latest["vol_ratio"]) if not np.isnan(latest["vol_ratio"]) else 1.0,
        "upper_wick_ratio": float(latest["upper_wick_ratio"]) if not np.isnan(latest["upper_wick_ratio"]) else 0.0,
        "lower_wick_ratio": float(latest["lower_wick_ratio"]) if not np.isnan(latest["lower_wick_ratio"]) else 0.0,
        "ema_dist_atr": float(latest["ema_dist_atr"]) if not np.isnan(latest["ema_dist_atr"]) else 0.0,
        "side": side,
        "adx14": float(latest["adx14"]) if not np.isnan(latest["adx14"]) else 20.0,
        "ema_spread_pct": float(latest["ema_spread_pct"]) if not np.isnan(latest["ema_spread_pct"]) else 0.2,
        "is_gold": 1 if symbol.upper() == "XAUUSDT" else 0,
    }
    return features


def evaluate_open_position(symbol: str, side_str: str, entry_price: float, current_price: float, klines_list: list = None, bars_held: int = 4):
    """Evaluates an active position and returns AI decision, confidence, and rationale."""
    features = compute_features(klines_list, entry_price, side_str, symbol=symbol, bars_held=bars_held) if klines_list else None
    
    if features is None:
        side = 1 if side_str.upper() in ("BUY", "LONG") else -1
        est_atr = entry_price * 0.008
        cur_r = side * (current_price - entry_price) / max(1.5 * est_atr, 1e-5)
        features = {
            "cur_r": float(cur_r),
            "bars_held": max(1, int(bars_held)),
            "rsi": 50.0,
            "rsi_delta": 0.0,
            "vol_ratio": 1.0,
            "upper_wick_ratio": 0.1,
            "lower_wick_ratio": 0.1,
            "ema_dist_atr": 0.5,
            "side": side,
            "adx14": 20.0,
            "ema_spread_pct": 0.2,
            "is_gold": 1 if symbol.upper() == "XAUUSDT" else 0,
        }

    model = _load_model()
    cur_r = features["cur_r"]
    
    if model is not None:
        feature_order = [
            "cur_r", "bars_held", "rsi", "rsi_delta", "vol_ratio",
            "upper_wick_ratio", "lower_wick_ratio", "ema_dist_atr", "side",
            "adx14", "ema_spread_pct", "is_gold"
        ]
        sample = np.array([[features[k] for k in feature_order]], dtype=float)
        if _model_type == "booster":
            import xgboost as xgb
            dmat = xgb.DMatrix(sample, feature_names=feature_order)
            raw_probs = model.predict(dmat)[0]
            probs = np.asarray(raw_probs, dtype=float)
        else:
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


def check_and_notify_advisories(broker, send_telegram: bool = True, execute_actions: bool = False):
    """Scans all active open positions, executes high-confidence AI actions if active, and alerts via Telegram."""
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
        current_sl = float(pos.get("stopLoss", 0.0) or 0.0)
        created_ms = int(pos.get("createdTime", 0) or 0)
        bars_held = max(1, int((time.time() * 1000 - created_ms) / (15 * 60 * 1000))) if created_ms > 0 else 4
        
        # Fetch latest klines for feature extraction
        klines = []
        try:
            res = broker.session.get_kline(category="linear", symbol=sym, interval="15", limit=60)
            klines = res.get("result", {}).get("list", [])
        except Exception:
            pass
            
        adv = evaluate_open_position(sym, side, entry, mark, klines, bars_held=bars_held)
        executed_note = ""

        # Active Execution Mode (Strategy V2)
        if execute_actions and adv["action_id"] in (1, 2, 3):
            aid = adv["action_id"]
            conf = adv["confidence"]
            cur_r = adv["cur_r"]
            is_long = side.upper() in ("BUY", "LONG")

            try:
                if aid == 1 and conf >= 70.0 and cur_r >= 0.7:
                    needs_be = (current_sl == 0.0) or (is_long and current_sl < entry) or (not is_long and current_sl > entry)
                    if needs_be:
                        res_be = broker.set_breakeven_or_trailing(sym, stop_loss=entry)
                        if res_be.get("success"):
                            executed_note = f"✅ EXECUTED: SL moved to Breakeven (${entry:,.4f})"
                            logger.info(f"[V2 ACTIVE AI] {sym}: {executed_note}")

                elif aid == 2 and conf >= 72.0 and cur_r >= 1.2 and sym not in _partial_taken_symbols:
                    partial_qty = size * 0.5
                    res_part = broker.close_position(sym, qty=partial_qty)
                    if res_part.get("success"):
                        _partial_taken_symbols.add(sym)
                        # Also secure remaining 50% at breakeven
                        needs_be = (current_sl == 0.0) or (is_long and current_sl < entry) or (not is_long and current_sl > entry)
                        if needs_be:
                            broker.set_breakeven_or_trailing(sym, stop_loss=entry)
                        executed_note = f"✅ EXECUTED: Took 50% Partial Profit ({res_part.get('closedQty')}) & SL -> Breakeven"
                        logger.info(f"[V2 ACTIVE AI] {sym}: {executed_note}")

                elif aid == 3 and conf >= 72.0 and cur_r <= -0.5:
                    res_exit = broker.close_position(sym)
                    if res_exit.get("success"):
                        executed_note = f"✅ EXECUTED: Early Reversal Exit ({res_exit.get('closedQty')}) at {cur_r:+.2f}R"
                        logger.info(f"[V2 ACTIVE AI] {sym}: {executed_note}")
            except Exception as exec_ex:
                logger.warning(f"[V2 ACTIVE AI] Execution error for {sym}: {exec_ex}")

        if executed_note:
            adv["executed_note"] = executed_note
        advisories.append(adv)
        
        # Trigger Telegram alert on critical actions when advice changes OR an execution occurred
        last_info = _last_advice.get(f"_alerted_{sym}", {})
        last_alerted_action = last_info.get("action_id", -1)
        
        if adv["action_id"] in (1, 2, 3) and (adv["action_id"] != last_alerted_action or executed_note):
            if send_telegram:
                try:
                    import telegram_reporter
                    emoji_map = {1: "🛡️", 2: "💰", 3: "🚨"}
                    action_tag = adv["action_short"]
                    mode_badge = "ACTIVE AI EXECUTION — V2" if execute_actions else "SHADOW MODE"
                    exec_line = f"\n⚡ <b>Action Status:</b> <code>{executed_note}</code>" if executed_note else (
                        "\nℹ️ <i>Threshold guard held or already protected.</i>" if execute_actions else
                        "\nℹ️ <i>Notice: Running in Shadow Mode (Pure Advisory, No live order touched).</i>"
                    )
                    
                    msg = (
                        f"{emoji_map.get(adv['action_id'], '🤖')} <b>[AI TRADE MANAGER — {mode_badge}]</b>\n\n"
                        f"<b>Symbol:</b> #{sym} ({side.upper()})\n"
                        f"<b>Model / Mode:</b> <code>{adv['inference_mode']}</code>\n"
                        f"<b>Recommendation:</b> <code>{adv['action_name']}</code>\n"
                        f"<b>AI Confidence:</b> <code>{adv['confidence']:.1f}%</code>\n"
                        f"<b>Current PnL:</b> <code>{adv['cur_r']:+.2f} R</code> (Entry: ${entry:,.2f} | Current: ${mark:,.2f})\n"
                        f"<b>Signal Analysis:</b> <i>{adv['rationale']}</i>"
                        f"{exec_line}"
                    )
                    telegram_reporter.send_message(msg)
                    logger.info(f"Dispatched {mode_badge} Telegram alert for {sym}: {action_tag}")
                    _last_advice[f"_alerted_{sym}"] = {"action_id": adv["action_id"], "timestamp": time.time()}
                except Exception as ex:
                    logger.warning(f"Could not send Telegram advisory: {ex}")

    # Clean up alerted/partial state for symbols that are now closed
    keys_to_del = [k for k in _last_advice.keys() if k.startswith("_alerted_") and k.replace("_alerted_", "") not in active_symbols]
    for k in keys_to_del:
        del _last_advice[k]
    for sym_closed in list(_partial_taken_symbols):
        if sym_closed not in active_symbols:
            _partial_taken_symbols.discard(sym_closed)
        
    return advisories


def get_latest_advice(symbol: str):
    """Returns the latest evaluated advice for a symbol."""
    return _last_advice.get(symbol, None)
