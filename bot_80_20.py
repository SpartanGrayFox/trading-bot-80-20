"""
80-20 Strategy Live Trading Bot (Alpaca) — Cloud Version
─────────────────────────────────────────────────────────
Runs continuously on Railway. Wakes up each trading day,
scans for setups, trades during market hours, sleeps overnight.

Env vars (set in Railway dashboard):
  ALPACA_API_KEY
  ALPACA_SECRET_KEY
  ALPACA_PAPER=true
"""

import os
import sys
import json
import time
import logging
import pandas as pd
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass, asdict
from typing import Optional
from pathlib import Path
from zoneinfo import ZoneInfo

import yfinance as yf
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import (
    MarketOrderRequest, StopOrderRequest,
)
from alpaca.trading.enums import OrderSide, TimeInForce, OrderStatus

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────

TICKERS = ["SPY", "QQQ", "IWM", "DIA", "AAPL", "MSFT", "NVDA", "AMZN"]
PENETRATION_TICKS = 10
TICK_SIZE = 0.01
RISK_PER_TRADE = float(os.environ.get("RISK_PER_TRADE", "0.01"))
MAX_POSITIONS = int(os.environ.get("MAX_POSITIONS", "3"))
TRAIL_PCT = 0.5
ET = ZoneInfo("America/New_York")


@dataclass
class Setup:
    ticker: str
    direction: str
    yesterday_low: float
    yesterday_high: float
    yesterday_open: float
    yesterday_close: float
    open_pct: float
    close_pct: float
    penetration_level: float
    entry_level: float


@dataclass
class ActiveTrade:
    ticker: str
    entry_order_id: Optional[str]
    stop_order_id: Optional[str]
    entry_price: float
    stop_price: float
    qty: int
    status: str
    penetrated: bool
    best_price: float
    setup_date: str


# ── Alpaca client ─────────────────────────────────────────────────────────────

def get_clients():
    api_key = os.environ.get("ALPACA_API_KEY")
    secret_key = os.environ.get("ALPACA_SECRET_KEY")
    paper = os.environ.get("ALPACA_PAPER", "true").lower() == "true"

    if not api_key or not secret_key:
        log.error("Set ALPACA_API_KEY and ALPACA_SECRET_KEY environment variables")
        sys.exit(1)

    trading = TradingClient(api_key, secret_key, paper=paper)
    from alpaca.data.historical import StockHistoricalDataClient
    data_client = StockHistoricalDataClient(api_key, secret_key)

    account = trading.get_account()
    log.info(f"Connected to Alpaca ({'PAPER' if paper else 'LIVE'})")
    log.info(f"Account equity: ${float(account.equity):,.2f}")
    log.info(f"Buying power:   ${float(account.buying_power):,.2f}")

    return trading, data_client


def is_market_open(trading: TradingClient) -> bool:
    clock = trading.get_clock()
    return clock.is_open


# ── Data helpers (yfinance — free, no subscription needed) ────────────────────

def get_yesterday_bar(ticker: str) -> Optional[dict]:
    try:
        df = yf.download(ticker, period="5d", interval="1d",
                         auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
        if len(df) < 2:
            return None
        yesterday = df.iloc[-2]
        return {
            "open": float(yesterday["Open"]),
            "high": float(yesterday["High"]),
            "low": float(yesterday["Low"]),
            "close": float(yesterday["Close"]),
            "volume": float(yesterday["Volume"]),
        }
    except Exception as e:
        log.warning(f"{ticker}: failed to get yesterday bar: {e}")
        return None


def get_current_price(ticker: str) -> Optional[float]:
    try:
        t = yf.Ticker(ticker)
        price = t.fast_info.get("lastPrice") or t.fast_info.get("last_price")
        if price:
            return float(price)
        df = yf.download(ticker, period="1d", interval="1m",
                         auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
        if df.empty:
            return None
        return float(df["Close"].iloc[-1])
    except Exception as e:
        log.warning(f"{ticker}: failed to get current price: {e}")
        return None


# ── Strategy logic ────────────────────────────────────────────────────────────

def range_position(price: float, low: float, high: float) -> float:
    if high == low:
        return 50.0
    return ((price - low) / (high - low)) * 100.0


def scan_setups(tickers: list) -> list[Setup]:
    setups = []
    for ticker in tickers:
        bar = get_yesterday_bar(ticker)
        if bar is None:
            log.warning(f"{ticker}: no yesterday data")
            continue
        daily_range = bar["high"] - bar["low"]
        if daily_range < 0.10:
            continue
        open_pct = range_position(bar["open"], bar["low"], bar["high"])
        close_pct = range_position(bar["close"], bar["low"], bar["high"])

        if open_pct >= 80.0 and close_pct <= 20.0:
            setup = Setup(
                ticker=ticker, direction="long",
                yesterday_low=bar["low"], yesterday_high=bar["high"],
                yesterday_open=bar["open"], yesterday_close=bar["close"],
                open_pct=open_pct, close_pct=close_pct,
                penetration_level=bar["low"] - PENETRATION_TICKS * TICK_SIZE,
                entry_level=bar["low"],
            )
            setups.append(setup)
            log.info(f"BUY SETUP: {ticker} | yest open={bar['open']:.2f} ({open_pct:.0f}%) "
                     f"close={bar['close']:.2f} ({close_pct:.0f}%) | "
                     f"entry @ {setup.entry_level:.2f} if dips to {setup.penetration_level:.2f}")
    return setups


def calculate_position_size(trading: TradingClient, entry_price: float, stop_price: float) -> int:
    account = trading.get_account()
    equity = float(account.equity)
    buying_power = float(account.buying_power)
    risk_amount = equity * RISK_PER_TRADE
    risk_per_share = abs(entry_price - stop_price)
    if risk_per_share <= 0:
        return 0
    qty_by_risk = int(risk_amount / risk_per_share)
    # Cap at 20% of buying power per trade
    max_by_bp = int((buying_power * 0.20) / entry_price)
    # Cap at 10% of equity per position
    max_by_equity = int((equity * 0.10) / entry_price)
    qty = max(1, min(qty_by_risk, max_by_bp, max_by_equity))
    log.info(f"  Position size: {qty} shares (risk={qty_by_risk}, bp_cap={max_by_bp}, eq_cap={max_by_equity})")
    return qty


# ── Order management ──────────────────────────────────────────────────────────

def place_entry_order(trading: TradingClient, ticker: str, entry_price: float, qty: int) -> Optional[str]:
    log.info(f"ENTRY ORDER: BUY {qty} {ticker} @ {entry_price:.2f} (total: ${entry_price * qty:,.2f})")
    try:
        order = trading.submit_order(
            StopOrderRequest(
                symbol=ticker, qty=qty, side=OrderSide.BUY,
                time_in_force=TimeInForce.DAY, stop_price=round(entry_price, 2),
            )
        )
        log.info(f"  Order submitted: {order.id}")
        return str(order.id)
    except Exception as e:
        log.error(f"  Order FAILED for {ticker}: {e}")
        return None


def place_stop_loss(trading: TradingClient, ticker: str, stop_price: float, qty: int) -> Optional[str]:
    log.info(f"STOP LOSS: SELL {qty} {ticker} @ {stop_price:.2f}")
    try:
        order = trading.submit_order(
            StopOrderRequest(
                symbol=ticker, qty=qty, side=OrderSide.SELL,
                time_in_force=TimeInForce.DAY, stop_price=round(stop_price, 2),
            )
        )
        log.info(f"  Stop submitted: {order.id}")
        return str(order.id)
    except Exception as e:
        log.error(f"  Stop order FAILED for {ticker}: {e}")
        return None


def update_stop_loss(trading: TradingClient, trade: ActiveTrade, new_stop: float):
    if new_stop <= trade.stop_price:
        return
    log.info(f"TRAILING STOP: {trade.ticker} {trade.stop_price:.2f} → {new_stop:.2f}")
    trade.stop_price = round(new_stop, 2)
    if trade.stop_order_id:
        try:
            trading.cancel_order_by_id(trade.stop_order_id)
        except Exception as e:
            log.warning(f"  Failed to cancel old stop: {e}")
    trade.stop_order_id = place_stop_loss(trading, trade.ticker, new_stop, trade.qty)


def close_position_market(trading: TradingClient, trade: ActiveTrade):
    log.info(f"EOD CLOSE: SELL {trade.qty} {trade.ticker} at market")
    if trade.stop_order_id:
        try:
            trading.cancel_order_by_id(trade.stop_order_id)
        except Exception:
            pass
    trading.submit_order(
        MarketOrderRequest(
            symbol=trade.ticker, qty=trade.qty,
            side=OrderSide.SELL, time_in_force=TimeInForce.DAY,
        )
    )


# ── Daily trading session ─────────────────────────────────────────────────────

def run_trading_day(trading, data):
    active_trades: dict[str, ActiveTrade] = {}
    trade_log = []
    today_pnl = 0.0
    check_interval = 30
    last_trail_update = time.time()

    log.info("Scanning for setups...")
    today_setups = scan_setups(TICKERS)

    if not today_setups:
        log.info("No setups today. Sleeping until tomorrow.")
        return

    log.info(f"Found {len(today_setups)} setup(s). Waiting for market open...")

    while not is_market_open(trading):
        time.sleep(30)

    log.info("Market is OPEN. Monitoring for entries...")

    while is_market_open(trading):
        now_et = datetime.now(ET)

        # Close all positions 5 min before close
        if now_et.hour == 15 and now_et.minute >= 55:
            log.info("5 min to close — closing all positions")
            for ticker, trade in list(active_trades.items()):
                if trade.status == "filled":
                    price = get_current_price(ticker)
                    if price:
                        pnl = (price - trade.entry_price) * trade.qty
                        today_pnl += pnl
                        trade_log.append({
                            "ticker": ticker, "entry": trade.entry_price,
                            "exit": price, "qty": trade.qty,
                            "pnl": pnl, "reason": "eod_close",
                        })
                    close_position_market(trading, trade)
            # Cancel unfilled entries
            for ticker, trade in list(active_trades.items()):
                if trade.status == "pending_entry" and trade.entry_order_id:
                    try:
                        trading.cancel_order_by_id(trade.entry_order_id)
                    except Exception:
                        pass
            break

        # Check each setup for penetration
        for setup in today_setups:
            ticker = setup.ticker
            if ticker in active_trades or len(active_trades) >= MAX_POSITIONS:
                continue

            price = get_current_price(ticker)
            if price is None:
                continue

            if price <= setup.penetration_level:
                stop_price = price - TICK_SIZE
                qty = calculate_position_size(trading, setup.entry_level, stop_price)
                if qty <= 0:
                    continue
                entry_id = place_entry_order(trading, ticker, setup.entry_level, qty)
                if entry_id is None:
                    continue
                active_trades[ticker] = ActiveTrade(
                    ticker=ticker, entry_order_id=entry_id, stop_order_id=None,
                    entry_price=setup.entry_level, stop_price=stop_price,
                    qty=qty, status="pending_entry", penetrated=True,
                    best_price=setup.entry_level, setup_date=now_et.strftime("%Y-%m-%d"),
                )
                log.info(f"{ticker}: penetration @ {price:.2f}, buy stop @ {setup.entry_level:.2f}")

        # Check for fills
        for ticker, trade in list(active_trades.items()):
            if trade.status == "pending_entry":
                try:
                    order = trading.get_order_by_id(trade.entry_order_id)
                    if order.status == OrderStatus.FILLED:
                        trade.status = "filled"
                        trade.entry_price = float(order.filled_avg_price)
                        trade.best_price = trade.entry_price
                        log.info(f"{ticker}: FILLED @ {trade.entry_price:.2f}")
                        trade.stop_order_id = place_stop_loss(
                            trading, ticker, trade.stop_price, trade.qty
                        )
                    elif order.status in (OrderStatus.CANCELED, OrderStatus.EXPIRED):
                        log.info(f"{ticker}: entry order {order.status}")
                        del active_trades[ticker]
                except Exception as e:
                    log.warning(f"{ticker}: order check failed: {e}")

        # Trailing stops
        if time.time() - last_trail_update > 60:
            for ticker, trade in active_trades.items():
                if trade.status != "filled":
                    continue
                price = get_current_price(ticker)
                if price and price > trade.best_price:
                    trade.best_price = price
                    new_stop = trade.entry_price + (price - trade.entry_price) * TRAIL_PCT
                    if new_stop > trade.stop_price:
                        update_stop_loss(trading, trade, new_stop)
            last_trail_update = time.time()

        time.sleep(check_interval)

    # Daily summary
    log.info("=" * 60)
    log.info("  DAILY SUMMARY")
    log.info(f"  Setups: {len(today_setups)} | Trades: {len(trade_log)} | P&L: ${today_pnl:+.2f}")
    for t in trade_log:
        log.info(f"    {t['ticker']:6s} {t['qty']} shares | "
                 f"{t['entry']:.2f} → {t['exit']:.2f} | ${t['pnl']:+.2f}")
    log.info("=" * 60)


# ── Main loop: runs forever, trades each market day ───────────────────────────

def main():
    log.info("=" * 60)
    log.info("  80-20 BOT (Cloud) STARTING")
    log.info(f"  Tickers: {', '.join(TICKERS)}")
    log.info(f"  Risk: {RISK_PER_TRADE*100:.1f}% | Max positions: {MAX_POSITIONS}")
    log.info("=" * 60)

    while True:
        try:
            trading, data = get_clients()
            now_et = datetime.now(ET)

            # Only run on weekdays
            if now_et.weekday() >= 5:
                hours_to_monday = (7 - now_et.weekday()) * 24 - now_et.hour + 8
                log.info(f"Weekend. Sleeping {hours_to_monday:.0f} hours until Monday pre-market.")
                time.sleep(hours_to_monday * 3600)
                continue

            # If before 9 AM ET, sleep until 9 AM (pre-market scan time)
            if now_et.hour < 9:
                wake_at = now_et.replace(hour=9, minute=0, second=0)
                sleep_secs = (wake_at - now_et).total_seconds()
                log.info(f"Pre-market. Sleeping {sleep_secs/60:.0f} min until 9:00 AM ET.")
                time.sleep(sleep_secs)
                continue

            # If after 4 PM ET, sleep until tomorrow 9 AM
            if now_et.hour >= 16:
                tomorrow_9am = (now_et + timedelta(days=1)).replace(hour=9, minute=0, second=0)
                sleep_secs = (tomorrow_9am - now_et).total_seconds()
                log.info(f"Market closed. Sleeping {sleep_secs/3600:.1f} hours until tomorrow 9 AM ET.")
                time.sleep(sleep_secs)
                continue

            # Run today's session
            run_trading_day(trading, data)

            # After session, sleep until tomorrow 9 AM
            now_et = datetime.now(ET)
            tomorrow_9am = (now_et + timedelta(days=1)).replace(hour=9, minute=0, second=0)
            sleep_secs = (tomorrow_9am - now_et).total_seconds()
            log.info(f"Session done. Sleeping {sleep_secs/3600:.1f} hours until tomorrow.")
            time.sleep(max(sleep_secs, 60))

        except KeyboardInterrupt:
            log.info("Bot stopped by user.")
            break
        except Exception as e:
            log.error(f"Unexpected error: {e}", exc_info=True)
            log.info("Retrying in 60 seconds...")
            time.sleep(60)


if __name__ == "__main__":
    main()
