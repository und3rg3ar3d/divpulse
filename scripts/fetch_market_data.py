#!/usr/bin/env python3
"""
DivPulse Market-Data Fetcher
----------------------------
Reads tickers from tickers.json, fetches latest prices, 5-year dividend histories,
exact pay dates, and upcoming declared payouts using yfinance + Nasdaq's public
dividend API, and writes a clean static market-data.json for GitHub Pages.
"""

import json
import math
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import yfinance as yf

ROOT_DIR = Path(__file__).resolve().parent.parent
TICKERS_FILE = ROOT_DIR / "tickers.json"
OUTPUT_FILE = ROOT_DIR / "market-data.json"

NASDAQ_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Origin": "https://www.nasdaq.com",
    "Referer": "https://www.nasdaq.com/",
}

# Thread-safe circuit breaker: if Nasdaq tarpits GitHub Actions IPs, skip it after 2 timeouts
_nasdaq_lock = threading.Lock()
_nasdaq_failures = 0
_nasdaq_disabled = False
MAX_WORKERS = 4


def parse_us_date(val: Optional[str]) -> Optional[str]:
    """Convert 'MM/DD/YYYY' or 'YYYY-MM-DD' into ISO 'YYYY-MM-DD'."""
    if not val:
        return None
    s = str(val).strip()
    if not s or s.upper() == "N/A":
        return None
    for fmt in ("%m/%d/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def parse_money(val: Any) -> Optional[float]:
    """Parse dollar strings like '$1.25' into floats."""
    if val is None:
        return None
    cleaned = str(val).replace("$", "").replace(",", "").strip()
    try:
        num = float(cleaned)
        return num if math.isfinite(num) and num > 0 else None
    except ValueError:
        return None


def to_iso_date(val: Any) -> Optional[str]:
    """Convert date, datetime, Unix epoch, or string values to YYYY-MM-DD."""
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.strftime("%Y-%m-%d")
    if isinstance(val, date):
        return val.strftime("%Y-%m-%d")
    if isinstance(val, (int, float)) and math.isfinite(val) and val > 0:
        try:
            return datetime.fromtimestamp(val, tz=timezone.utc).strftime("%Y-%m-%d")
        except Exception:
            return None
    return parse_us_date(str(val))


def fetch_nasdaq_dividends(symbol: str, asset_class: str) -> List[Dict[str, Any]]:
    """
    Fetch official ex-dividend dates, pay dates, and upcoming declared dividends
    from Nasdaq's public dividend calendar endpoint with a fast timeout and circuit breaker.
    """
    global _nasdaq_failures, _nasdaq_disabled
    with _nasdaq_lock:
        if _nasdaq_disabled:
            return []

    order = ["etf", "stocks"] if asset_class == "etf" else ["stocks", "etf"]
    for endpoint_cls in order:
        with _nasdaq_lock:
            if _nasdaq_disabled:
                return []
        url = f"https://api.nasdaq.com/api/quote/{symbol}/dividends?assetclass={endpoint_cls}"
        try:
            # Fast connect/read timeout so blocked cloud IPs fail in seconds instead of hanging
            resp = requests.get(url, headers=NASDAQ_HEADERS, timeout=(3.5, 4.5))
            if resp.status_code != 200:
                continue
            with _nasdaq_lock:
                _nasdaq_failures = 0
            payload = resp.json()
            data = payload.get("data") or {}
            div_block = data.get("dividends") or {}
            rows = div_block.get("rows") or []
            if not rows:
                continue

            parsed: List[Dict[str, Any]] = []
            for r in rows:
                ex_dt = parse_us_date(r.get("exOrEffDate"))
                pay_dt = parse_us_date(r.get("paymentDate"))
                amt = parse_money(r.get("amount"))
                if not ex_dt or amt is None:
                    continue
                div_type = str(r.get("type") or "").lower()
                is_special = any(k in div_type for k in ("special", "extra", "supplemental"))
                parsed.append({
                    "exDate": ex_dt,
                    "payDate": pay_dt,
                    "amount": round(amt, 6),
                    "isSpecial": is_special,
                })
            if parsed:
                return parsed
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
            with _nasdaq_lock:
                _nasdaq_failures += 1
                if _nasdaq_failures >= 2 and not _nasdaq_disabled:
                    _nasdaq_disabled = True
                    print("Notice: Nasdaq API timed out from runner IP; switching to Yahoo Finance only.", flush=True)
            return []
        except Exception:
            continue
    return []


def detect_asset_class(info: Dict[str, Any], symbol: str) -> str:
    """Distinguish individual stocks from ETFs/mutual funds for projection math."""
    qtype = str(info.get("quoteType") or "").upper()
    if qtype in ("ETF", "MUTUALFUND", "INDEX"):
        return "etf"
    if qtype == "EQUITY":
        return "stock"
    # Fallback heuristic for 5-letter mutual funds ending in X
    if len(symbol) == 5 and symbol.endswith("X"):
        return "etf"
    return "stock"


def infer_frequency(regular_rows: List[Dict[str, Any]], today_iso: str) -> Tuple[str, int]:
    """
    Infer dividend cadence (monthly, quarterly, semiannual, annual) from
    regular payouts over the trailing ~15 months.
    """
    if not regular_rows:
        return "quarterly", 4

    today_dt = datetime.strptime(today_iso, "%Y-%m-%d").date()
    cutoff = today_dt - timedelta(days=395)
    recent = [
        r for r in regular_rows
        if datetime.strptime(r["exDate"], "%Y-%m-%d").date() >= cutoff
    ]
    count = len(recent)

    if count >= 10:
        return "monthly", 12
    if count >= 3:
        return "quarterly", 4
    if count == 2:
        return "semiannual", 2
    if count == 1:
        return "annual", 1

    # Fallback using average gap across last 4 payouts
    sample = regular_rows[-4:]
    if len(sample) >= 2:
        dates = [datetime.strptime(r["exDate"], "%Y-%m-%d").date() for r in sample]
        gaps = [(dates[i] - dates[i - 1]).days for i in range(1, len(dates))]
        avg_gap = sum(gaps) / len(gaps)
        if avg_gap <= 45:
            return "monthly", 12
        if avg_gap <= 125:
            return "quarterly", 4
        if avg_gap <= 240:
            return "semiannual", 2
        return "annual", 1

    return "quarterly", 4


def compute_metrics(
    symbol: str,
    name: str,
    price: float,
    asset_class: str,
    merged_rows: List[Dict[str, Any]],
    today_iso: str,
    perf_1y: Optional[float] = None,
    perf_5y: Optional[float] = None,
    payout_ratio: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Compute clean forward annual rate, TTM rate, YoY/3Y/5Y growth, pay months,
    median pay day, 1Y/5Y price performance, payout ratio, 5-year history,
    and upcoming declared payouts.
    """
    Compute clean forward annual rate, TTM rate, YoY/3Y growth, pay months,
    median pay day, 5-year history, and upcoming declared payouts.
    """
    today_dt = datetime.strptime(today_iso, "%Y-%m-%d").date()
    five_years_ago = today_dt - timedelta(days=365 * 5 + 15)

    # Sort ascending by exDate and keep 5 years + upcoming
    rows = sorted(merged_rows, key=lambda r: r["exDate"])
    rows = [
        r for r in rows
        if datetime.strptime(r["exDate"], "%Y-%m-%d").date() >= five_years_ago
    ]

    # Estimate typical lag between exDate and payDate from rows that have both
    lags = []
    for r in rows:
        if r.get("payDate"):
            ex_d = datetime.strptime(r["exDate"], "%Y-%m-%d").date()
            pay_d = datetime.strptime(r["payDate"], "%Y-%m-%d").date()
            delta = (pay_d - ex_d).days
            if 0 <= delta <= 60:
                lags.append(delta)
    default_lag = 5 if asset_class == "etf" else 14
    typical_lag = int(round(statistics.median(lags))) if lags else default_lag

    # Fill missing payDate values using the ticker's typical ex-to-pay lag
    for r in rows:
        if not r.get("payDate"):
            ex_d = datetime.strptime(r["exDate"], "%Y-%m-%d").date()
            r["payDate"] = (ex_d + timedelta(days=typical_lag)).strftime("%Y-%m-%d")

    # Flag statistical special dividends for individual stocks (e.g. > 2.2x median)
    recent_amounts = [r["amount"] for r in rows[-12:] if not r["isSpecial"]]
    if asset_class == "stock" and len(recent_amounts) >= 4:
        med_amt = statistics.median(recent_amounts)
        if med_amt > 0:
            for r in rows:
                if r["amount"] > med_amt * 2.2:
                    r["isSpecial"] = True

    # Split into historical (already paid or exDate passed with payDate <= today)
    # and declared upcoming (payDate > today or exDate >= today)
    history: List[Dict[str, Any]] = []
    declared: List[Dict[str, Any]] = []
    for r in rows:
        clean_row = {
            "exDate": r["exDate"],
            "payDate": r["payDate"],
            "amount": round(float(r["amount"]), 6),
            "isSpecial": bool(r["isSpecial"]),
        }
        if clean_row["payDate"] > today_iso or clean_row["exDate"] >= today_iso:
            declared.append(clean_row)
        else:
            history.append(clean_row)

    # Regular payouts up through today (plus declared for frequency/latest stock rate)
    regular_all = [r for r in (history + declared) if not r["isSpecial"]]
    regular_hist = [r for r in history if not r["isSpecial"]]
    freq_label, pay_per_year = infer_frequency(regular_all, today_iso)

    # TTM sum (last 365 days based on exDate <= today so late-December payouts aren't dropped)
    ttm_start = today_dt - timedelta(days=365)
    prev_ttm_start = today_dt - timedelta(days=730)
    three_yr_start = today_dt - timedelta(days=365 * 4)
    three_yr_end = today_dt - timedelta(days=365 * 3)
    five_yr_start = today_dt - timedelta(days=365 * 6)
    five_yr_end = today_dt - timedelta(days=365 * 5)

    ttm_rate = sum(
        r["amount"] for r in regular_all
        if ttm_start < datetime.strptime(r["exDate"], "%Y-%m-%d").date() <= today_dt
    )
    prev_ttm_rate = sum(
        r["amount"] for r in regular_all
        if prev_ttm_start < datetime.strptime(r["exDate"], "%Y-%m-%d").date() <= ttm_start
    )
    yr_minus_3_rate = sum(
        r["amount"] for r in regular_all
        if three_yr_start < datetime.strptime(r["exDate"], "%Y-%m-%d").date() <= three_yr_end
    )
    yr_minus_5_rate = sum(
        r["amount"] for r in regular_all
        if five_yr_start < datetime.strptime(r["exDate"], "%Y-%m-%d").date() <= five_yr_end
    )

    # Forward Annual Rate:
    # - Individual stocks: latest regular payout x payments/year (captures raises immediately)
    # - Variable ETFs/funds: TTM sum (realistic for variable quarterly/monthly distributions)
    if asset_class == "stock" and regular_all:
        annual_rate = regular_all[-1]["amount"] * pay_per_year
    else:
        annual_rate = ttm_rate if ttm_rate > 0 else (regular_all[-1]["amount"] * pay_per_year if regular_all else 0.0)

    # Dividend Growth (YoY and 3Y CAGR)
    growth_1y = 0.0
    if prev_ttm_rate > 0 and ttm_rate > 0:
        growth_1y = ((ttm_rate / prev_ttm_rate) - 1.0) * 100.0
        growth_1y = max(-50.0, min(50.0, growth_1y))

    growth_3y = growth_1y
    if yr_minus_3_rate > 0 and ttm_rate > 0:
        cagr = ((ttm_rate / yr_minus_3_rate) ** (1.0 / 3.0) - 1.0) * 100.0
        growth_3y = max(-30.0, min(30.0, cagr))

    growth_5y = None
    if yr_minus_5_rate > 0 and ttm_rate > 0:
        cagr5 = ((ttm_rate / yr_minus_5_rate) ** (1.0 / 5.0) - 1.0) * 100.0
        growth_5y = round(max(-30.0, min(30.0, cagr5)), 2)

    # Typical payout months and median pay day (from last 12 months of payouts)
    recent_pay_rows = [
        r for r in regular_all
        if datetime.strptime(r["payDate"], "%Y-%m-%d").date() >= (today_dt - timedelta(days=375))
    ]
    if freq_label == "monthly":
        pay_months = list(range(1, 13))
    else:
        months_set = sorted({int(r["payDate"].split("-")[1]) for r in recent_pay_rows})
        if months_set:
            pay_months = months_set
        elif freq_label == "semiannual":
            pay_months = [6, 12]
        elif freq_label == "annual":
            pay_months = [12]
        else:
            pay_months = [3, 6, 9, 12]

    pay_days = [int(r["payDate"].split("-")[2]) for r in (recent_pay_rows or regular_all[-6:])]
    typical_pay_day = int(round(statistics.median(pay_days))) if pay_days else 15

    return {
        "symbol": symbol,
        "name": name,
        "assetClass": asset_class,
        "price": round(float(price), 4),
        "frequency": freq_label,
        "paymentsPerYear": pay_per_year,
        "annualRate": round(float(annual_rate), 4),
        "ttmRate": round(float(ttm_rate), 4),
        "growth1Y": round(float(growth_1y), 2),
        "growth3Y": round(float(growth_3y), 2),
        "growth5Y": growth_5y,
        "perf1Y": perf_1y,
        "perf5Y": perf_5y,
        "payoutRatio": payout_ratio,
        "payMonths": pay_months,
        "payDay": typical_pay_day,
        "typicalExToPayLag": typical_lag,
        "declared": declared,
        "divHistory": history,
    }


def extract_price_from_info(info: Dict[str, Any]) -> Optional[float]:
    """Read latest price from Ticker.info without calling deprecated Ticker.fast_info."""
    for key in ("regularMarketPrice", "currentPrice", "navPrice", "previousClose", "regularMarketPreviousClose"):
        val = info.get(key)
        if val is not None:
            try:
                num = float(val)
                if math.isfinite(num) and num > 0:
                    return num
            except (TypeError, ValueError):
                continue
    return None


def enrich_from_yahoo_calendar(
    tk: yf.Ticker,
    info: Dict[str, Any],
    merged_by_ex: Dict[str, Dict[str, Any]],
    today_iso: str,
    asset_class: str = "stock",
) -> None:
    """
    Attach upcoming/recent ex-dividend and payment dates from Yahoo Finance
    (Ticker.calendar for equities + Ticker.info) so exact pay dates populate even if Nasdaq is blocked.
    """
    ex_iso = None
    pay_iso = None

    # Yahoo's calendarEvents endpoint only supports individual equities and returns 404 on ETFs/funds
    if asset_class == "stock" and str(info.get("quoteType") or "").upper() == "EQUITY":
        try:
            cal = tk.calendar
            if isinstance(cal, dict):
                ex_iso = to_iso_date(cal.get("Ex-Dividend Date"))
                pay_iso = to_iso_date(cal.get("Dividend Date"))
        except Exception:
            pass

    if not ex_iso:
        ex_iso = to_iso_date(info.get("exDividendDate"))
    if not pay_iso:
        pay_iso = to_iso_date(info.get("dividendDate"))

    if not ex_iso:
        return

    # Only pair pay_iso with ex_iso when payDate falls reasonably after exDate (0-60 days)
    valid_pay = None
    if pay_iso:
        try:
            delta = (datetime.strptime(pay_iso, "%Y-%m-%d").date() - datetime.strptime(ex_iso, "%Y-%m-%d").date()).days
            if 0 <= delta <= 60:
                valid_pay = pay_iso
        except ValueError:
            valid_pay = None

    if ex_iso in merged_by_ex:
        if valid_pay and not merged_by_ex[ex_iso].get("payDate"):
            merged_by_ex[ex_iso]["payDate"] = valid_pay
        return

    # If Yahoo reports an upcoming ex-date not yet in tk.dividends, estimate cash rate from lastDividendValue
    if ex_iso >= today_iso:
        est_amt = None
        last_val = info.get("lastDividendValue")
        if last_val is not None:
            try:
                v = float(last_val)
                if math.isfinite(v) and v > 0:
                    est_amt = v
            except (TypeError, ValueError):
                est_amt = None
        if est_amt is None and merged_by_ex:
            latest_key = max(merged_by_ex.keys())
            est_amt = merged_by_ex[latest_key]["amount"]
        if est_amt and est_amt > 0:
            merged_by_ex[ex_iso] = {
                "exDate": ex_iso,
                "payDate": valid_pay,
                "amount": round(float(est_amt), 6),
                "isSpecial": False,
            }


def fetch_single_ticker(symbol: str, today_iso: str) -> Optional[Dict[str, Any]]:
    """Fetch and merge yfinance (+ optional Nasdaq) dividend data for one ticker."""
    tk = yf.Ticker(symbol)
    info: Dict[str, Any] = {}
    try:
        info = tk.info or {}
    except Exception:
        info = {}

    # Latest closing price (using Ticker.info first, then 5d history fallback)
    price = extract_price_from_info(info)
    if not price or not math.isfinite(price):
        try:
            hist = tk.history(period="5d")
            if not hist.empty:
                price = float(hist["Close"].dropna().iloc[-1])
        except Exception:
            price = None

    if not price or not math.isfinite(price):
        return None

    name = str(info.get("shortName") or info.get("longName") or symbol).strip()
    asset_class = detect_asset_class(info, symbol)

    # Fetch 1Y and 5Y price performance from 5y closing history
    perf_1y: Optional[float] = None
    perf_5y: Optional[float] = None
    try:
        hist_5y = tk.history(period="5y", auto_adjust=False)
        if hist_5y is not None and not hist_5y.empty and "Close" in hist_5y:
            closes = hist_5y["Close"].dropna()
            if len(closes) >= 2:
                latest_c = float(closes.iloc[-1])
                # 1Y (~252 trading days)
                if len(closes) >= 250:
                    c_1y = float(closes.iloc[-252 if len(closes) >= 252 else 0])
                    if c_1y > 0 and math.isfinite(c_1y):
                        perf_1y = round(((latest_c / c_1y) - 1.0) * 100.0, 2)
                # 5Y (start of 5y window)
                if len(closes) >= 1000:
                    c_5y = float(closes.iloc[0])
                    if c_5y > 0 and math.isfinite(c_5y):
                        perf_5y = round(((latest_c / c_5y) - 1.0) * 100.0, 2)
    except Exception:
        pass

    # Payout ratio (reported as decimal like 0.42 -> 42.0% for equities; N/A for most ETFs)
    payout_ratio: Optional[float] = None
    raw_pr = info.get("payoutRatio")
    if raw_pr is not None:
        try:
            pr_val = float(raw_pr) * 100.0
            if math.isfinite(pr_val) and 0 <= pr_val <= 300:
                payout_ratio = round(pr_val, 1)
        except (TypeError, ValueError):
            pass

    # 1. Collect yfinance 5-year dividend history keyed by exDate
    merged_by_ex: Dict[str, Dict[str, Any]] = {}
    try:
        divs = tk.dividends
        if divs is not None and not divs.empty:
            for ts, amt in divs.items():
                val = float(amt)
                if val <= 0 or not math.isfinite(val):
                    continue
                ex_iso = ts.strftime("%Y-%m-%d")
                merged_by_ex[ex_iso] = {
                    "exDate": ex_iso,
                    "payDate": None,
                    "amount": round(val, 6),
                    "isSpecial": False,
                }
    except Exception:
        pass

    # 2. Enrich with Yahoo Finance calendar ex-date / pay-date (equities only; avoids ETF 404s)
    enrich_from_yahoo_calendar(tk, info, merged_by_ex, today_iso, asset_class)

    # 3. Enrich with Nasdaq exact payDates + newly declared upcoming dividends (auto-skips if blocked)
    nasdaq_rows = fetch_nasdaq_dividends(symbol, asset_class)
    for nr in nasdaq_rows:
        ex_iso = nr["exDate"]
        if ex_iso in merged_by_ex:
            if nr.get("payDate"):
                merged_by_ex[ex_iso]["payDate"] = nr["payDate"]
            if nr.get("isSpecial"):
                merged_by_ex[ex_iso]["isSpecial"] = True
            merged_by_ex[ex_iso]["amount"] = nr["amount"]
        else:
            merged_by_ex[ex_iso] = nr

    return compute_metrics(
        symbol=symbol,
        name=name,
        price=price,
        asset_class=asset_class,
        merged_rows=list(merged_by_ex.values()),
        today_iso=today_iso,
        perf_1y=perf_1y,
        perf_5y=perf_5y,
        payout_ratio=payout_ratio,
    )


def load_existing_output() -> Dict[str, Any]:
    """Load previous market-data.json so a transient fetch failure preserves old data."""
    if OUTPUT_FILE.exists():
        try:
            return json.loads(OUTPUT_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def main() -> None:
    if not TICKERS_FILE.exists():
        raise FileNotFoundError(f"Missing {TICKERS_FILE}")

    cfg = json.loads(TICKERS_FILE.read_text(encoding="utf-8"))
    tickers = sorted({str(t).strip().upper() for t in cfg.get("tickers", []) if str(t).strip()})
    today_iso = date.today().isoformat()

    existing = load_existing_output()
    prev_map: Dict[str, Any] = existing.get("tickers", {}) if isinstance(existing, dict) else {}

    results: Dict[str, Any] = {}
    ok_count = 0
    fallback_count = 0
    done_count = 0
    total = len(tickers)

    print(f"Starting refresh for {total} tickers (workers={MAX_WORKERS})...", flush=True)

    def worker(sym: str) -> Tuple[str, Optional[Dict[str, Any]], Optional[str]]:
        try:
            rec = fetch_single_ticker(sym, today_iso)
            return sym, rec, None
        except Exception as exc:
            return sym, None, str(exc)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(worker, sym): sym for sym in tickers}
        for fut in as_completed(futures):
            sym, record, err = fut.result()
            done_count += 1
            if record:
                results[sym] = record
                ok_count += 1
                print(
                    f"[{done_count}/{total}] OK {sym}: ${record['price']} | ann=${record['annualRate']} | decl={len(record['declared'])}",
                    flush=True,
                )
            elif sym in prev_map:
                results[sym] = prev_map[sym]
                fallback_count += 1
                reason = err or "no price data"
                print(f"[{done_count}/{total}] FALLBACK {sym} ({reason}) -> kept previous", flush=True)
            else:
                reason = err or "no price data"
                print(f"[{done_count}/{total}] SKIP {sym} ({reason})", flush=True)

    # Sort alphabetically so git diffs stay clean
    sorted_results = dict(sorted(results.items()))

    payload = {
        "schemaVersion": 1,
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "asOfDate": today_iso,
        "tickerCount": len(sorted_results),
        "tickers": sorted_results,
    }

    OUTPUT_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Done! Wrote {len(sorted_results)} tickers ({ok_count} fresh, {fallback_count} fallback) to {OUTPUT_FILE}", flush=True)


if __name__ == "__main__":
    main()
