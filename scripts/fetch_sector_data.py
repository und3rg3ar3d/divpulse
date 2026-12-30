#!/usr/bin/env python3
"""
DivPulse Sector & Look-Through Data Fetcher

Reads tickers from tickers.json, fetches ETF/mutual fund sector breakdowns,
asset-class splits, and top 10 holdings (plus individual stock GICS sectors)
using yfinance with optional Alpha Vantage ETF_PROFILE fallback and local
sector-overrides.json support, and writes a static sector-data.json to the
repo root for GitHub Pages and external analysis.
"""

import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import yfinance as yf

ROOT_DIR = Path(__file__).resolve().parent.parent
TICKERS_FILE = ROOT_DIR / "tickers.json"
OVERRIDES_FILE = ROOT_DIR / "sector-overrides.json"
OUTPUT_FILE = ROOT_DIR / "sector-data.json"

MAX_WORKERS = 2
REQUEST_DELAY_SEC = 0.35

# Canonical 11 GICS sector names
CANONICAL_SECTORS: List[str] = [
    "Communication Services",
    "Consumer Discretionary",
    "Consumer Staples",
    "Energy",
    "Financials",
    "Health Care",
    "Industrials",
    "Information Technology",
    "Materials",
    "Real Estate",
    "Utilities",
]

# Maps Yahoo Morningstar snake_case, Yahoo equity Title Case, and Alpha Vantage labels -> GICS
SECTOR_MAP: Dict[str, str] = {
    # Communication Services
    "communication_services": "Communication Services",
    "communication services": "Communication Services",
    "telecommunication services": "Communication Services",
    # Consumer Discretionary
    "consumer_cyclical": "Consumer Discretionary",
    "consumer cyclical": "Consumer Discretionary",
    "consumer_discretionary": "Consumer Discretionary",
    "consumer discretionary": "Consumer Discretionary",
    # Consumer Staples
    "consumer_defensive": "Consumer Staples",
    "consumer defensive": "Consumer Staples",
    "consumer_staples": "Consumer Staples",
    "consumer staples": "Consumer Staples",
    # Energy
    "energy": "Energy",
    # Financials
    "financial_services": "Financials",
    "financial services": "Financials",
    "financials": "Financials",
    # Health Care
    "healthcare": "Health Care",
    "health_care": "Health Care",
    "health care": "Health Care",
    # Industrials
    "industrials": "Industrials",
    # Information Technology
    "technology": "Information Technology",
    "information_technology": "Information Technology",
    "information technology": "Information Technology",
    # Materials
    "basic_materials": "Materials",
    "basic materials": "Materials",
    "materials": "Materials",
    # Real Estate
    "realestate": "Real Estate",
    "real_estate": "Real Estate",
    "real estate": "Real Estate",
    # Utilities
    "utilities": "Utilities",
}

# Thread-safe circuit breaker for optional Alpha Vantage fallback
_av_lock = threading.Lock()
_av_disabled = False
_av_calls_used = 0
AV_MAX_CALLS_PER_RUN = 20  # Stay safely under Alpha Vantage's 25/day free tier


def normalize_sector_name(raw: Optional[str]) -> Optional[str]:
    """Map Yahoo/Morningstar/Alpha Vantage sector labels to canonical GICS names."""
    if not raw:
        return None
    cleaned = str(raw).strip().lower()
    if not cleaned:
        return None
    return SECTOR_MAP.get(cleaned)


def safe_float(val: Any) -> Optional[float]:
    """Convert numeric values safely to finite floats."""
    if val is None:
        return None
    try:
        num = float(val)
        return num if math.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def detect_asset_class(info: Dict[str, Any], symbol: str) -> str:
    """Match fetch_market_data.py classification while distinguishing mutual funds."""
    qtype = str(info.get("quoteType") or "").upper()
    if qtype == "MUTUALFUND":
        return "mutualfund"
    if qtype in ("ETF", "INDEX"):
        return "etf"
    if qtype == "EQUITY":
        return "stock"
    if len(symbol) == 5 and symbol.endswith("X"):
        return "mutualfund"
    return "stock"


def clean_weights(raw_map: Dict[str, float]) -> Dict[str, float]:
    """Drop zero/negative weights, round to 4 decimals, sort descending."""
    cleaned: Dict[str, float] = {}
    for k, v in raw_map.items():
        val = safe_float(v)
        if val is not None and val > 0:
            cleaned[k] = round(val, 4)
    return dict(sorted(cleaned.items(), key=lambda kv: (-kv[1], kv[0])))


def normalize_weights_to_one(weights: Dict[str, float]) -> Dict[str, float]:
    """Scale positive weights so they sum to 1.0."""
    total = sum(v for v in weights.values() if v > 0)
    if total <= 0:
        return {}
    scaled = {k: round(v / total, 4) for k, v in weights.items() if v > 0}
    # Absorb tiny 4-decimal rounding drift on the largest bucket
    drift = round(1.0 - sum(scaled.values()), 4)
    if scaled and abs(drift) <= 0.005:
        top_key = max(scaled, key=scaled.get)
        scaled[top_key] = round(scaled[top_key] + drift, 4)
    return dict(sorted(scaled.items(), key=lambda kv: (-kv[1], kv[0])))


def build_portfolio_breakdown(
    sectors_raw: Dict[str, float],
    sectors_norm: Dict[str, float],
    asset_classes: Dict[str, float],
) -> Dict[str, float]:
    """
    Build a total-fund look-through breakdown summing to 1.0 that combines
    canonical GICS equity sectors with Fixed Income, Cash & Equivalents,
    and Other / Unclassified.
    """
    stock_w = max(0.0, asset_classes.get("stock", 0.0))
    bond_w = max(0.0, asset_classes.get("bond", 0.0))
    cash_w = max(0.0, asset_classes.get("cash", 0.0))
    other_w = max(0.0, asset_classes.get("other", 0.0))
    non_eq_total = bond_w + cash_w + other_w
    raw_sector_sum = sum(sectors_raw.values())

    breakdown: Dict[str, float] = {}

    # Case 1: Pure or near-pure Fixed Income / Cash funds (e.g., SGOV, VBIL)
    if not sectors_raw and non_eq_total > 0:
        if bond_w > 0:
            breakdown["Fixed Income"] = bond_w
        if cash_w > 0:
            breakdown["Cash & Equivalents"] = cash_w
        if other_w > 0:
            breakdown["Other / Unclassified"] = other_w
        return normalize_weights_to_one(breakdown)

    if not sectors_raw:
        return {}

    # Case 2: Equity sectors exist
    # Yahoo often reports equity sector weights summing to ~1.0 even when
    # asset_classes shows a meaningful non-equity sleeve (e.g., options/ELN/cash).
    if raw_sector_sum >= 0.96 and stock_w > 0 and non_eq_total >= 0.03:
        for sec, w in sectors_norm.items():
            breakdown[sec] = w * stock_w
        if bond_w > 0:
            breakdown["Fixed Income"] = bond_w
        if cash_w > 0:
            breakdown["Cash & Equivalents"] = cash_w
        if other_w > 0:
            breakdown["Other / Unclassified"] = other_w
        return normalize_weights_to_one(breakdown)

    # Case 3: Raw sector weights already leave room for non-equity holdings
    if raw_sector_sum < 0.97:
        for sec, w in sectors_raw.items():
            breakdown[sec] = w
        residual = max(0.0, 1.0 - raw_sector_sum)
        if non_eq_total > 0:
            if bond_w > 0:
                breakdown["Fixed Income"] = residual * (bond_w / non_eq_total)
            if cash_w > 0:
                breakdown["Cash & Equivalents"] = residual * (cash_w / non_eq_total)
            if other_w > 0:
                breakdown["Other / Unclassified"] = residual * (other_w / non_eq_total)
        else:
            breakdown["Cash & Other"] = residual
        return normalize_weights_to_one(breakdown)

    # Case 4: Standard ~100% equity fund
    return dict(sectors_norm)


def fetch_alphavantage_etf_profile(
    symbol: str, api_key: str
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Optional free-tier fallback for ETFs where Yahoo returns empty sector weights."""
    global _av_disabled, _av_calls_used
    if not api_key:
        return {}, []

    with _av_lock:
        if _av_disabled or _av_calls_used >= AV_MAX_CALLS_PER_RUN:
            return {}, []
        _av_calls_used += 1

    url = "https://www.alphavantage.co/query"
    params = {"function": "ETF_PROFILE", "symbol": symbol, "apikey": api_key}
    try:
        resp = requests.get(url, params=params, timeout=(5, 10))
        if resp.status_code != 200:
            return {}, []
        data = resp.json()
        if not isinstance(data, dict):
            return {}, []

        # Stop immediately if Alpha Vantage returns a rate-limit notice
        if "Information" in data or "Note" in data:
            with _av_lock:
                _av_disabled = True
            print("Notice: Alpha Vantage rate limit reached; disabling fallback for remainder of run.", flush=True)
            return {}, []

        sectors: Dict[str, float] = {}
        for row in data.get("sectors") or []:
            sec = normalize_sector_name(row.get("sector"))
            wt = safe_float(row.get("weight"))
            if sec and wt is not None and wt > 0:
                sectors[sec] = sectors.get(sec, 0.0) + wt

        holdings: List[Dict[str, Any]] = []
        for row in (data.get("holdings") or [])[:10]:
            wt = safe_float(row.get("weight"))
            sym = str(row.get("symbol") or "").strip().upper()
            desc = str(row.get("description") or sym).strip()
            if wt is not None and wt > 0 and (sym or desc):
                holdings.append({
                    "symbol": sym or None,
                    "name": desc,
                    "weight": round(wt, 4),
                })

        return clean_weights(sectors), holdings
    except Exception:
        return {}, []


def extract_yfinance_fund_data(
    tk: yf.Ticker,
) -> Tuple[Dict[str, float], Dict[str, float], List[Dict[str, Any]], Dict[str, Optional[str]]]:
    """Pull sector_weightings, asset_classes, top_holdings, and fund_overview from yfinance."""
    sectors_raw: Dict[str, float] = {}
    asset_classes: Dict[str, float] = {}
    top_holdings: List[Dict[str, Any]] = []
    overview: Dict[str, Optional[str]] = {}

    try:
        fd = tk.funds_data
    except Exception:
        return sectors_raw, asset_classes, top_holdings, overview

    if fd is None:
        return sectors_raw, asset_classes, top_holdings, overview

    # 1. Sector weightings
    try:
        raw_sw = fd.sector_weightings or {}
        if isinstance(raw_sw, dict):
            for k, v in raw_sw.items():
                sec = normalize_sector_name(k)
                wt = safe_float(v)
                if sec and wt is not None and wt > 0:
                    sectors_raw[sec] = sectors_raw.get(sec, 0.0) + wt
            sectors_raw = clean_weights(sectors_raw)
    except Exception:
        pass

    # 2. Asset classes
    try:
        raw_ac = fd.asset_classes or {}
        if isinstance(raw_ac, dict):
            stock_w = safe_float(raw_ac.get("stockPosition")) or 0.0
            bond_w = safe_float(raw_ac.get("bondPosition")) or 0.0
            cash_w = safe_float(raw_ac.get("cashPosition")) or 0.0
            other_w = (
                (safe_float(raw_ac.get("preferredPosition")) or 0.0)
                + (safe_float(raw_ac.get("convertiblePosition")) or 0.0)
                + (safe_float(raw_ac.get("otherPosition")) or 0.0)
            )
            if (stock_w + bond_w + cash_w + other_w) > 0:
                asset_classes = {
                    "stock": round(max(0.0, stock_w), 4),
                    "bond": round(max(0.0, bond_w), 4),
                    "cash": round(max(0.0, cash_w), 4),
                    "other": round(max(0.0, other_w), 4),
                }
    except Exception:
        pass

    # 3. Top 10 holdings
    try:
        top_df = fd.top_holdings
        if top_df is not None and hasattr(top_df, "empty") and not top_df.empty:
            for idx, row in top_df.head(10).iterrows():
                sym = str(idx).strip().upper() if idx is not None else ""
                name = str(row.get("Name") or sym).strip()
                wt = safe_float(row.get("Holding Percent"))
                if wt is not None and wt > 0:
                    top_holdings.append({
                        "symbol": sym or None,
                        "name": name,
                        "weight": round(wt, 4),
                    })
    except Exception:
        pass

    # 4. Fund overview (category & family)
    try:
        raw_ov = fd.fund_overview or {}
        if isinstance(raw_ov, dict):
            overview = {
                "category": raw_ov.get("categoryName"),
                "family": raw_ov.get("family"),
            }
    except Exception:
        pass

    return sectors_raw, asset_classes, top_holdings, overview


def apply_override(
    symbol: str,
    base_record: Dict[str, Any],
    override: Dict[str, Any],
) -> Dict[str, Any]:
    """Merge a manual override entry from sector-overrides.json."""
    sectors_raw: Dict[str, float] = {}
    for k, v in (override.get("sectors") or {}).items():
        sec = normalize_sector_name(k) or k
        wt = safe_float(v)
        if wt is not None and wt > 0:
            sectors_raw[sec] = sectors_raw.get(sec, 0.0) + wt
    sectors_raw = clean_weights(sectors_raw)
    sectors_norm = normalize_weights_to_one(sectors_raw)

    ac_override = override.get("assetClasses")
    asset_classes = base_record.get("assetClasses") or {}
    if isinstance(ac_override, dict):
        asset_classes = {
            "stock": round(safe_float(ac_override.get("stock")) or 0.0, 4),
            "bond": round(safe_float(ac_override.get("bond")) or 0.0, 4),
            "cash": round(safe_float(ac_override.get("cash")) or 0.0, 4),
            "other": round(safe_float(ac_override.get("other")) or 0.0, 4),
        }

    breakdown = build_portfolio_breakdown(sectors_raw, sectors_norm, asset_classes)

    updated = dict(base_record)
    if override.get("name"):
        updated["name"] = str(override["name"])
    if override.get("category"):
        updated["category"] = str(override["category"])
    updated["assetClasses"] = asset_classes
    updated["sectorsRaw"] = sectors_raw
    updated["sectorsNormalized"] = sectors_norm
    updated["sectorWeightSum"] = round(sum(sectors_raw.values()), 4)
    updated["portfolioBreakdown"] = breakdown
    updated["source"] = "override"
    return updated


def fetch_single_ticker(
    symbol: str,
    av_api_key: str,
    override: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Fetch sector, asset-class, and top-holdings metadata for one ticker."""
    time.sleep(REQUEST_DELAY_SEC)

    tk = yf.Ticker(symbol)
    info: Dict[str, Any] = {}
    try:
        info = tk.info or {}
    except Exception:
        info = {}

    asset_class = detect_asset_class(info, symbol)
    name = str(info.get("shortName") or info.get("longName") or symbol).strip()

    # Individual stocks: single GICS sector at 100% weight
    if asset_class == "stock":
        raw_sector = info.get("sector")
        canonical = normalize_sector_name(raw_sector)
        industry = info.get("industry")

        if not info and not canonical:
            if override:
                base = {
                    "symbol": symbol,
                    "name": name,
                    "assetClass": "stock",
                    "category": None,
                    "fundFamily": None,
                    "industry": None,
                    "assetClasses": {"stock": 1.0, "bond": 0.0, "cash": 0.0, "other": 0.0},
                    "sectorsRaw": {},
                    "sectorsNormalized": {},
                    "sectorWeightSum": 0.0,
                    "portfolioBreakdown": {},
                    "topHoldings": [],
                    "source": "override",
                }
                return apply_override(symbol, base, override)
            return None

        sectors = {canonical: 1.0} if canonical else {}
        record: Dict[str, Any] = {
            "symbol": symbol,
            "name": name,
            "assetClass": "stock",
            "category": None,
            "fundFamily": None,
            "industry": str(industry).strip() if industry else None,
            "assetClasses": {"stock": 1.0, "bond": 0.0, "cash": 0.0, "other": 0.0},
            "sectorsRaw": sectors,
            "sectorsNormalized": sectors,
            "sectorWeightSum": 1.0 if sectors else 0.0,
            "portfolioBreakdown": sectors,
            "topHoldings": [],
            "source": "yfinance",
        }
        if override and (override.get("force") or not sectors):
            return apply_override(symbol, record, override)
        return record

    # ETFs & Mutual Funds
    sectors_raw, asset_classes, top_holdings, overview = extract_yfinance_fund_data(tk)
    source = "yfinance"

    # If Yahoo returned nothing at all (likely transient rate limit/error), signal fallback
    if not info and not sectors_raw and not asset_classes and not top_holdings:
        if override and override.get("force"):
            base = {
                "symbol": symbol,
                "name": name,
                "assetClass": asset_class,
                "category": None,
                "fundFamily": None,
                "industry": None,
                "assetClasses": {},
                "sectorsRaw": {},
                "sectorsNormalized": {},
                "sectorWeightSum": 0.0,
                "portfolioBreakdown": {},
                "topHoldings": [],
                "source": "override",
            }
            return apply_override(symbol, base, override)
        return None

    # Optional Alpha Vantage fallback only for non-bond ETFs with missing Yahoo sectors
    non_eq = asset_classes.get("bond", 0.0) + asset_classes.get("cash", 0.0)
    if not sectors_raw and non_eq < 0.85 and asset_class == "etf" and av_api_key:
        av_sectors, av_holdings = fetch_alphavantage_etf_profile(symbol, av_api_key)
        if av_sectors:
            sectors_raw = av_sectors
            source = "alphavantage"
        if av_holdings and not top_holdings:
            top_holdings = av_holdings

    sectors_norm = normalize_weights_to_one(sectors_raw)
    breakdown = build_portfolio_breakdown(sectors_raw, sectors_norm, asset_classes)

    record = {
        "symbol": symbol,
        "name": name,
        "assetClass": asset_class,
        "category": overview.get("category") or info.get("category"),
        "fundFamily": overview.get("family") or info.get("fundFamily"),
        "industry": None,
        "assetClasses": asset_classes,
        "sectorsRaw": sectors_raw,
        "sectorsNormalized": sectors_norm,
        "sectorWeightSum": round(sum(sectors_raw.values()), 4),
        "portfolioBreakdown": breakdown,
        "topHoldings": top_holdings,
        "source": source,
    }

    if override and (override.get("force") or not breakdown):
        return apply_override(symbol, record, override)

    return record


def load_json_file(path: Path) -> Dict[str, Any]:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}
    return {}


def main() -> None:
    if not TICKERS_FILE.exists():
        raise FileNotFoundError(f"Missing {TICKERS_FILE}")

    cfg = load_json_file(TICKERS_FILE)
    tickers = sorted({str(t).strip().upper() for t in cfg.get("tickers", []) if str(t).strip()})
    today_iso = date.today().isoformat()

    overrides_cfg = load_json_file(OVERRIDES_FILE)
    overrides_map: Dict[str, Any] = overrides_cfg.get("overrides", {}) if isinstance(overrides_cfg.get("overrides"), dict) else {}

    existing = load_json_file(OUTPUT_FILE)
    prev_map: Dict[str, Any] = existing.get("tickers", {}) if isinstance(existing.get("tickers"), dict) else {}

    av_api_key = os.environ.get("ALPHAVANTAGE_API_KEY", "").strip()
    print(
        f"Starting sector refresh for {len(tickers)} tickers "
        f"(workers={MAX_WORKERS}, alphavantage={'enabled' if av_api_key else 'off'})...",
        flush=True,
    )

    results: Dict[str, Any] = {}
    ok_count = 0
    fallback_count = 0
    done_count = 0
    total = len(tickers)

    def worker(sym: str) -> Tuple[str, Optional[Dict[str, Any]], Optional[str]]:
        try:
            rec = fetch_single_ticker(sym, av_api_key, overrides_map.get(sym))
            return sym, rec, None
        except Exception as exc:
            return sym, None, str(exc)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(worker, sym): sym for sym in tickers}
        for fut in as_completed(futures):
            sym, record, err = fut.result()
            done_count += 1
            if record and (record.get("portfolioBreakdown") or sym not in prev_map):
                results[sym] = record
                ok_count += 1
                top_bucket = next(iter(record["portfolioBreakdown"].items()), ("NONE", 0.0))
                print(
                    f"[{done_count}/{total}] OK {sym} ({record['assetClass']}, {record['source']}): "
                    f"top={top_bucket[0]} ({top_bucket[1]*100:.1f}%) | "
                    f"sectors={len(record['sectorsRaw'])} | holdings={len(record['topHoldings'])}",
                    flush=True,
                )
            elif sym in prev_map:
                preserved = dict(prev_map[sym])
                preserved["source"] = "fallback"
                results[sym] = preserved
                fallback_count += 1
                reason = err or "empty breakdown"
                print(f"[{done_count}/{total}] FALLBACK {sym} ({reason}) -> kept previous", flush=True)
            else:
                reason = err or "no sector data"
                print(f"[{done_count}/{total}] SKIP {sym} ({reason})", flush=True)

    sorted_results = dict(sorted(results.items()))
    missing_breakdown = [
        sym for sym, rec in sorted_results.items() if not rec.get("portfolioBreakdown")
    ]

    payload = {
        "schemaVersion": 1,
        "taxonomy": "GICS-11",
        "canonicalSectors": CANONICAL_SECTORS,
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "asOfDate": today_iso,
        "tickerCount": len(sorted_results),
        "etfCount": sum(1 for r in sorted_results.values() if r["assetClass"] in ("etf", "mutualfund")),
        "stockCount": sum(1 for r in sorted_results.values() if r["assetClass"] == "stock"),
        "missingBreakdownTickers": missing_breakdown,
        "tickers": sorted_results,
    }

    OUTPUT_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"Done! Wrote {len(sorted_results)} tickers "
        f"({ok_count} fresh, {fallback_count} fallback, {len(missing_breakdown)} missing) to {OUTPUT_FILE}",
        flush=True,
    )
    if missing_breakdown:
        print(f"Tickers missing breakdown (consider adding to sector-overrides.json): {', '.join(missing_breakdown)}", flush=True)


if __name__ == "__main__":
    main()
