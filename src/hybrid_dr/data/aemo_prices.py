"""AEMO NEM price loader with real NSW1 RRP support, cache, and synthetic fallback."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests


AEMO_API = "https://api.aemo.com.au/market/v2/Trading/Prices/Current"
# Public Aggregated Price and Demand monthly CSVs (5-minute SETTLEMENTDATE, RRP).
AEMO_PRICE_DEMAND_TMPL = (
    "https://aemo.com.au/aemo/data/nem/priceanddemand/"
    "PRICE_AND_DEMAND_{yyyymm}_{region}.csv"
)


def _synthetic_prices(
    start: str,
    end: str,
    seed: int = 42,
    interval_minutes: int = 30,
) -> np.ndarray:
    """Generate realistic synthetic wholesale prices when live data is unavailable."""
    idx = pd.date_range(start=start, end=end, freq=f"{interval_minutes}min", inclusive="left")
    rng = np.random.default_rng(seed)
    n = len(idx)
    hours = idx.hour + idx.minute / 60.0
    daily = np.asarray(80 + 40 * np.sin((hours - 8) / 24 * 2 * np.pi) ** 2, dtype=np.float32)
    weekly = np.asarray(15 * np.sin(np.arange(n) / (48 * 7) * 2 * np.pi), dtype=np.float32)
    noise = rng.normal(0, 12, size=n)
    spikes = rng.random(n) < 0.005
    spike_vals = rng.uniform(200, 600, size=n)
    prices = np.array(daily + weekly + noise, dtype=np.float32)
    prices[spikes] = spike_vals[spikes]
    return np.clip(prices, 5, None).astype(np.float32)


def _month_range(start_date: str, end_date: str) -> list[str]:
    start = pd.Timestamp(start_date).to_period("M")
    end_ts = pd.Timestamp(end_date)
    if end_ts.day == 1 and end_ts == end_ts.normalize():
        last = (end_ts - pd.Timedelta(days=1)).to_period("M")
    else:
        last = end_ts.to_period("M")
    periods = pd.period_range(start, last, freq="M")
    return [p.strftime("%Y%m") for p in periods]


def download_nsw1_rrp_series(
    region: str = "NSW1",
    start_date: str = "2023-01-01",
    end_date: str = "2025-01-01",
    interval_minutes: int = 30,
    timeout: int = 60,
) -> pd.DataFrame:
    """
    Download AEMO Aggregated Price and Demand CSVs and resample RRP to interval_minutes.

    Source tag: aemo_nsw1_rrp. Field: RRP ($/MWh). Native resolution: 5 minutes.
    """
    frames: list[pd.DataFrame] = []
    months = _month_range(start_date, end_date)
    if not months:
        raise ValueError(f"Empty month range for {start_date}..{end_date}")

    for yyyymm in months:
        url = AEMO_PRICE_DEMAND_TMPL.format(yyyymm=yyyymm, region=region)
        resp = requests.get(url, timeout=timeout)
        if not resp.ok:
            raise RuntimeError(f"Failed to download {url}: HTTP {resp.status_code}")
        df = pd.read_csv(StringIO(resp.text))
        if "RRP" not in df.columns or "SETTLEMENTDATE" not in df.columns:
            raise RuntimeError(f"Unexpected columns in {url}: {list(df.columns)}")
        if "REGION" in df.columns:
            df = df[df["REGION"].astype(str).str.upper() == region.upper()]
        df = df[["SETTLEMENTDATE", "RRP"]].copy()
        df["SETTLEMENTDATE"] = pd.to_datetime(df["SETTLEMENTDATE"], dayfirst=False)
        df["RRP"] = pd.to_numeric(df["RRP"], errors="coerce")
        df = df.dropna()
        frames.append(df)
        print(f"Downloaded {yyyymm}: {len(df)} rows from {url}")

    all_df = pd.concat(frames, ignore_index=True)
    all_df = all_df.sort_values("SETTLEMENTDATE").drop_duplicates("SETTLEMENTDATE")
    all_df = all_df.set_index("SETTLEMENTDATE")
    resampled = all_df["RRP"].resample(f"{interval_minutes}min").mean().dropna()
    out = pd.DataFrame(
        {
            "settlementdate": resampled.index.astype(str),
            "price": np.clip(resampled.to_numpy(dtype=np.float32), 0.0, None),
            "source": "aemo_nsw1_rrp",
        }
    )
    return out


def _load_cache_if_trusted(cache_path: Path, *, require_real: bool) -> np.ndarray | None:
    if not cache_path.exists():
        return None
    df = pd.read_csv(cache_path)
    if "price" not in df.columns or len(df) == 0:
        return None
    source = str(df["source"].iloc[0]) if "source" in df.columns and len(df) else "unknown"
    if require_real and source != "aemo_nsw1_rrp":
        return None
    return df["price"].to_numpy(dtype=np.float32)


def fetch_aemo_prices(
    region: str = "NSW1",
    start_date: str = "2023-01-01",
    end_date: str = "2026-01-01",
    cache_path: str | Path = "data/aemo_nsw_prices.csv",
    fallback_seed: int = 42,
    prefer_real: bool = False,
    allow_synthetic_fallback: bool = True,
) -> np.ndarray:
    """
    Load AEMO wholesale prices.

    - If prefer_real / real cache path: download Aggregated Price and Demand
      NSW1 RRP (5-min → 30-min). Never treat synthetic_fallback as satisfying.
    - Else: use cache if present; try Current API snapshot; else synthetic.
    """
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    want_real = (
        prefer_real
        or "rrp" in cache_path.name.lower()
        or cache_path.name.lower().startswith("aemo_nsw1")
    )
    cached = _load_cache_if_trusted(cache_path, require_real=want_real)
    if cached is not None:
        return cached

    if want_real:
        try:
            dl_end = end_date
            if pd.Timestamp(end_date) > pd.Timestamp("2025-01-01"):
                dl_end = "2025-01-01"
            df = download_nsw1_rrp_series(
                region=region,
                start_date=start_date,
                end_date=dl_end,
            )
            df.to_csv(cache_path, index=False)
            return df["price"].to_numpy(dtype=np.float32)
        except Exception as exc:
            print(f"Real NSW1 RRP download failed: {exc}")
            if not allow_synthetic_fallback:
                raise

    if cache_path.exists() and not want_real:
        df = pd.read_csv(cache_path)
        if "price" in df.columns and len(df) > 0:
            return df["price"].to_numpy(dtype=np.float32)

    prices = None
    source = "synthetic_fallback"
    try:
        resp = requests.get(AEMO_API, timeout=15)
        if resp.ok:
            payload = resp.json()
            records = payload.get("Prices") or payload.get("Data") or []
            if records:
                df = pd.DataFrame(records)
                col = next((c for c in df.columns if "price" in c.lower()), None)
                if col:
                    prices = df[col].astype(float).to_numpy(dtype=np.float32)
                    source = "aemo_api_snapshot"
    except Exception:
        prices = None

    if prices is None or len(prices) < 100:
        if not allow_synthetic_fallback:
            raise RuntimeError("No real AEMO prices available and synthetic fallback disabled")
        prices = _synthetic_prices(start_date, end_date, seed=fallback_seed)
        source = "synthetic_fallback"

    out = pd.DataFrame({"price": prices, "source": source})
    out.to_csv(cache_path, index=False)
    return prices.astype(np.float32)


def load_price_series(config: dict) -> np.ndarray:
    aemo = config.get("aemo", {})
    return fetch_aemo_prices(
        region=aemo.get("region", "NSW1"),
        start_date=aemo.get("start_date", "2023-01-01"),
        end_date=aemo.get("end_date", "2026-01-01"),
        cache_path=aemo.get("cache_path", "data/aemo_nsw_prices.csv"),
        fallback_seed=aemo.get("fallback_seed", 42),
        prefer_real=bool(aemo.get("prefer_real", False)),
        allow_synthetic_fallback=bool(aemo.get("allow_synthetic_fallback", True)),
    )
