"""
data_loader.py
==============
Dukascopy tick data downloader for G10 FX pairs.

Dukascopy distributes historical tick data in hourly .bi5 files (LZMA-compressed
binary). Each 20-byte record encodes:
    - timestamp  : uint32  — milliseconds from the top of the hour
    - ask_raw    : uint32  — ask price as integer (multiply by point_value)
    - bid_raw    : uint32  — bid price as integer
    - ask_volume : float32 — quoted size on the ask, in millions
    - bid_volume : float32 — quoted size on the bid, in millions

These are top-of-book QUOTES: the feed contains no trades and no traded volume.

Usage
-----
    from src.data_loader import DukascopyLoader

    loader = DukascopyLoader(instrument="EURUSD", cache_dir="data/raw")
    df = loader.load(start="2023-01-02", end="2023-01-06")
    print(df.head())
"""

import os
import struct
import lzma
import time
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import requests
import pandas as pd
import numpy as np
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BASE_URL = (
    "https://datafeed.dukascopy.com/datafeed"
    "/{instrument}/{year}/{month:02d}/{day:02d}/{hour:02d}h_ticks.bi5"
)

# Price multiplier: raw integer → actual price
POINT_VALUE: dict[str, float] = {
    "EURUSD": 1e-5,
    "GBPUSD": 1e-5,
    "AUDUSD": 1e-5,
    "NZDUSD": 1e-5,
    "USDCAD": 1e-5,
    "USDCHF": 1e-5,
    "USDJPY": 1e-3,
    "EURJPY": 1e-3,
    "GBPJPY": 1e-3,
    "EURGBP": 1e-5,
}

# Trading hours with notable liquidity gaps (UTC)
ILLIQUID_HOURS = frozenset()          # keep all hours; filter downstream if needed

RECORD_SIZE = 20                       # bytes per tick
RECORD_FMT  = ">IIIff"               # big-endian: uint32, uint32, uint32, float32, float32

REQUEST_DELAY = 0.3                    # polite delay between HTTP requests (seconds)
MAX_RETRIES   = 3


# ---------------------------------------------------------------------------
# Core download & parse
# ---------------------------------------------------------------------------

def _parse_bi5(raw_bytes: bytes, dt_hour: datetime, point: float) -> Optional[pd.DataFrame]:
    """Decompress and parse one .bi5 binary blob into a DataFrame."""
    if not raw_bytes:
        return None
    try:
        data = lzma.decompress(raw_bytes)
    except lzma.LZMAError:
        return None

    n = len(data) // RECORD_SIZE
    if n == 0:
        return None

    rows = []
    base = dt_hour.replace(minute=0, second=0, microsecond=0)
    for i in range(n):
        offset = i * RECORD_SIZE
        ts_ms, ask_raw, bid_raw, ask_vol, bid_vol = struct.unpack_from(
            RECORD_FMT, data, offset
        )
        rows.append((
            base + timedelta(milliseconds=int(ts_ms)),
            round(ask_raw * point, 6),
            round(bid_raw * point, 6),
            float(ask_vol),
            float(bid_vol),
        ))

    return pd.DataFrame(rows, columns=["timestamp", "ask", "bid", "ask_volume", "bid_volume"])


def _download_hour(session: requests.Session, instrument: str, dt: datetime) -> Optional[bytes]:
    """Download raw bytes for one instrument-hour; returns None if unavailable."""
    # Dukascopy month index is 0-based
    url = BASE_URL.format(
        instrument=instrument,
        year=dt.year,
        month=dt.month - 1,
        day=dt.day,
        hour=dt.hour,
    )
    for attempt in range(MAX_RETRIES):
        try:
            resp = session.get(url, timeout=20)
            if resp.status_code == 200 and resp.content:
                return resp.content
            return None
        except requests.RequestException as exc:
            wait = 2 ** attempt
            logger.warning(f"Retry {attempt+1}/{MAX_RETRIES} for {url} — {exc}. Waiting {wait}s")
            time.sleep(wait)
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class DukascopyLoader:
    """
    Download, cache, and load Dukascopy FX tick data.

    Parameters
    ----------
    instrument : str
        FX pair (e.g. 'EURUSD'). Must be in POINT_VALUE registry.
    cache_dir : str or Path
        Directory for caching hourly Parquet files. Each file covers one day.
    """

    def __init__(self, instrument: str = "EURUSD", cache_dir: str | Path = "data/raw"):
        instrument = instrument.upper()
        if instrument not in POINT_VALUE:
            raise ValueError(f"Unknown instrument '{instrument}'. Available: {list(POINT_VALUE)}")
        self.instrument = instrument
        self.cache_dir   = Path(cache_dir) / instrument
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._point = POINT_VALUE[instrument]
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "Mozilla/5.0 (academic research)"})

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _cache_path(self, date: datetime) -> Path:
        return self.cache_dir / f"{date.strftime('%Y-%m-%d')}.parquet"

    def _day_is_cached(self, date: datetime) -> bool:
        return self._cache_path(date).exists()

    def _download_day(self, date: datetime) -> Optional[pd.DataFrame]:
        """Download all 24 hours for a given date; skip weekends."""
        # FX markets are closed Saturday (most of the day) and early Sunday UTC
        if date.weekday() == 5:   # Saturday
            return None

        frames = []
        for hour in range(24):
            dt = date.replace(hour=hour)
            raw = _download_hour(self._session, self.instrument, dt)
            if raw:
                df = _parse_bi5(raw, dt, self._point)
                if df is not None:
                    frames.append(df)
            time.sleep(REQUEST_DELAY)

        if not frames:
            return None

        day_df = pd.concat(frames, ignore_index=True)
        day_df.sort_values("timestamp", inplace=True)
        day_df.reset_index(drop=True, inplace=True)
        day_df.to_parquet(self._cache_path(date), index=False)
        logger.info(f"  Cached {len(day_df):,} ticks for {date.date()} → {self._cache_path(date).name}")
        return day_df

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def load(
        self,
        start: str,
        end: str,
        force_download: bool = False,
    ) -> pd.DataFrame:
        """
        Load tick data for [start, end] inclusive, downloading if necessary.

        Parameters
        ----------
        start, end : str
            ISO date strings, e.g. '2023-01-02'.
        force_download : bool
            If True, re-download even if cache exists.

        Returns
        -------
        pd.DataFrame with columns: timestamp, ask, bid, ask_volume, bid_volume
        """
        start_dt = datetime.strptime(start, "%Y-%m-%d")
        end_dt   = datetime.strptime(end,   "%Y-%m-%d")

        date_range = []
        current = start_dt
        while current <= end_dt:
            date_range.append(current)
            current += timedelta(days=1)

        frames = []
        for date in tqdm(date_range, desc=f"Loading {self.instrument}"):
            if not force_download and self._day_is_cached(date):
                df = pd.read_parquet(self._cache_path(date))
            else:
                df = self._download_day(date)
            if df is not None and len(df) > 0:
                frames.append(df)

        if not frames:
            raise RuntimeError(f"No data found for {self.instrument} between {start} and {end}.")

        out = pd.concat(frames, ignore_index=True)
        out["timestamp"] = pd.to_datetime(out["timestamp"])
        out.sort_values("timestamp", inplace=True)
        out.reset_index(drop=True, inplace=True)
        return out

    def load_with_derived(self, start: str, end: str) -> pd.DataFrame:
        """
        Load tick data and add derived columns used throughout the project.

        Added columns
        -------------
        mid        : midpoint price (ask+bid)/2
        spread     : ask - bid (absolute)
        spread_bps : spread in basis points relative to mid
        log_return : log-return of mid price (tick-by-tick)
        """
        df = self.load(start, end)

        df["mid"]        = (df["ask"] + df["bid"]) / 2
        df["spread"]     = df["ask"] - df["bid"]
        df["spread_bps"] = df["spread"] / df["mid"] * 1e4   # bps

        # Log-returns on mid
        df["log_return"] = np.log(df["mid"]).diff()

        # UTC hour label (for intraday grouping)
        df["hour_utc"]  = df["timestamp"].dt.hour
        df["weekday"]   = df["timestamp"].dt.dayofweek  # 0=Mon … 4=Fri
        df["date"]      = df["timestamp"].dt.date

        # Session label — added here so df['session'] works in notebooks
        # without needing MicrostructureAnalyzer
        def _session(h: int) -> str:
            if h < 7:   return "Tokyo"
            if h < 12:  return "London"
            if h < 16:  return "Overlap"
            if h < 21:  return "NewYork"
            return "Off-Hours"

        df["session"] = df["hour_utc"].map(_session)

        return df


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def load_eurusd(start: str = "2023-01-02", end: str = "2023-03-31") -> pd.DataFrame:
    """Shortcut: load EURUSD with derived columns."""
    loader = DukascopyLoader("EURUSD", cache_dir="data/raw")
    return loader.load_with_derived(start, end)
