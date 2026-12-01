"""Step 1: load Our World in Data's energy table, keep what the simulator needs, and check it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

RAW_URL = "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv"
RAW_PATH = Path("data/raw/owid-energy-data.csv")
PROCESSED_PATH = Path("data/processed/energy.parquet")

#: Energy sources, in the order the simulator uses them.
SOURCES = ["coal", "oil", "gas", "nuclear", "hydro", "solar", "wind", "biofuel", "other_renewable"]

#: Consumption by source starts in 1965 in the underlying data.
FIRST_YEAR = 1965

_ID = ["country", "iso_code", "year"]
_CONTEXT = ["population", "gdp"]
_TOTAL = "primary_energy_consumption"


def required_columns() -> list[str]:
    """Columns we need from the raw table."""
    return _ID + _CONTEXT + [_TOTAL] + [f"{s}_consumption" for s in SOURCES]


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m energysim.download` first.")
    return pd.read_csv(path)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Real countries only, from 1965, with a known total, and short column names.

    Regions and groups ("World", "Europe", "High-income countries") are dropped: they either
    have no ISO code or use Our World in Data's own codes, which start with "OWID_".
    """
    missing = [c for c in required_columns() if c not in raw.columns]
    if missing:
        raise ValueError(f"The energy table is missing columns: {', '.join(missing)}")

    df = raw[required_columns()].copy()
    is_country = df["iso_code"].fillna("").str.fullmatch(r"[A-Z]{3}")
    df = df[is_country & (df["year"] >= FIRST_YEAR) & df[_TOTAL].notna()]

    df = df.rename(columns={_TOTAL: "total", **{f"{s}_consumption": s for s in SOURCES}})
    df["year"] = df["year"].astype(int)
    return df.sort_values(["iso_code", "year"]).reset_index(drop=True)


def world_totals(raw: pd.DataFrame) -> pd.Series:
    """Our World in Data's own figure for total world energy, TWh, indexed by year."""
    world = raw[(raw["country"] == "World") & raw[_TOTAL].notna()]
    return world.set_index("year")[_TOTAL].astype(float)


@dataclass
class QualityReport:
    countries: int
    first_year: int
    last_year: int
    rows: int
    #: Rows where every source has a value.
    rows_with_full_mix: int
    #: Of those, rows where the sources add up to the total within the tolerance.
    rows_mix_adds_up: int
    #: Share of the world's total energy covered by the listed countries, by year.
    coverage: dict[int, float]

    def mix_adds_up_share(self) -> float:
        return self.rows_mix_adds_up / self.rows_with_full_mix if self.rows_with_full_mix else 0.0


def check_quality(energy: pd.DataFrame, world: pd.Series, tolerance: float = 0.02) -> QualityReport:
    """How trustworthy is the cleaned table?

    - Do the sources add up to the total (within `tolerance`, 2% by default)?
    - How much of the world's energy do the listed countries cover each year?
    """
    full = energy.dropna(subset=SOURCES)
    source_sum = full[SOURCES].sum(axis=1)
    adds_up = ((source_sum - full["total"]).abs() <= tolerance * full["total"]).sum()

    by_year = energy.groupby("year")["total"].sum()
    common_years = by_year.index.intersection(world.index)
    coverage = {int(y): float(by_year[y] / world[y]) for y in common_years if world[y] > 0}

    return QualityReport(
        countries=energy["iso_code"].nunique(),
        first_year=int(energy["year"].min()),
        last_year=int(energy["year"].max()),
        rows=len(energy),
        rows_with_full_mix=len(full),
        rows_mix_adds_up=int(adds_up),
        coverage=coverage,
    )


def latest_complete_year(energy: pd.DataFrame, share: float = 0.9) -> int:
    """The most recent year where at least `share` of the usual number of countries have data.

    The newest year in the table is often only partly filled in, so this avoids it.
    """
    counts = energy.groupby("year")["iso_code"].nunique()
    return int(counts[counts >= share * counts.max()].index.max())
