"""Turning real history into simulator inputs.

For each country, the starting point is its base year, and the yearly rates come from the
`window` years before it: how fast its population, income per person and energy use grew,
and how fast each source's share changed. Run forward unchanged, the model continues those
trends. Scenarios (step 7) will change them.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from energysim.data import SOURCES
from energysim.model import MIX, Inputs

#: Shares smaller than this count as "basically none" when measuring how fast a share changes,
#: so a source going from 0% to 1% doesn't register as infinitely fast growth.
TINY_SHARE = 1e-3
#: Limit on how fast a share can drift per year (log scale), so a source that just appeared
#: doesn't take over the whole mix within a few decades.
MAX_SHARE_TREND = 0.10
#: Limits on yearly energy growth taken from history, to tame very noisy small countries.
ENERGY_GROWTH_LIMITS = (-0.10, 0.15)


def base_mix(row: pd.Series) -> np.ndarray:
    """Share of each source in `MIX` for one country-year.

    Missing sources count as 0. Whatever the sources don't explain goes to "unspecified".
    If the sources add up to more than the total (rounding in the data), they're scaled down.
    """
    total = float(row["total"])
    shares = np.zeros(len(MIX))
    if not total > 0:
        shares[-1] = 1.0
        return shares
    known = row[SOURCES].astype(float).fillna(0.0).clip(lower=0.0).to_numpy()
    covered = known.sum()
    if covered > total:
        known = known * (total / covered)
        covered = total
    shares[:-1] = known / total
    shares[-1] = (total - covered) / total
    return shares


def annual_rate(values: pd.Series, end_year: int, window: int) -> float:
    """Compound yearly growth of a series indexed by year.

    Measured over the `window` years ending at the latest year, at or before `end_year`,
    that has a value. NaN if that can't be measured (missing years or zero values).
    """
    v = values.dropna()
    v = v[v.index <= end_year]
    if v.empty:
        return math.nan
    last = int(v.index.max())
    first = last - window
    if first not in v.index or v[first] <= 0 or v[last] <= 0:
        return math.nan
    return float((v[last] / v[first]) ** (1 / window) - 1)


def calibrate(
    energy: pd.DataFrame, base_year: int, window: int = 10, income_elasticity: float = 0.6
) -> Inputs:
    """Simulator inputs for every country with energy data in `base_year`.

    Where a country's history is too patchy to measure a rate, it gets the median rate
    across all countries; `Inputs.notes` counts how often that happened.
    """
    base = energy[(energy["year"] == base_year) & (energy["total"] > 0)].sort_values("iso_code")
    if base.empty:
        raise ValueError(f"No countries have energy data for {base_year}")
    history = {iso: rows.set_index("year") for iso, rows in energy.groupby("iso_code")}

    iso_codes, countries, totals, shares, trends = [], [], [], [], []
    energy_growth, pop_growth, gdppc_growth = [], [], []
    start_year = base_year - window

    for _, row in base.iterrows():
        h = history[row["iso_code"]]
        mix_now = base_mix(row)
        iso_codes.append(row["iso_code"])
        countries.append(row["country"])
        totals.append(float(row["total"]))
        shares.append(mix_now)

        energy_growth.append(annual_rate(h["total"], base_year, window))
        pop_growth.append(annual_rate(h["population"], base_year, window))
        gdppc_growth.append(annual_rate(h["gdp"] / h["population"], base_year, window))

        trend = np.zeros(len(MIX))
        if start_year in h.index and h.loc[start_year, "total"] > 0:
            mix_then = base_mix(h.loc[start_year])
            trend = np.log(np.maximum(mix_now, TINY_SHARE) / np.maximum(mix_then, TINY_SHARE)) / window
            trend = np.clip(trend, -MAX_SHARE_TREND, MAX_SHARE_TREND)
            trend[mix_now == 0] = 0.0  # a source at zero stays at zero, so its trend doesn't matter
        trends.append(trend)

    notes: dict[str, int] = {}
    energy_growth_arr = _fill_with_median(np.array(energy_growth), "energy growth", notes)
    pop_growth_arr = _fill_with_median(np.array(pop_growth), "population growth", notes)
    gdppc_growth_arr = _fill_with_median(np.array(gdppc_growth), "income growth", notes)
    energy_growth_arr = np.clip(energy_growth_arr, *ENERGY_GROWTH_LIMITS)

    # Pick the intensity change that makes the model reproduce each country's own energy trend.
    intensity_change = (1 + energy_growth_arr) / (
        (1 + pop_growth_arr) * (1 + gdppc_growth_arr) ** income_elasticity
    ) - 1

    return Inputs(
        iso_codes=iso_codes,
        countries=countries,
        energy=np.array(totals),
        shares=np.array(shares),
        pop_growth=pop_growth_arr,
        gdppc_growth=gdppc_growth_arr,
        intensity_change=intensity_change,
        share_trends=np.array(trends),
        income_elasticity=income_elasticity,
        notes=notes,
    )


def _fill_with_median(values: np.ndarray, name: str, notes: dict[str, int]) -> np.ndarray:
    missing = np.isnan(values)
    if missing.any():
        notes[name] = int(missing.sum())
        median = np.nanmedian(values) if (~missing).any() else 0.0
        values = np.where(missing, median, values)
    return values
