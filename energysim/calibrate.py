"""Turning real history into simulator inputs.

For each country, the starting point is its base year, and the yearly rates come from the
`window` years before it: how fast its population, income per person and energy use grew,
and how fast each source's share changed.

Two ways to set efficiency (the intensity change):

- "trend": each country continues its own recent trend.
- "income": one rule fitted across all countries, linking efficiency to how rich a country is.
  A single country's unusual decade (a collapse, a boom) then doesn't decide its whole future.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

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
#: Limit on a country's own-pattern offset from the income rule, per year.
MAX_OWN_PATTERN = 0.03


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


@dataclass
class IncomeRule:
    """Fitted across countries: yearly growth of energy use per person =
    elasticity * income growth + a + b * ln(income per person)."""

    a: float
    b: float
    elasticity: float
    #: How many country-periods the fit used.
    points: int

    def intensity_at(self, gdppc: float) -> float:
        return self.a + self.b * math.log(gdppc)


def fit_income_rule(
    energy: pd.DataFrame, base_year: int, span: int = 5, spans: int = 4, min_points: int = 10
) -> IncomeRule:
    """Fit the income rule on every country's history before `base_year`.

    Each country contributes one point per `span`-year period (the last `spans` periods
    before the base year): its energy-per-person growth, income growth, and income level at
    the start. Periods with extreme swings (wars, collapses, breaks in the data) are left out.
    Bigger countries count a bit more (weight = square root of their energy use).
    """
    growth_epc, growth_income, log_income, weight = [], [], [], []
    for _, rows in energy[energy["year"] <= base_year].groupby("iso_code"):
        h = rows.set_index("year")
        for k in range(spans):
            end = base_year - k * span
            start = end - span
            if start not in h.index or end not in h.index:
                continue
            s, e = h.loc[start], h.loc[end]
            values = [s["total"], e["total"], s["population"], e["population"], s["gdp"], e["gdp"]]
            if not all(v > 0 for v in values):  # also false for NaN
                continue
            epc = ((e["total"] / e["population"]) / (s["total"] / s["population"])) ** (1 / span) - 1
            income = ((e["gdp"] / e["population"]) / (s["gdp"] / s["population"])) ** (1 / span) - 1
            if abs(epc) > 0.2 or abs(income) > 0.3:
                continue
            growth_epc.append(epc)
            growth_income.append(income)
            log_income.append(math.log(s["gdp"] / s["population"]))
            weight.append(math.sqrt(s["total"]))

    if len(growth_epc) < min_points:
        raise ValueError(f"Only {len(growth_epc)} usable country-periods before {base_year}; need {min_points}")

    sqrt_w = np.sqrt(np.array(weight))
    X = np.column_stack([growth_income, np.ones(len(growth_epc)), log_income]) * sqrt_w[:, None]
    y = np.array(growth_epc) * sqrt_w
    (elasticity, a, b), *_ = np.linalg.lstsq(X, y, rcond=None)
    return IncomeRule(a=float(a), b=float(b), elasticity=float(np.clip(elasticity, 0.0, 1.5)), points=len(growth_epc))


def latest_value(values: pd.Series, end_year: int, max_age: int) -> float:
    """The most recent value at or before `end_year`, if it's at most `max_age` years old."""
    v = values.dropna()
    v = v[(v.index <= end_year) & (v.index >= end_year - max_age)]
    return float(v.iloc[-1]) if not v.empty else math.nan


def calibrate(
    energy: pd.DataFrame,
    base_year: int,
    window: int = 10,
    income_elasticity: float = 0.6,
    method: str = "trend",
    share_half_life: float | None = None,
    own_weight: float = 0.0,
) -> Inputs:
    """Simulator inputs for every country with energy data in `base_year`.

    `method` is "trend" (each country keeps its own efficiency trend) or "income" (efficiency
    from the income rule, fitted on all countries; `income_elasticity` is then fitted too).

    With the income rule, `own_weight` (0 to 1) keeps part of each country's own pattern:
    how much more or less efficient it was than the rule during the calibration window.
    0 = pure rule, 1 = the country's full own pattern on top of the rule.

    Where a country's history is too patchy to measure a rate, it gets the median rate
    across all countries; `Inputs.notes` counts how often that happened.
    """
    if method not in ("trend", "income"):
        raise ValueError(f"Unknown method {method!r}; use 'trend' or 'income'")
    if not 0.0 <= own_weight <= 1.0:
        raise ValueError("`own_weight` must be between 0 and 1")
    rule = fit_income_rule(energy, base_year) if method == "income" else None
    if rule is not None:
        income_elasticity = rule.elasticity

    base = energy[(energy["year"] == base_year) & (energy["total"] > 0)].sort_values("iso_code")
    if base.empty:
        raise ValueError(f"No countries have energy data for {base_year}")
    history = {iso: rows.set_index("year") for iso, rows in energy.groupby("iso_code")}

    iso_codes, countries, totals, shares, trends = [], [], [], [], []
    energy_growth, pop_growth, gdppc_growth, gdppc_level = [], [], [], []
    start_year = base_year - window

    for _, row in base.iterrows():
        h = history[row["iso_code"]]
        mix_now = base_mix(row)
        iso_codes.append(row["iso_code"])
        countries.append(row["country"])
        totals.append(float(row["total"]))
        shares.append(mix_now)

        income = h["gdp"] / h["population"]
        energy_growth.append(annual_rate(h["total"], base_year, window))
        pop_growth.append(annual_rate(h["population"], base_year, window))
        gdppc_growth.append(annual_rate(income, base_year, window))
        gdppc_level.append(latest_value(income, base_year, window))

        trend = np.zeros(len(MIX))
        if start_year in h.index and h.loc[start_year, "total"] > 0:
            mix_then = base_mix(h.loc[start_year])
            trend = np.log(np.maximum(mix_now, TINY_SHARE) / np.maximum(mix_then, TINY_SHARE)) / window
            trend = np.clip(trend, -MAX_SHARE_TREND, MAX_SHARE_TREND)
            trend[mix_now == 0] = 0.0  # a source at zero stays at zero, so its trend doesn't matter
        trends.append(trend)

    notes: dict[str, int] = {}
    own_energy_trend = ~np.isnan(np.array(energy_growth))  # measured, not filled in with the median
    energy_growth_arr = _fill_with_median(np.array(energy_growth), "energy growth", notes)
    pop_growth_arr = _fill_with_median(np.array(pop_growth), "population growth", notes)
    gdppc_growth_arr = _fill_with_median(np.array(gdppc_growth), "income growth", notes)
    energy_growth_arr = np.clip(energy_growth_arr, *ENERGY_GROWTH_LIMITS)
    gdppc_level_arr = np.array(gdppc_level)
    if rule is not None and np.isnan(gdppc_level_arr).any():
        notes["income level (kept own trend)"] = int(np.isnan(gdppc_level_arr).sum())

    # The intensity change that makes the model reproduce each country's own energy trend:
    # used by the "trend" method, and as the fallback where the income rule can't apply.
    intensity_change = (1 + energy_growth_arr) / (
        (1 + pop_growth_arr) * (1 + gdppc_growth_arr) ** income_elasticity
    ) - 1

    # Own pattern: the country's own intensity change minus what the rule predicts at its
    # income level in the middle of the calibration window.
    offset = None
    if rule is not None and own_weight > 0:
        mid_income = gdppc_level_arr / (1 + gdppc_growth_arr) ** (window / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            residual = intensity_change - (rule.a + rule.b * np.log(mid_income))
        residual = np.clip(residual, -MAX_OWN_PATTERN, MAX_OWN_PATTERN)
        usable = np.isfinite(residual) & own_energy_trend
        offset = np.where(usable, own_weight * residual, 0.0)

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
        gdppc=gdppc_level_arr,
        income_rule=None if rule is None else (rule.a, rule.b),
        intensity_offset=offset,
        share_half_life=share_half_life,
        notes=notes,
    )


def _fill_with_median(values: np.ndarray, name: str, notes: dict[str, int]) -> np.ndarray:
    missing = np.isnan(values)
    if missing.any():
        notes[name] = int(missing.sum())
        median = np.nanmedian(values) if (~missing).any() else 0.0
        values = np.where(missing, median, values)
    return values
