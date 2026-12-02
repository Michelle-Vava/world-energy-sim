"""The simulator: each country's energy demand and energy mix, year by year.

Demand: energy grows with population and with income per person, minus efficiency gains:

    energy[t+1] = energy[t] * (1 + population growth)
                            * (1 + income-per-person growth) ** income_elasticity
                            * (1 + intensity change)

The intensity change (efficiency) is either a fixed rate per country (from its own history),
or, with the income rule, depends on how rich the country is that year:

    intensity change = a + b * ln(income per person) + own-pattern offset

With b < 0, richer countries get more efficient faster, so their energy use levels off. The
optional offset keeps part of each country's own pattern on top of the shared rule.

Mix: each source's share drifts at its own yearly rate (solar up, coal down, ...), optionally
fading over time, then the shares are rescaled to add up to 100%. Energy from a source is
total * share, so the sources always add up to the total exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from energysim.data import SOURCES

#: The simulator's sources: the nine from the data, plus energy the data doesn't break down.
MIX = SOURCES + ["unspecified"]

#: Limits on the yearly intensity change the income rule may produce.
INTENSITY_LIMITS = (-0.05, 0.05)


@dataclass
class Inputs:
    """Everything the simulator needs, one entry per country (arrays line up with `iso_codes`)."""

    iso_codes: list[str]
    countries: list[str]
    #: Energy use in the base year, TWh. Shape (countries,).
    energy: np.ndarray
    #: Share of each source in `MIX` in the base year. Shape (countries, sources); rows add up to 1.
    shares: np.ndarray
    #: Yearly growth rates, e.g. 0.01 = 1% a year. Shape (countries,).
    pop_growth: np.ndarray
    gdppc_growth: np.ndarray
    #: Yearly change in energy needed per unit of activity; negative = getting more efficient.
    #: Used for every country without the income rule, and as the fallback with it.
    intensity_change: np.ndarray
    #: Yearly drift of each source's share (log scale; 0.05 ≈ +5% a year relative to the others).
    share_trends: np.ndarray
    #: How strongly energy use follows income: 0.6 means 1% richer per person -> 0.6% more energy.
    income_elasticity: float = 0.6
    #: Income per person in the base year (NaN where unknown). Needed for the income rule.
    gdppc: np.ndarray | None = None
    #: (a, b) in: intensity change = a + b * ln(income per person). None = fixed intensity change.
    income_rule: tuple[float, float] | None = None
    #: Per-country addition to the income rule's intensity change: each country's own pattern
    #: (how much more or less efficient it has been than the rule predicts). None = none.
    intensity_offset: np.ndarray | None = None
    #: Mix trends halve every this many years. None = they never fade.
    share_half_life: float | None = None
    #: How many countries needed a fallback value for each input (filled in by calibration).
    notes: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n, k = len(self.iso_codes), len(MIX)
        if len(self.countries) != n:
            raise ValueError("`countries` and `iso_codes` must be the same length")
        for name in ("energy", "pop_growth", "gdppc_growth", "intensity_change"):
            if getattr(self, name).shape != (n,):
                raise ValueError(f"`{name}` must have one value per country")
        for name in ("shares", "share_trends"):
            if getattr(self, name).shape != (n, k):
                raise ValueError(f"`{name}` must have one row per country and one column per source")
        if (self.energy < 0).any() or (self.shares < 0).any():
            raise ValueError("Energy and shares can't be negative")
        if not np.allclose(self.shares.sum(axis=1), 1.0):
            raise ValueError("Each country's shares must add up to 1")
        if self.gdppc is not None and self.gdppc.shape != (n,):
            raise ValueError("`gdppc` must have one value per country")
        if self.income_rule is not None and self.gdppc is None:
            raise ValueError("The income rule needs income per person (`gdppc`)")
        if self.intensity_offset is not None and self.intensity_offset.shape != (n,):
            raise ValueError("`intensity_offset` must have one value per country")
        if self.share_half_life is not None and self.share_half_life <= 0:
            raise ValueError("`share_half_life` must be positive")

    def demand_growth(self) -> np.ndarray:
        """Each country's first-year growth factor for total energy, without the income rule."""
        return (
            (1 + self.pop_growth)
            * (1 + self.gdppc_growth) ** self.income_elasticity
            * (1 + self.intensity_change)
        )

    def intensity(self, gdppc_now: np.ndarray | None) -> np.ndarray:
        """This year's intensity change for every country."""
        if self.income_rule is None or gdppc_now is None:
            return self.intensity_change
        a, b = self.income_rule
        offset = 0.0 if self.intensity_offset is None else self.intensity_offset
        known = np.isfinite(gdppc_now) & (gdppc_now > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            from_income = np.clip(a + b * np.log(gdppc_now) + offset, *INTENSITY_LIMITS)
        return np.where(known, from_income, self.intensity_change)


def simulate(
    inputs: Inputs,
    base_year: int,
    years: int,
    pop_path: np.ndarray | None = None,
    gdppc_path: np.ndarray | None = None,
) -> pd.DataFrame:
    """Run the model forward `years` years from `base_year`.

    `pop_path` and `gdppc_path` optionally give each year's growth rates, shape
    (years, countries); NaN entries fall back to the constant rates in `inputs`.

    Returns one row per country per year (base year included) with the total and every
    source in TWh.
    """
    n = len(inputs.iso_codes)
    for name, path in (("pop_path", pop_path), ("gdppc_path", gdppc_path)):
        if path is not None and path.shape != (years, n):
            raise ValueError(f"`{name}` must have one row per simulated year and one column per country")

    energy = inputs.energy.astype(float).copy()
    shares = inputs.shares.astype(float).copy()
    gdppc = None if inputs.gdppc is None else inputs.gdppc.astype(float).copy()

    frames = [_snapshot(inputs, base_year, energy, shares)]
    for step in range(1, years + 1):
        pop_g = _this_year(pop_path, step, inputs.pop_growth)
        income_g = _this_year(gdppc_path, step, inputs.gdppc_growth)

        energy = energy * (1 + pop_g) * (1 + income_g) ** inputs.income_elasticity * (1 + inputs.intensity(gdppc))
        if gdppc is not None:
            gdppc = gdppc * (1 + income_g)

        fade = 1.0 if inputs.share_half_life is None else 0.5 ** ((step - 1) / inputs.share_half_life)
        weights = shares * np.exp(inputs.share_trends * fade)
        shares = weights / weights.sum(axis=1, keepdims=True)
        frames.append(_snapshot(inputs, base_year + step, energy, shares))
    return pd.concat(frames, ignore_index=True)


def _this_year(path: np.ndarray | None, step: int, default: np.ndarray) -> np.ndarray:
    if path is None:
        return default
    row = path[step - 1]
    return np.where(np.isnan(row), default, row)


def _snapshot(inputs: Inputs, year: int, energy: np.ndarray, shares: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame(energy[:, None] * shares, columns=MIX)
    frame.insert(0, "total", energy)
    frame.insert(0, "year", year)
    frame.insert(0, "country", inputs.countries)
    frame.insert(0, "iso_code", inputs.iso_codes)
    return frame


@dataclass
class BalanceReport:
    #: Largest gap between the sum of the sources and the total, relative to the total.
    max_relative_gap: float
    #: Number of negative energy values anywhere in the results.
    negative_values: int

    def ok(self, tolerance: float = 1e-9) -> bool:
        return self.max_relative_gap <= tolerance and self.negative_values == 0


def check_balance(results: pd.DataFrame) -> BalanceReport:
    """Do the sources add up to the total in every country-year, with nothing negative?"""
    gap = (results[MIX].sum(axis=1) - results["total"]).abs() / results["total"].clip(lower=1e-12)
    negatives = int((results[["total", *MIX]] < 0).to_numpy().sum())
    return BalanceReport(max_relative_gap=float(gap.max()) if len(gap) else 0.0, negative_values=negatives)


def world_by_source(results: pd.DataFrame) -> pd.DataFrame:
    """World totals per year: the sum over all countries of the total and each source, TWh."""
    return results.groupby("year")[["total", *MIX]].sum()
