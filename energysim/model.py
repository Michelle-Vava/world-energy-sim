"""Step 2: the first simulator. Each country's energy demand and energy mix, year by year.

Demand: energy grows with population and with income per person, minus efficiency gains:

    energy[t+1] = energy[t] * (1 + population growth)
                            * (1 + income-per-person growth) ** income_elasticity
                            * (1 + intensity change)

Mix: each source's share drifts at its own yearly rate (solar up, coal down, ...), then the
shares are rescaled so they always add up to 100%. Energy from a source is total * share,
so the sources always add up to the total exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from energysim.data import SOURCES

#: The simulator's sources: the nine from the data, plus energy the data doesn't break down.
MIX = SOURCES + ["unspecified"]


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
    intensity_change: np.ndarray
    #: Yearly drift of each source's share (log scale; 0.05 ≈ +5% a year relative to the others).
    share_trends: np.ndarray
    #: How strongly energy use follows income: 0.6 means 1% richer per person -> 0.6% more energy.
    income_elasticity: float = 0.6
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

    def demand_growth(self) -> np.ndarray:
        """Each country's yearly growth factor for total energy (1.02 = +2% a year)."""
        return (
            (1 + self.pop_growth)
            * (1 + self.gdppc_growth) ** self.income_elasticity
            * (1 + self.intensity_change)
        )


def simulate(inputs: Inputs, base_year: int, years: int) -> pd.DataFrame:
    """Run the model forward `years` years from `base_year`.

    Returns one row per country per year (base year included) with the total and every
    source in TWh.
    """
    growth = inputs.demand_growth()
    drift = np.exp(inputs.share_trends)
    energy = inputs.energy.astype(float).copy()
    shares = inputs.shares.astype(float).copy()

    frames = [_snapshot(inputs, base_year, energy, shares)]
    for step in range(1, years + 1):
        energy = energy * growth
        weights = shares * drift
        shares = weights / weights.sum(axis=1, keepdims=True)
        frames.append(_snapshot(inputs, base_year + step, energy, shares))
    return pd.concat(frames, ignore_index=True)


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
