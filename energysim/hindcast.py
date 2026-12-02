"""Step 3: check the simulator against real history.

Every version of the model is calibrated on data up to a base year only (2000 by default),
run forward, and compared with what actually happened:

- hold_still: nothing changes after the base year. The simplest forecast; the one to beat.
- trend: each country continues its own recent trends (step 2).
- income: efficiency from one rule fitted across all countries (richer countries level off),
  with mix trends that fade over time.
- income_economy: the same, but given the real population and GDP after the base year.
  It never sees real energy data after the base year; it tests whether the model turns a
  known economy into the right energy use.
- blend / blend_economy: the income rule plus part of each country's own pattern (how much
  more or less efficient it was than the rule), without and with the real economy.

How much of each country's own pattern to keep is tuned on an EARLIER period (1990 -> 2000 by
default), never on the period being scored, so the score isn't flattered by the tuning.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from energysim.calibrate import base_mix, calibrate
from energysim.data import PROCESSED_PATH
from energysim.model import MIX, Inputs, simulate

RESULTS_DIR = Path("data/results")

VARIANTS = {
    "hold_still": "Hold still",
    "trend": "Own trend",
    "income": "Rule",
    "income_economy": "Rule+econ",
    "blend": "Rule+own",
    "blend_economy": "Rule+own+econ",
}

#: Own-pattern weights tried when tuning.
WEIGHT_CANDIDATES = (0.0, 0.25, 0.5, 0.75, 1.0)


def hold_still(inputs: Inputs) -> Inputs:
    """The same countries, but nothing changes: energy and mix stay as in the base year."""
    n = len(inputs.iso_codes)
    return replace(
        inputs,
        pop_growth=np.zeros(n),
        gdppc_growth=np.zeros(n),
        intensity_change=np.zeros(n),
        share_trends=np.zeros_like(inputs.share_trends),
        income_rule=None,
        intensity_offset=None,
        share_half_life=None,
    )


def economy_paths(
    energy: pd.DataFrame, iso_codes: list[str], base_year: int, years: int
) -> tuple[np.ndarray, np.ndarray]:
    """Actual yearly growth of population and income per person after the base year.

    Shape (years, countries); NaN where the data has gaps. Only population and GDP are
    read, never energy.
    """
    economy = energy[["iso_code", "year", "population", "gdp"]]
    span = range(base_year, base_year + years + 1)
    pop = economy.pivot(index="year", columns="iso_code", values="population").reindex(index=span, columns=iso_codes)
    gdp = economy.pivot(index="year", columns="iso_code", values="gdp").reindex(index=span, columns=iso_codes)
    income = gdp / pop
    pop_growth = (pop / pop.shift(1) - 1).iloc[1:].to_numpy(dtype=float)
    income_growth = (income / income.shift(1) - 1).iloc[1:].to_numpy(dtype=float)
    return pop_growth, income_growth


def compare_year(simulated: pd.DataFrame, actual: pd.DataFrame, year: int) -> pd.DataFrame:
    """Simulated vs. actual for every country present in both, in one year, biggest users first.

    Columns: country, actual and simulated total (TWh), error (simulated / actual - 1), and
    mix_gap: the share of the energy mix assigned to the wrong source (0 = perfect mix,
    1 = completely different), i.e. half the sum of the share differences.
    """
    sim = simulated[simulated["year"] == year].set_index("iso_code")
    act = actual[(actual["year"] == year) & (actual["total"] > 0)].set_index("iso_code")
    common = sim.index.intersection(act.index)
    sim, act = sim.loc[common], act.loc[common]

    table = pd.DataFrame({"country": act["country"], "actual": act["total"], "simulated": sim["total"]})
    table["error"] = table["simulated"] / table["actual"] - 1
    sim_shares = sim[MIX].div(sim["total"], axis=0)
    act_shares = pd.DataFrame([base_mix(row) for _, row in act.iterrows()], index=act.index, columns=MIX)
    table["mix_gap"] = (sim_shares - act_shares).abs().sum(axis=1) / 2
    return table.sort_values("actual", ascending=False)


@dataclass
class Summary:
    countries: int
    #: All countries' misses added up, as a share of all actual energy: big countries count more.
    weighted_error: float
    #: The typical country's miss, ignoring size.
    median_error: float
    #: How far off the world total is (misses in opposite directions cancel out).
    world_error: float
    #: Share of the world's energy mix assigned to the wrong source, weighted by country size.
    mix_gap: float


def summarize(table: pd.DataFrame) -> Summary:
    actual, simulated = table["actual"], table["simulated"]
    return Summary(
        countries=len(table),
        weighted_error=float((simulated - actual).abs().sum() / actual.sum()),
        median_error=float(table["error"].abs().median()),
        world_error=float(simulated.sum() / actual.sum() - 1),
        mix_gap=float((table["mix_gap"] * actual).sum() / actual.sum()),
    )


@dataclass
class Hindcast:
    base_year: int
    end_year: int
    window: int
    #: Country comparison in the end year, per variant.
    tables: dict[str, pd.DataFrame]
    #: World totals per year over the compared countries: "actual" plus one column per variant (TWh).
    world: pd.DataFrame
    #: Inputs used by the income-rule variants (None if they weren't run).
    income_inputs: Inputs | None
    notes: dict[str, int]
    #: Own-pattern weight used by the blend variants.
    own_weight: float = 0.0


def run_hindcast(
    energy: pd.DataFrame,
    base_year: int = 2000,
    end_year: int = 2019,
    window: int = 10,
    half_life: float | None = 10.0,
    variants: tuple[str, ...] = tuple(VARIANTS),
    own_weight: float = 0.5,
) -> Hindcast:
    if end_year <= base_year:
        raise ValueError("The end year must be after the base year")
    unknown = set(variants) - set(VARIANTS)
    if unknown:
        raise ValueError(f"Unknown variants: {', '.join(sorted(unknown))}")

    # Calibration only ever sees data up to the base year.
    past = energy[energy["year"] <= base_year]
    years = end_year - base_year
    trend_inputs = calibrate(past, base_year, window)
    notes = dict(trend_inputs.notes)

    runs: dict[str, pd.DataFrame] = {}
    if "hold_still" in variants:
        runs["hold_still"] = simulate(hold_still(trend_inputs), base_year, years)
    if "trend" in variants:
        runs["trend"] = simulate(trend_inputs, base_year, years)

    income_inputs = None
    if "income" in variants or "income_economy" in variants:
        income_inputs = calibrate(past, base_year, window, method="income", share_half_life=half_life)
        notes.update(income_inputs.notes)
        if "income" in variants:
            runs["income"] = simulate(income_inputs, base_year, years)
        if "income_economy" in variants:
            pop_path, income_path = economy_paths(energy, income_inputs.iso_codes, base_year, years)
            runs["income_economy"] = simulate(income_inputs, base_year, years, pop_path, income_path)

    if "blend" in variants or "blend_economy" in variants:
        blend_inputs = calibrate(
            past, base_year, window, method="income", share_half_life=half_life, own_weight=own_weight
        )
        if "blend" in variants:
            runs["blend"] = simulate(blend_inputs, base_year, years)
        if "blend_economy" in variants:
            pop_path, income_path = economy_paths(energy, blend_inputs.iso_codes, base_year, years)
            runs["blend_economy"] = simulate(blend_inputs, base_year, years, pop_path, income_path)

    actual = energy[(energy["year"].between(base_year, end_year)) & (energy["total"] > 0)]
    keys = ["iso_code", "year"]
    world = None
    for name, run in runs.items():
        merged = run[keys + ["total"]].merge(actual[keys + ["total"]], on=keys, suffixes=("", "_actual"))
        totals = merged.groupby("year")[["total", "total_actual"]].sum()
        if world is None:
            world = pd.DataFrame({"actual": totals["total_actual"]})
        world[name] = totals["total"]

    return Hindcast(
        base_year=base_year,
        end_year=end_year,
        window=window,
        tables={name: compare_year(run, energy, end_year) for name, run in runs.items()},
        world=world if world is not None else pd.DataFrame(),
        income_inputs=income_inputs,
        notes=notes,
        own_weight=own_weight,
    )


def tune_own_weight(
    energy: pd.DataFrame,
    base_year: int = 1990,
    end_year: int = 2000,
    window: int = 10,
    half_life: float | None = 10.0,
    candidates: tuple[float, ...] = WEIGHT_CANDIDATES,
) -> tuple[float, dict[float, float]]:
    """Pick the own-pattern weight with the lowest size-weighted country error on an earlier
    period (given the real economy there). Returns the best weight and every candidate's error.
    """
    scores = {}
    for weight in candidates:
        h = run_hindcast(energy, base_year, end_year, window, half_life, ("blend_economy",), own_weight=weight)
        scores[weight] = summarize(h.tables["blend_economy"]).weighted_error
    best = min(scores, key=lambda w: (scores[w], w))  # ties go to the smaller weight
    return best, scores


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-year", type=int, default=2000, help="last year the model may see (default: 2000)")
    parser.add_argument("--to", type=int, default=2019, help="last year to compare (default: 2019, before the pandemic)")
    parser.add_argument("--window", type=int, default=10, help="years of history for trends (default: 10)")
    parser.add_argument("--half-life", type=float, default=10.0, help="years for mix trends to halve (default: 10)")
    parser.add_argument("--top", type=int, default=20, help="how many of the biggest users to list (default: 20)")
    parser.add_argument("--target", type=float, default=0.10, help="error counted as a hit (default: 0.10 = 10%%)")
    parser.add_argument("--own-weight", type=float, default=None,
                        help="own-pattern weight for the blend versions (default: tune it on --tune-base to --tune-to)")
    parser.add_argument("--tune-base", type=int, default=1990, help="tuning period start (default: 1990)")
    parser.add_argument("--tune-to", type=int, default=2000, help="tuning period end (default: 2000)")
    args = parser.parse_args(argv)

    if not PROCESSED_PATH.exists():
        raise SystemExit(f"{PROCESSED_PATH} not found. Run `python -m energysim.prepare` first.")
    energy = pd.read_parquet(PROCESSED_PATH)

    own_weight = args.own_weight
    if own_weight is None:
        if args.tune_to > args.base_year:
            raise SystemExit("The tuning period must end by the base year, so it never overlaps the scored period")
        own_weight, scores = tune_own_weight(energy, args.tune_base, args.tune_to, args.window, args.half_life)
        tried = ", ".join(f"{w:g} -> {e:.1%}" for w, e in scores.items())
        print(f"Tuning on {args.tune_base}-{args.tune_to} (country error, weighted): {tried}")
        print(f"Chosen own-pattern weight: {own_weight:g}\n")

    h = run_hindcast(energy, args.base_year, args.to, args.window, args.half_life, own_weight=own_weight)
    names = list(h.tables)
    summaries = {name: summarize(h.tables[name]) for name in names}
    width = 15

    print(
        f"Hindcast: calibrated on data up to {h.base_year} only, simulated to {h.end_year}, "
        f"compared with what happened ({summaries[names[0]].countries} countries)\n"
    )
    print(f"  {'In ' + str(h.end_year):<42}" + "".join(f"{VARIANTS[n]:>{width}}" for n in names))
    measures = [
        ("World total error", "world_error", True),
        ("Country error, weighted by size", "weighted_error", False),
        ("Typical (median) country error", "median_error", False),
        ("Energy mix in the wrong source, weighted", "mix_gap", False),
    ]
    for label, attr, signed in measures:
        values = {n: getattr(summaries[n], attr) for n in names}
        best = min(names, key=lambda n: abs(values[n]))
        cells = "".join(
            f"{values[n]:>{'+' if signed else ''}{width - 1}.1%}{'*' if n == best else ' '}" for n in names
        )
        print(f"  {label:<42}{cells}")
    print("  (* = best)")

    if h.income_inputs is not None and h.income_inputs.income_rule is not None:
        a, b = h.income_inputs.income_rule
        poor, rich = a + b * np.log(2_000), a + b * np.log(40_000)
        print(
            f"\nIncome rule, fitted on data before {h.base_year}: 1% richer per person -> "
            f"{h.income_inputs.income_elasticity:.2f}% more energy per person;\n"
            f"  efficiency change {poor:+.1%}/yr at $2,000 per person, {rich:+.1%}/yr at $40,000"
        )
    if "blend" in names or "blend_economy" in names:
        print(f"Rule+own versions keep {h.own_weight:g} of each country's own efficiency pattern")

    print("\nWorld total (TWh, compared countries)")
    print(f"  {'Year':<6}{'Actual':>{width}}" + "".join(f"{VARIANTS[n]:>{width}}" for n in names))
    for year in sorted({*range(h.base_year, h.end_year + 1, 5), h.end_year}):
        w = h.world.loc[year]
        print(f"  {year:<6}{w['actual']:>{width},.0f}" + "".join(f"{w[n]:>{width},.0f}" for n in names))

    first = h.tables[names[-1]]
    top = first.head(args.top).index
    print(f"\nTop {args.top} energy users in {h.end_year}: error of each version")
    print(f"  {'Country':<16}{'Actual':>9}" + "".join(f"{VARIANTS[n]:>{width}}" for n in names))
    for iso in top:
        row = first.loc[iso]
        cells = "".join(f"{h.tables[n].loc[iso, 'error']:>+{width}.0%}" for n in names)
        print(f"  {row['country']:<16}{row['actual']:>9,.0f}{cells}")
    hits = {n: int((h.tables[n].loc[top, "error"].abs() <= args.target).sum()) for n in names}
    print(f"\nWithin ±{args.target:.0%} of actual (top {args.top}): "
          + ", ".join(f"{VARIANTS[n].strip()} {hits[n]}" for n in names))

    if h.notes:
        print("Gaps filled: " + ", ".join(f"{name} for {count}" for name, count in h.notes.items()))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"hindcast_{h.base_year}_{h.end_year}.parquet"
    combined = first[["country", "actual"]].copy()
    for n in names:
        combined[f"{n}_simulated"] = h.tables[n]["simulated"]
        combined[f"{n}_error"] = h.tables[n]["error"]
    combined.reset_index().to_parquet(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
