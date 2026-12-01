"""Step 3: check the simulator against real history.

The model is calibrated on data up to a base year only (2000 by default), then run forward and
compared with what actually happened. It's also compared with "hold still", the simplest
possible forecast: every country stays exactly as it was in the base year. A model that can't
beat that isn't adding anything.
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


def hold_still(inputs: Inputs) -> Inputs:
    """The same countries, but nothing changes: energy and mix stay as in the base year."""
    n = len(inputs.iso_codes)
    return replace(
        inputs,
        pop_growth=np.zeros(n),
        gdppc_growth=np.zeros(n),
        intensity_change=np.zeros(n),
        share_trends=np.zeros_like(inputs.share_trends),
    )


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
    #: Country comparison in the end year, for the model and for "hold still".
    model: pd.DataFrame
    naive: pd.DataFrame
    #: World totals per year over the compared countries: actual, model, hold_still (TWh).
    world: pd.DataFrame
    notes: dict[str, int]


def run_hindcast(energy: pd.DataFrame, base_year: int = 2000, end_year: int = 2019, window: int = 10) -> Hindcast:
    if end_year <= base_year:
        raise ValueError("The end year must be after the base year")

    # The model only ever sees data up to the base year.
    past = energy[energy["year"] <= base_year]
    inputs = calibrate(past, base_year, window)
    years = end_year - base_year
    model_run = simulate(inputs, base_year, years)
    naive_run = simulate(hold_still(inputs), base_year, years)

    actual = energy[(energy["year"].between(base_year, end_year)) & (energy["total"] > 0)]
    keys = ["iso_code", "year"]

    def world_totals(run: pd.DataFrame) -> pd.DataFrame:
        merged = run[keys + ["total"]].merge(actual[keys + ["total"]], on=keys, suffixes=("", "_actual"))
        return merged.groupby("year")[["total", "total_actual"]].sum()

    model_world, naive_world = world_totals(model_run), world_totals(naive_run)
    world = pd.DataFrame(
        {"actual": model_world["total_actual"], "model": model_world["total"], "hold_still": naive_world["total"]}
    )

    return Hindcast(
        base_year=base_year,
        end_year=end_year,
        window=window,
        model=compare_year(model_run, energy, end_year),
        naive=compare_year(naive_run, energy, end_year),
        world=world,
        notes=inputs.notes,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-year", type=int, default=2000, help="last year the model may see (default: 2000)")
    parser.add_argument("--to", type=int, default=2019, help="last year to compare (default: 2019, before the pandemic)")
    parser.add_argument("--window", type=int, default=10, help="years of history for trends (default: 10)")
    parser.add_argument("--top", type=int, default=20, help="how many of the biggest users to list (default: 20)")
    parser.add_argument("--target", type=float, default=0.10, help="error counted as a hit (default: 0.10 = 10%%)")
    args = parser.parse_args(argv)

    if not PROCESSED_PATH.exists():
        raise SystemExit(f"{PROCESSED_PATH} not found. Run `python -m energysim.prepare` first.")
    energy = pd.read_parquet(PROCESSED_PATH)
    h = run_hindcast(energy, args.base_year, args.to, args.window)
    model, naive = summarize(h.model), summarize(h.naive)

    print(
        f"Hindcast: calibrated on {h.base_year - h.window}-{h.base_year} only, "
        f"simulated to {h.end_year}, compared with what happened ({model.countries} countries)\n"
    )
    print(f"  {'In ' + str(h.end_year):<44}{'Model':>9}{'Hold still':>12}")
    rows = [
        ("World total error", model.world_error, naive.world_error, True),
        ("Country error, weighted by size", model.weighted_error, naive.weighted_error, False),
        ("Typical (median) country error", model.median_error, naive.median_error, False),
        ("Energy mix in the wrong source, weighted", model.mix_gap, naive.mix_gap, False),
    ]
    for label, m, n, signed in rows:
        fmt = "{:>+9.1%}{:>+12.1%}" if signed else "{:>9.1%}{:>12.1%}"
        print(f"  {label:<44}" + fmt.format(m, n))

    print("\nWorld total (TWh, compared countries)")
    print(f"  {'Year':<6}{'Actual':>10}{'Model':>10}{'Hold still':>12}")
    for year in sorted({y for y in range(h.base_year, h.end_year + 1, 5)} | {h.end_year}):
        w = h.world.loc[year]
        print(f"  {year:<6}{w['actual']:>10,.0f}{w['model']:>10,.0f}{w['hold_still']:>12,.0f}")

    top = h.model.head(args.top)
    naive_error = h.naive["error"]
    print(f"\nTop {args.top} energy users in {h.end_year}")
    print(f"  {'Country':<16}{'Actual':>9}{'Model':>9}{'Error':>8}{'Hold still':>12}{'Mix gap':>9}")
    for iso, row in top.iterrows():
        print(
            f"  {row['country']:<16}{row['actual']:>9,.0f}{row['simulated']:>9,.0f}"
            f"{row['error']:>+8.0%}{naive_error[iso]:>+12.0%}{row['mix_gap']:>9.0%}"
        )
    hits = int((top["error"].abs() <= args.target).sum())
    naive_hits = int((naive_error[top.index].abs() <= args.target).sum())
    print(f"\nWithin ±{args.target:.0%} of actual: model {hits} of {len(top)}, hold still {naive_hits} of {len(top)}")

    worst = top.reindex(top["error"].abs().sort_values(ascending=False).index).head(3)
    print("Biggest misses: " + ", ".join(f"{r['country']} ({r['error']:+.0%})" for _, r in worst.iterrows()))
    if h.notes:
        print("Countries given the typical (median) rate because of gaps: "
              + ", ".join(f"{name} for {count}" for name, count in h.notes.items()))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"hindcast_{h.base_year}_{h.end_year}.parquet"
    h.model.assign(hold_still_error=naive_error).reset_index().to_parquet(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
