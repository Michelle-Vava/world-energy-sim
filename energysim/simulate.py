"""Project every country's energy use and mix forward from a base year, following recent trends."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from energysim.calibrate import calibrate
from energysim.data import PROCESSED_PATH, latest_complete_year
from energysim.model import MIX, check_balance, simulate, world_by_source

RESULTS_DIR = Path("data/results")

_SHORT = {
    "coal": "coal",
    "oil": "oil",
    "gas": "gas",
    "nuclear": "nucl",
    "hydro": "hydro",
    "solar": "solar",
    "wind": "wind",
    "biofuel": "bio",
    "other_renewable": "o.ren",
    "unspecified": "unsp",
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-year", type=int, help="start year (default: latest complete year)")
    parser.add_argument("--to", type=int, default=2050, help="last year to simulate (default: 2050)")
    parser.add_argument("--window", type=int, default=10, help="years of history for trends (default: 10)")
    # Defaults chosen by the step 3b history check, where the income rule with fading mix
    # trends beat both "hold still" and each country's own trend on every measure.
    parser.add_argument("--method", choices=["trend", "income"], default="income",
                        help="efficiency from the income rule, or each country's own trend (default: income)")
    parser.add_argument("--half-life", type=float, default=10.0,
                        help="years for mix trends to halve (default: 10)")
    # 0.25 was chosen by tuning on 1990-2000, and it improved the 2000-2019 check (step 3c).
    parser.add_argument("--own-weight", type=float, default=0.25,
                        help="share of each country's own efficiency pattern kept on top of the income rule (default: 0.25)")
    args = parser.parse_args(argv)

    if not PROCESSED_PATH.exists():
        raise SystemExit(f"{PROCESSED_PATH} not found. Run `python -m energysim.prepare` first.")
    energy = pd.read_parquet(PROCESSED_PATH)
    base = args.base_year or latest_complete_year(energy)
    if args.to <= base:
        raise SystemExit(f"--to ({args.to}) must be after the base year ({base})")

    inputs = calibrate(
        energy, base, args.window, method=args.method, share_half_life=args.half_life,
        own_weight=args.own_weight if args.method == "income" else 0.0,
    )
    results = simulate(inputs, base, args.to - base)
    balance = check_balance(results)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"trend_{base}_{args.to}.parquet"
    results.to_parquet(out, index=False)

    print(f"Trend projection {base}-{args.to}: {len(inputs.iso_codes)} countries, trends from the {args.window} years before {base}")
    print("(Where current trends lead, not a forecast.)\n")

    world = world_by_source(results)
    milestones = sorted({base, *[y for y in (2030, 2040) if base < y < args.to], args.to})
    print("World energy mix")
    print(f"  {'Year':<6}{'Total TWh':>11}" + "".join(f"{_SHORT[s]:>7}" for s in MIX))
    for year in milestones:
        row = world.loc[year]
        print(f"  {year:<6}{row['total']:>11,.0f}" + "".join(f"{row[s] / row['total']:>7.1%}" for s in MIX))

    print(f"\nTop 5 energy users in {args.to} (TWh)")
    final = results[results["year"] == args.to].nlargest(5, "total")
    start = results[results["year"] == base].set_index("iso_code")["total"]
    for _, row in final.iterrows():
        change = row["total"] / start[row["iso_code"]] - 1
        print(f"  {row['country']:<16}{row['total']:>10,.0f}   ({change:+.0%} vs {base})")

    status = "OK" if balance.ok() else "PROBLEM"
    print(
        f"\nEnergy balance: {status}. Largest gap between sources and total: "
        f"{balance.max_relative_gap:.1e}; negative values: {balance.negative_values}"
    )
    if inputs.notes:
        filled = ", ".join(f"{name} for {count}" for name, count in inputs.notes.items())
        print(f"Countries given the typical (median) rate because of gaps: {filled}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
