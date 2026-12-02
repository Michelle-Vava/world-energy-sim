"""Step 4: export real history plus the projection as one JSON file for the web app.

Every country gets one value per year from the first year of data to the end of the
projection: actual data up to the base year, the simulator's projection after it.
Years without data are null.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from energysim.calibrate import base_mix, calibrate
from energysim.data import PROCESSED_PATH, latest_complete_year
from energysim.model import MIX, simulate

WEB_DIR = Path("data/web")
OUT_PATH = WEB_DIR / "energy.json"


def _num(value: float, digits: int = 2) -> float | None:
    return None if value is None or not math.isfinite(value) else round(float(value), digits)


def build_export(
    energy: pd.DataFrame,
    to_year: int = 2050,
    base_year: int | None = None,
    window: int = 10,
    half_life: float = 10.0,
    own_weight: float = 0.25,
) -> dict:
    base = base_year or latest_complete_year(energy)
    inputs = calibrate(
        energy[energy["year"] <= base], base, window, method="income",
        share_half_life=half_life, own_weight=own_weight,
    )
    projection = simulate(inputs, base, to_year - base)

    first = int(energy["year"].min())
    years = list(range(first, to_year + 1))
    index = {year: i for i, year in enumerate(years)}
    history = energy[energy["year"] <= base]
    by_country = {iso: rows for iso, rows in history.groupby("iso_code")}
    projected = {iso: rows for iso, rows in projection[projection["year"] > base].groupby("iso_code")}

    countries = []
    for i, iso in enumerate(inputs.iso_codes):
        total: list[float | None] = [None] * len(years)
        population: list[float | None] = [None] * len(years)
        sources: dict[str, list[float | None]] = {s: [None] * len(years) for s in MIX}

        base_population = math.nan
        for _, row in by_country[iso].iterrows():
            j = index[int(row["year"])]
            total[j] = _num(row["total"])
            population[j] = _num(row["population"], 0)
            for source, share in zip(MIX, base_mix(row)):
                sources[source][j] = _num(row["total"] * share)
            if int(row["year"]) == base:
                base_population = float(row["population"])

        for _, row in projected[iso].iterrows():
            year = int(row["year"])
            j = index[year]
            total[j] = _num(row["total"])
            population[j] = _num(base_population * (1 + inputs.pop_growth[i]) ** (year - base), 0)
            for source in MIX:
                sources[source][j] = _num(row[source])

        countries.append(
            {"iso": iso, "name": inputs.countries[i], "total": total, "population": population, "sources": sources}
        )

    rule = inputs.income_rule
    return {
        "sources": MIX,
        "firstYear": first,
        "lastActualYear": base,
        "lastYear": to_year,
        "years": years,
        "model": {
            "method": "income",
            "incomeElasticity": round(inputs.income_elasticity, 4),
            "rule": None if rule is None else [round(rule[0], 6), round(rule[1], 6)],
            "shareHalfLife": half_life,
            "ownWeight": own_weight,
        },
        "countries": countries,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--to", type=int, default=2050, help="last projected year (default: 2050)")
    parser.add_argument("--own-weight", type=float, default=0.25,
                        help="share of each country's own efficiency pattern to keep (default: 0.25, from step 3c tuning)")
    args = parser.parse_args(argv)

    if not PROCESSED_PATH.exists():
        raise SystemExit(f"{PROCESSED_PATH} not found. Run `python -m energysim.prepare` first.")
    data = build_export(pd.read_parquet(PROCESSED_PATH), to_year=args.to, own_weight=args.own_weight)

    WEB_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))
    size_mb = OUT_PATH.stat().st_size / 1_000_000
    print(
        f"Saved {OUT_PATH} ({size_mb:.1f} MB): {len(data['countries'])} countries, "
        f"actual {data['firstYear']}-{data['lastActualYear']}, projected to {data['lastYear']}"
    )


if __name__ == "__main__":
    main()
