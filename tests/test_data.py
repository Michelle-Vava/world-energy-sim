import math

import pandas as pd
import pytest

from energysim.data import (
    SOURCES,
    check_quality,
    clean,
    latest_complete_year,
    required_columns,
    world_totals,
)


def make_raw(rows: list[dict]) -> pd.DataFrame:
    """A small raw table with every required column; anything not given is missing (NaN)."""
    return pd.DataFrame([{col: row.get(col, math.nan) for col in required_columns()} for row in rows])


def country(name, iso, year, total, **sources):
    row = {"country": name, "iso_code": iso, "year": year, "primary_energy_consumption": total}
    row.update({f"{s}_consumption": v for s, v in sources.items()})
    return row


def test_keeps_only_real_countries():
    raw = make_raw(
        [
            country("Canada", "CAN", 2000, 100),
            country("World", "OWID_WRL", 2000, 1000),
            country("Europe", None, 2000, 300),
            country("Kenya", "KEN", 2000, 10),
        ]
    )
    assert list(clean(raw)["country"]) == ["Canada", "Kenya"]


def test_drops_early_years_and_unknown_totals():
    raw = make_raw(
        [
            country("Canada", "CAN", 1960, 50),
            country("Canada", "CAN", 1965, 60),
            country("Canada", "CAN", 1966, math.nan),
        ]
    )
    assert list(clean(raw)["year"]) == [1965]


def test_renames_columns_and_sorts():
    raw = make_raw([country("Kenya", "KEN", 2001, 11, coal=1), country("Canada", "CAN", 2000, 100)])
    energy = clean(raw)
    assert list(energy["iso_code"]) == ["CAN", "KEN"]
    assert {"total", *SOURCES} <= set(energy.columns)
    assert energy.loc[1, "coal"] == 1


def test_missing_column_is_named():
    raw = make_raw([country("Canada", "CAN", 2000, 100)]).drop(columns=["wind_consumption"])
    with pytest.raises(ValueError, match="wind_consumption"):
        clean(raw)


def full_mix(total, **overrides):
    """A mix where every source is 0 except the given ones."""
    mix = {s: 0.0 for s in SOURCES}
    mix.update(overrides)
    return country("X", "XXX", 2000, total, **mix)


def test_quality_report_checks_that_sources_add_up():
    rows = [
        {**full_mix(100, coal=60, gas=40), "country": "A", "iso_code": "AAA"},  # adds up exactly
        {**full_mix(100, coal=60, gas=41), "country": "B", "iso_code": "BBB"},  # 1% off: within 2%
        {**full_mix(100, coal=60, gas=50), "country": "C", "iso_code": "CCC"},  # 10% off
        country("D", "DDD", 2000, 100, coal=60),  # mix incomplete: not counted
    ]
    report = check_quality(clean(make_raw(rows)), pd.Series({2000: 800.0}))
    assert report.rows_with_full_mix == 3
    assert report.rows_mix_adds_up == 2
    assert report.mix_adds_up_share() == pytest.approx(2 / 3)
    assert report.coverage == {2000: pytest.approx(0.5)}  # 400 of 800 TWh


def test_world_totals_come_from_the_world_row():
    raw = make_raw([country("World", "OWID_WRL", 2000, 1000), country("Canada", "CAN", 2000, 100)])
    assert world_totals(raw).to_dict() == {2000: 1000.0}


def test_latest_complete_year_skips_a_partly_filled_year():
    codes = [f"C{letter}{letter}" for letter in "ABCDEFGHIJ"]  # CAA, CBB, ... (10 countries)
    rows = [country(code, code, 2020, 1) for code in codes]
    rows += [country(code, code, 2021, 1) for code in codes[:3]]  # 2021 only partly filled in
    energy = clean(make_raw(rows))
    assert latest_complete_year(energy) == 2020
