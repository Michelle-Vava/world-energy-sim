import numpy as np
import pandas as pd
import pytest

from energysim.data import SOURCES
from energysim.hindcast import compare_year, hold_still, run_hindcast, summarize
from energysim.model import MIX, simulate


def country_history(iso, years, total0, growth, coal=1.0, gas=0.0, pop_growth=0.01, gdp_growth=0.03):
    """A country that grows at fixed yearly rates with a fixed coal/gas mix."""
    rows = []
    for i, year in enumerate(years):
        total = total0 * (1 + growth) ** i
        row = {"country": iso, "iso_code": iso, "year": year, "total": total,
               "population": 1e6 * (1 + pop_growth) ** i, "gdp": 1e9 * (1 + gdp_growth) ** i}
        row.update({s: 0.0 for s in SOURCES})
        row["coal"], row["gas"] = total * coal, total * gas
        rows.append(row)
    return rows


YEARS = range(1990, 2011)


def steady_world():
    rows = country_history("AAA", YEARS, 100, 0.03, coal=0.7, gas=0.3)
    rows += country_history("BBB", YEARS, 50, 0.01, coal=0.2, gas=0.8)
    return pd.DataFrame(rows)


def test_model_is_exact_when_the_world_keeps_its_trends():
    h = run_hindcast(steady_world(), base_year=2000, end_year=2010, window=10)
    s = summarize(h.model)
    assert s.countries == 2
    assert s.weighted_error == pytest.approx(0, abs=1e-9)
    assert s.mix_gap == pytest.approx(0, abs=1e-9)
    # Holding still misses all the growth: country AAA is short by 1 - 1/1.03^10.
    assert h.naive.loc["AAA", "error"] == pytest.approx(1 / 1.03**10 - 1)
    assert np.allclose(h.world["model"], h.world["actual"])


def test_model_never_sees_the_future():
    energy = steady_world()
    changed = energy.copy()
    changed.loc[changed["year"] > 2000, "total"] *= 5  # the future goes wild
    a = run_hindcast(energy, 2000, 2010)
    b = run_hindcast(changed, 2000, 2010)
    # Same predictions; only the comparison with "actual" differs.
    assert np.allclose(a.model["simulated"], b.model["simulated"])
    assert not np.allclose(a.model["actual"], b.model["actual"])


def test_mix_gap_measures_how_much_of_the_mix_is_misplaced():
    def run(coal, gas):
        row = {"iso_code": "AAA", "country": "A", "year": 2000, "total": 100.0}
        row.update({s: 0.0 for s in MIX})
        row["coal"], row["gas"] = 100 * coal, 100 * gas
        return pd.DataFrame([row])

    actual = run(0.7, 0.3)
    assert compare_year(run(0.7, 0.3), actual, 2000)["mix_gap"].iloc[0] == pytest.approx(0)
    assert compare_year(run(0.5, 0.5), actual, 2000)["mix_gap"].iloc[0] == pytest.approx(0.2)
    assert compare_year(run(0.0, 1.0), actual, 2000)["mix_gap"].iloc[0] == pytest.approx(0.7)


def test_summary_weights_by_size_and_lets_world_misses_cancel():
    table = pd.DataFrame(
        {"actual": [100.0, 10.0], "simulated": [110.0, 5.0], "mix_gap": [0.1, 0.5]},
        index=["BIG", "SMA"],
    )
    table["error"] = table["simulated"] / table["actual"] - 1
    s = summarize(table)
    assert s.weighted_error == pytest.approx(15 / 110)  # |+10| + |-5| over 110
    assert s.world_error == pytest.approx(115 / 110 - 1)  # +10 and -5 partly cancel
    assert s.median_error == pytest.approx((0.1 + 0.5) / 2)
    assert s.mix_gap == pytest.approx((0.1 * 100 + 0.5 * 10) / 110)


def test_hold_still_keeps_everything_constant():
    from energysim.calibrate import calibrate

    inputs = calibrate(steady_world(), 2000)
    run = simulate(hold_still(inputs), 2000, 5)
    first, last = run[run["year"] == 2000], run[run["year"] == 2005]
    assert np.allclose(first[["total", *MIX]].to_numpy(), last[["total", *MIX]].to_numpy())


def test_end_year_must_be_after_base_year():
    with pytest.raises(ValueError):
        run_hindcast(steady_world(), 2000, 2000)
