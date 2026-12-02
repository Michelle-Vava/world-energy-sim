import math

import numpy as np
import pandas as pd
import pytest

from energysim.calibrate import calibrate
from energysim.data import SOURCES
from energysim.hindcast import (
    VARIANTS,
    WEIGHT_CANDIDATES,
    compare_year,
    economy_paths,
    hold_still,
    run_hindcast,
    summarize,
    tune_own_weight,
)
from energysim.model import MIX, simulate


def country_history(iso, years, total0, growth, coal=1.0, gas=0.0, pop_growth=0.01, gdp_growth=0.03, gdppc0=1000.0):
    """A country that grows at fixed yearly rates with a fixed coal/gas mix."""
    rows = []
    for i, year in enumerate(years):
        total = total0 * (1 + growth) ** i
        pop = 1e6 * (1 + pop_growth) ** i
        row = {"country": iso, "iso_code": iso, "year": year, "total": total,
               "population": pop, "gdp": gdppc0 * 1e6 * (1 + gdp_growth) ** i}
        row.update({s: 0.0 for s in SOURCES})
        row["coal"], row["gas"] = total * coal, total * gas
        rows.append(row)
    return rows


YEARS = range(1990, 2011)


def steady_world():
    rows = country_history("AAA", YEARS, 100, 0.03, coal=0.7, gas=0.3)
    rows += country_history("BBB", YEARS, 50, 0.01, coal=0.2, gas=0.8)
    return pd.DataFrame(rows)


def rule_world(a=0.02, b=-0.004, c=0.7, start=1980, end=2010):
    """Countries whose energy use follows the income rule exactly (one rate per 5-year period)."""
    levels = [1_000, 3_000, 10_000, 30_000, 60_000, 2_000, 20_000]
    growths = [0.05, 0.02, 0.03, 0.01, 0.015, 0.04, 0.025]
    rows = []
    for i, (gdppc, g) in enumerate(zip(levels, growths)):
        iso = "C" + chr(65 + i) * 2
        pop, total, gdp = 1e6, 100.0 * (i + 1), gdppc * 1e6
        for year in range(start, end + 1):
            if (year - start) % 5 == 0:
                rate = c * g + a + b * math.log(gdp / pop)
            row = {"country": iso, "iso_code": iso, "year": year, "total": total, "population": pop, "gdp": gdp}
            row.update({s: 0.0 for s in SOURCES})
            row["coal"] = total
            rows.append(row)
            total *= 1 + rate
            gdp *= 1 + g
    return pd.DataFrame(rows)


def test_own_trend_is_exact_when_the_world_keeps_its_trends():
    h = run_hindcast(steady_world(), 2000, 2010, variants=("hold_still", "trend"))
    s = summarize(h.tables["trend"])
    assert s.countries == 2
    assert s.weighted_error == pytest.approx(0, abs=1e-9)
    assert s.mix_gap == pytest.approx(0, abs=1e-9)
    # Holding still misses all the growth: country AAA is short by 1 - 1/1.03^10.
    assert h.tables["hold_still"].loc["AAA", "error"] == pytest.approx(1 / 1.03**10 - 1)
    assert np.allclose(h.world["trend"], h.world["actual"])


def test_all_variants_run_and_cover_the_same_countries():
    h = run_hindcast(rule_world(), 2000, 2010)
    assert list(h.tables) == list(VARIANTS)
    indexes = [set(t.index) for t in h.tables.values()]
    assert all(ix == indexes[0] for ix in indexes)
    assert set(h.world.columns) == {"actual", *VARIANTS}
    assert h.income_inputs is not None and h.income_inputs.income_rule is not None


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_no_variant_ever_sees_future_energy_data(variant):
    energy = rule_world()
    changed = energy.copy()
    changed.loc[changed["year"] > 2000, ["total", "coal"]] *= 5  # future energy goes wild
    a = run_hindcast(energy, 2000, 2010, variants=(variant,)).tables[variant]
    b = run_hindcast(changed, 2000, 2010, variants=(variant,)).tables[variant]
    assert np.allclose(a["simulated"], b["simulated"])
    assert not np.allclose(a["actual"], b["actual"])


def test_real_economy_variant_does_use_the_real_economy():
    energy = rule_world()
    richer = energy.copy()
    richer.loc[richer["year"] > 2000, "gdp"] *= 2  # same past, a much richer future
    a = run_hindcast(energy, 2000, 2010, variants=("income_economy",)).tables["income_economy"]
    b = run_hindcast(richer, 2000, 2010, variants=("income_economy",)).tables["income_economy"]
    assert (b["simulated"] > a["simulated"]).all()


def test_economy_paths_are_yearly_growth_with_gaps_as_nan():
    rows = country_history("AAA", range(2000, 2004), 100, 0.0, pop_growth=0.02, gdp_growth=0.05)
    energy = pd.DataFrame(rows)
    energy.loc[energy["year"] == 2002, "gdp"] = math.nan
    pop, income = economy_paths(energy, ["AAA"], 2000, 3)
    assert pop.shape == income.shape == (3, 1)
    assert np.allclose(pop[:, 0], 0.02)
    assert income[0, 0] == pytest.approx(1.05 / 1.02 - 1)
    assert np.isnan(income[1, 0]) and np.isnan(income[2, 0])  # both years touching the gap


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
    inputs = calibrate(rule_world(), 2000, method="income", share_half_life=5)
    run = simulate(hold_still(inputs), 2000, 5)
    first, last = run[run["year"] == 2000], run[run["year"] == 2005]
    assert np.allclose(first[["total", *MIX]].to_numpy(), last[["total", *MIX]].to_numpy())


def test_tuning_tries_every_weight_and_picks_the_lowest_error():
    best, scores = tune_own_weight(rule_world(), base_year=1990, end_year=2000)
    assert set(scores) == set(WEIGHT_CANDIDATES)
    assert scores[best] == min(scores.values())


def test_blend_with_zero_weight_matches_the_plain_rule():
    h = run_hindcast(rule_world(), 2000, 2010, variants=("income", "blend"), own_weight=0.0)
    assert np.allclose(h.tables["income"]["simulated"], h.tables["blend"]["simulated"])


def test_bad_arguments_are_rejected():
    with pytest.raises(ValueError):
        run_hindcast(steady_world(), 2000, 2000)
    with pytest.raises(ValueError, match="Unknown variants"):
        run_hindcast(steady_world(), 2000, 2010, variants=("magic",))
