import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from energysim.calibrate import annual_rate, base_mix, calibrate, fit_income_rule
from energysim.data import SOURCES
from energysim.model import INTENSITY_LIMITS, MIX, Inputs, check_balance, simulate, world_by_source

K = len(MIX)
COAL, SOLAR, UNSPECIFIED = MIX.index("coal"), MIX.index("solar"), MIX.index("unspecified")


def inputs(n=1, energy=100.0, shares=None, pop=0.0, gdppc=0.0, intensity=0.0, trends=None, elasticity=0.6,
           level=None, rule=None, half_life=None):
    """Simulator inputs for `n` countries; everything flat unless given.

    `gdppc` is income growth; `level` is income per person (a number or one per country).
    """
    if shares is None:
        shares = np.zeros(K)
        shares[COAL] = 1.0
    return Inputs(
        gdppc=None if level is None else np.broadcast_to(np.asarray(level, dtype=float), (n,)).copy(),
        income_rule=rule,
        share_half_life=half_life,
        iso_codes=[f"C{chr(65 + i)}{chr(65 + i)}" for i in range(n)],
        countries=[f"Country {i}" for i in range(n)],
        energy=np.full(n, energy),
        shares=np.tile(np.asarray(shares, dtype=float), (n, 1)),
        pop_growth=np.full(n, pop),
        gdppc_growth=np.full(n, gdppc),
        intensity_change=np.full(n, intensity),
        share_trends=np.tile(np.zeros(K) if trends is None else np.asarray(trends, dtype=float), (n, 1)),
        income_elasticity=elasticity,
    )


# --- the model ---------------------------------------------------------------


def test_nothing_changes_when_every_rate_is_zero():
    results = simulate(inputs(), 2020, 5)
    assert list(results["year"]) == [2020, 2021, 2022, 2023, 2024, 2025]
    assert np.allclose(results["total"], 100.0)
    assert np.allclose(results["coal"], 100.0)


def test_population_growth_passes_straight_through():
    results = simulate(inputs(pop=0.01), 2020, 10)
    assert results["total"].iloc[-1] == pytest.approx(100 * 1.01**10)


def test_income_growth_is_damped_by_the_elasticity():
    results = simulate(inputs(gdppc=0.02, elasticity=0.5), 2020, 1)
    assert results["total"].iloc[-1] == pytest.approx(100 * 1.02**0.5)


def test_efficiency_gains_reduce_demand():
    results = simulate(inputs(intensity=-0.01), 2020, 3)
    assert results["total"].iloc[-1] == pytest.approx(100 * 0.99**3)


def test_a_growing_source_gains_share_while_the_total_stays_put():
    shares = np.zeros(K)
    shares[COAL], shares[SOLAR] = 0.9, 0.1
    trends = np.zeros(K)
    trends[SOLAR] = 0.1
    results = simulate(inputs(shares=shares, trends=trends), 2020, 10)
    last = results.iloc[-1]
    assert last["total"] == pytest.approx(100.0)
    assert last["solar"] > 10.0
    assert last["coal"] < 90.0
    # Exact: solar's weight grows by e^(0.1 * 10) = e relative to coal's.
    assert last["solar"] / last["coal"] == pytest.approx((0.1 / 0.9) * math.e)


def test_energy_balances_every_year():
    rng = np.random.default_rng(1)
    raw = rng.random((5, K))
    model = Inputs(
        iso_codes=["AAA", "BBB", "CCC", "DDD", "EEE"],
        countries=list("ABCDE"),
        energy=rng.random(5) * 1000,
        shares=raw / raw.sum(axis=1, keepdims=True),
        pop_growth=rng.normal(0.01, 0.01, 5),
        gdppc_growth=rng.normal(0.02, 0.02, 5),
        intensity_change=rng.normal(-0.01, 0.01, 5),
        share_trends=rng.normal(0, 0.05, (5, K)),
    )
    results = simulate(model, 2000, 50)
    report = check_balance(results)
    assert report.ok(), report
    world = world_by_source(results)
    assert np.allclose(world[MIX].sum(axis=1), world["total"])


def test_bad_inputs_are_rejected():
    with pytest.raises(ValueError, match="add up to 1"):
        inputs(shares=np.full(K, 0.5))
    with pytest.raises(ValueError, match="negative"):
        inputs(energy=-1.0)


def test_balance_check_catches_a_broken_row():
    results = simulate(inputs(), 2020, 1)
    results.loc[1, "coal"] = 50.0
    assert not check_balance(results).ok()


# --- calibration -------------------------------------------------------------


def test_base_mix_puts_the_unexplained_part_in_unspecified():
    row = pd.Series({"total": 100.0, **{s: math.nan for s in SOURCES}, "coal": 60.0, "gas": 30.0})
    shares = base_mix(row)
    assert shares[COAL] == pytest.approx(0.6)
    assert shares[UNSPECIFIED] == pytest.approx(0.1)
    assert shares.sum() == pytest.approx(1.0)


def test_base_mix_scales_down_sources_that_overshoot_the_total():
    row = pd.Series({"total": 100.0, **{s: 0.0 for s in SOURCES}, "coal": 60.0, "gas": 50.0})
    shares = base_mix(row)
    assert shares.sum() == pytest.approx(1.0)
    assert shares[UNSPECIFIED] == 0.0
    assert shares[COAL] == pytest.approx(60 / 110)


def test_annual_rate():
    series = pd.Series({2000: 100.0, 2005: 120.0, 2010: 200.0})
    assert annual_rate(series, 2010, 10) == pytest.approx(2 ** 0.1 - 1)
    assert math.isnan(annual_rate(series, 2010, 7))  # no value 7 years earlier
    # Ends at the latest year with data, even if `end_year` is later.
    assert annual_rate(series, 2015, 10) == pytest.approx(2 ** 0.1 - 1)


def history(iso, years, total, pop, gdp, coal_share=1.0, solar_share=0.0):
    """A country whose total, population and GDP grow at fixed yearly rates from year 0."""
    rows = []
    for i, year in enumerate(years):
        t = total[0] * (1 + total[1]) ** i
        row = {"country": iso, "iso_code": iso, "year": year, "total": t,
               "population": pop[0] * (1 + pop[1]) ** i, "gdp": gdp[0] * (1 + gdp[1]) ** i}
        row.update({s: 0.0 for s in SOURCES})
        row["coal"], row["solar"] = t * coal_share, t * solar_share
        rows.append(row)
    return rows


def test_calibrated_model_continues_the_historical_trend():
    years = range(1990, 2001)
    # Energy +3%/yr, population +1%/yr, GDP +4%/yr.
    energy = pd.DataFrame(history("AAA", years, (100, 0.03), (1e6, 0.01), (1e9, 0.04)))
    model = calibrate(energy, 2000, window=10)
    assert model.pop_growth[0] == pytest.approx(0.01)
    assert model.gdppc_growth[0] == pytest.approx(1.04 / 1.01 - 1)
    assert model.demand_growth()[0] == pytest.approx(1.03)
    assert model.notes == {}


def test_missing_history_falls_back_to_the_median():
    years = range(1990, 2001)
    rows = history("AAA", years, (100, 0.02), (1e6, 0.01), (1e9, 0.03))
    rows += history("BBB", years, (100, 0.04), (1e6, 0.03), (1e9, 0.05))
    rows += [{**r, "population": math.nan} for r in history("CCC", years, (100, 0.0), (1e6, 0.0), (1e9, 0.0))]
    model = calibrate(pd.DataFrame(rows), 2000, window=10)
    assert model.pop_growth[2] == pytest.approx(0.02)  # median of 1% and 3%
    assert model.notes["population growth"] == 1


def test_calibrated_share_trends_follow_history():
    years = range(1990, 2001)
    rows = history("AAA", years, (100, 0.0), (1e6, 0.0), (1e9, 0.0))
    for i, row in enumerate(rows):  # solar grows from 1% to 2% of the mix over ten years
        solar = 0.01 * 2 ** (i / 10)
        row["solar"], row["coal"] = 100 * solar, 100 * (1 - solar)
    model = calibrate(pd.DataFrame(rows), 2000, window=10)
    assert model.share_trends[0, SOLAR] == pytest.approx(math.log(2) / 10)
    assert model.share_trends[0, COAL] < 0


# --- step 3b: the income rule, fading mix trends, given economic paths --------


def test_income_rule_makes_richer_countries_more_efficient():
    a, b = 0.03, -0.005
    model = inputs(n=2, gdppc=0.02, elasticity=0.5, level=[1_000, 50_000], rule=(a, b))
    results = simulate(model, 2000, 2)
    poor = results[results["iso_code"] == "CAA"]["total"].to_numpy()
    rich = results[results["iso_code"] == "CBB"]["total"].to_numpy()

    def expected(level):
        # Income rises 2% a year, so the efficiency term is re-evaluated at the new income level.
        year1 = 100 * 1.02**0.5 * (1 + a + b * math.log(level))
        return year1, year1 * 1.02**0.5 * (1 + a + b * math.log(level * 1.02))

    assert tuple(poor[1:]) == pytest.approx(expected(1_000))
    assert tuple(rich[1:]) == pytest.approx(expected(50_000))
    assert rich[-1] < poor[-1]


def test_income_rule_is_kept_within_limits_and_falls_back_without_income():
    model = inputs(n=3, intensity=-0.01, level=[1e-6, 1e12, math.nan], rule=(0.0, -1.0))
    growth = simulate(model, 2000, 1).query("year == 2001")["total"].to_numpy() / 100
    assert growth[0] == pytest.approx(1 + INTENSITY_LIMITS[1])  # absurdly poor: capped
    assert growth[1] == pytest.approx(1 + INTENSITY_LIMITS[0])  # absurdly rich: capped
    assert growth[2] == pytest.approx(0.99)  # unknown income: its own trend


def test_mix_trends_fade_with_the_half_life():
    shares = np.zeros(K)
    shares[COAL], shares[SOLAR] = 0.9, 0.1
    trends = np.zeros(K)
    trends[SOLAR] = 0.1
    last = simulate(inputs(shares=shares, trends=trends, half_life=1), 2020, 3).iloc[-1]
    # Drift of 0.1, then 0.05, then 0.025.
    assert last["solar"] / last["coal"] == pytest.approx((0.1 / 0.9) * math.exp(0.1 * 1.75))


def test_given_paths_override_constant_rates_except_where_missing():
    model = inputs(pop=0.03)
    pop_path = np.array([[0.01], [math.nan]])
    results = simulate(model, 2000, 2, pop_path=pop_path)
    assert results["total"].iloc[-1] == pytest.approx(100 * 1.01 * 1.03)
    with pytest.raises(ValueError, match="one row per simulated year"):
        simulate(model, 2000, 3, pop_path=pop_path)


def test_income_rule_needs_income_levels():
    with pytest.raises(ValueError, match="needs income per person"):
        inputs(rule=(0.0, -0.01))


def rule_history(a, b, c, base=2000):
    """Countries whose energy per person follows the income rule exactly over each 5-year period."""
    rows = []
    for i, (gdppc, g) in enumerate(zip([1_000, 3_000, 10_000, 30_000, 60_000], [0.05, 0.02, 0.03, 0.01, 0.015])):
        iso = "C" + chr(65 + i) * 2
        pop, total, gdp = 1e6, 100.0, gdppc * 1e6
        for year in range(base - 20, base + 1):
            if (year - (base - 20)) % 5 == 0:
                rate = c * g + a + b * math.log(gdp / pop)
            row = {"country": iso, "iso_code": iso, "year": year, "total": total, "population": pop, "gdp": gdp}
            row.update({s: 0.0 for s in SOURCES})
            row["coal"] = total
            rows.append(row)
            total *= 1 + rate
            gdp *= 1 + g
    return pd.DataFrame(rows)


def test_fit_income_rule_recovers_a_known_rule():
    rule = fit_income_rule(rule_history(a=0.02, b=-0.004, c=0.7), 2000)
    assert rule.points == 20  # 5 countries x 4 periods
    assert rule.a == pytest.approx(0.02, abs=1e-9)
    assert rule.b == pytest.approx(-0.004, abs=1e-9)
    assert rule.elasticity == pytest.approx(0.7, abs=1e-9)
    assert rule.intensity_at(10_000) == pytest.approx(0.02 - 0.004 * math.log(10_000))


def test_fit_income_rule_ignores_later_years_and_needs_enough_data():
    history = rule_history(a=0.02, b=-0.004, c=0.7)
    assert fit_income_rule(history, 2000).points == fit_income_rule(
        pd.concat([history, history.assign(year=history["year"] + 21)]), 2000
    ).points
    with pytest.raises(ValueError, match="usable"):
        fit_income_rule(history, 1985)


def test_own_pattern_offset_is_added_to_the_rule():
    a, b = 0.01, -0.002
    plain = inputs(level=10_000, rule=(a, b))
    shifted = replace(plain, intensity_offset=np.array([-0.01]))
    base_rate = a + b * math.log(10_000)
    assert simulate(plain, 2000, 1)["total"].iloc[-1] == pytest.approx(100 * (1 + base_rate))
    assert simulate(shifted, 2000, 1)["total"].iloc[-1] == pytest.approx(100 * (1 + base_rate - 0.01))


def efficient_outlier_history():
    """The rule world, except middle-income country CCC uses 1% less energy each year than the rule says."""
    history = rule_history(a=0.02, b=-0.004, c=0.7)
    outlier = history["iso_code"] == "CCC"
    factor = 0.99 ** (history.loc[outlier, "year"] - 1980)
    history.loc[outlier, "total"] *= factor
    history.loc[outlier, "coal"] *= factor
    return history


def test_own_pattern_finds_the_country_that_beats_the_rule():
    model = calibrate(efficient_outlier_history(), 2000, method="income", own_weight=1.0)
    offsets = dict(zip(model.iso_codes, model.intensity_offset))
    # The outlier also pulls the fitted rule down a little, so its offset is somewhat under 1%,
    # but it clearly stands out from every other country.
    assert offsets["CCC"] < -0.005
    assert all(v > offsets["CCC"] + 0.005 for iso, v in offsets.items() if iso != "CCC")


def test_own_weight_scales_the_offset_and_zero_means_none():
    history = efficient_outlier_history()
    full = calibrate(history, 2000, method="income", own_weight=1.0)
    half = calibrate(history, 2000, method="income", own_weight=0.5)
    none = calibrate(history, 2000, method="income", own_weight=0.0)
    assert np.allclose(half.intensity_offset, 0.5 * full.intensity_offset)
    assert none.intensity_offset is None
    with pytest.raises(ValueError, match="between 0 and 1"):
        calibrate(history, 2000, method="income", own_weight=1.5)


def test_calibrate_with_the_income_method():
    model = calibrate(rule_history(a=0.02, b=-0.004, c=0.7), 2000, method="income", share_half_life=10)
    assert model.income_rule == pytest.approx((0.02, -0.004))
    assert model.income_elasticity == pytest.approx(0.7)
    assert model.share_half_life == 10
    assert np.all(model.gdppc > 0)
    with pytest.raises(ValueError, match="Unknown method"):
        calibrate(rule_history(0.02, -0.004, 0.7), 2000, method="magic")
