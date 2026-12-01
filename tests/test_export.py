import json
import math

import pytest

from energysim.export import build_export
from energysim.model import MIX
from test_hindcast import rule_world


@pytest.fixture(scope="module")
def export():
    return build_export(rule_world(start=1980, end=2010), to_year=2020, base_year=2000)


def test_layout(export):
    assert export["sources"] == MIX
    assert export["firstYear"] == 1980 and export["lastActualYear"] == 2000 and export["lastYear"] == 2020
    assert export["years"] == list(range(1980, 2021))
    assert export["model"]["method"] == "income"
    for country in export["countries"]:
        for series in [country["total"], country["population"], *country["sources"].values()]:
            assert len(series) == len(export["years"])


def test_history_is_the_real_data_and_never_later_than_the_base_year(export):
    world = rule_world(start=1980, end=2010)
    country = export["countries"][0]
    actual_1995 = world[(world["iso_code"] == country["iso"]) & (world["year"] == 1995)]["total"].iloc[0]
    assert country["total"][1995 - 1980] == pytest.approx(actual_1995, abs=0.01)
    # 2001-2010 exist in the raw data, but the export must show the projection there, not reality.
    actual_2010 = world[(world["iso_code"] == country["iso"]) & (world["year"] == 2010)]["total"].iloc[0]
    assert country["total"][2010 - 1980] != pytest.approx(actual_2010, abs=0.01)


def test_every_year_is_filled_and_sources_add_up(export):
    for country in export["countries"]:
        for j, total in enumerate(country["total"]):
            assert total is not None
            parts = sum(country["sources"][s][j] for s in MIX)
            assert parts == pytest.approx(total, abs=0.1)  # each value is rounded to 0.01 TWh


def test_population_continues_into_the_projection(export):
    country = export["countries"][0]
    assert country["population"][2000 - 1980] == pytest.approx(1e6)
    assert country["population"][2020 - 1980] == pytest.approx(1e6)  # rule_world population is flat


def test_is_valid_strict_json(export):
    text = json.dumps(export, allow_nan=False)
    assert not any(isinstance(v, float) and math.isnan(v) for v in json.loads(text)["countries"][0]["total"])
