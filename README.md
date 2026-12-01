# world-energy-sim

A simulator of the world's energy system, built on real data.

Every country has energy demand that grows with its population and economy, and an energy mix of coal, oil, gas, nuclear, hydro, solar, wind and more. On top of that come two detailed layers: a **fuel supply chain** that moves oil, gas and coal between countries, and a **power grid** layer that shows how electricity holds up, or fails, in a chosen region.

Then you can ask "what if": a war cuts gas exports, a heat wave hits, data centres double electricity demand, or countries hit their renewable targets. The simulator shows the effects on prices, emissions, blackouts and who has electricity.

## Why

In 2022 I led a university project analyzing world energy consumption and access to electricity. It only looked backwards at the data. This time I want to simulate the system itself and see how one event ripples through fuel supply and the grid.

## Stack

- **Python** for the simulation: pandas (data prep), NumPy and SciPy (the model), pytest (tests)
- **Parquet** files for data and results, queried with **DuckDB** later. No database server.
- **React + TypeScript** for the web app, starting at step 4
- **Rust** only if some part turns out too slow

## Roadmap

| Step | What gets built | How it's checked |
|------|-----------------|------------------|
| 1 | Download and clean the Our World in Data energy table, save it as Parquet | Data quality report: do the sources add up to the total? How much of the world do the countries cover? |
| 2 | First simulator: each country's demand and energy mix, year by year | Energy balances every year |
| 3 | Check against history: tune on data up to 2000, run to 2020 | Each major country's energy use and mix within set error limits |
| 4 | Charts and a world map in the browser | Browser tests |
| 5 | Fuel supply chain layer: trade between countries, shocks | Every unit of fuel accounted for |
| 6 | Power grid layer for a chosen region | Matches pandapower on the IEEE test grids |
| 7 | Scenarios: data centres, wars, renewable targets | Every effect traces back to its cause |
| 8 | 3D globe | Visual checks |
| 9 | Speed-ups in Rust, if needed | 200 countries × 30 years in under a minute |

**Status:** step 1.

## Setup

Linux or WSL, with Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Step 1: get and prepare the data

```bash
python -m energysim.download   # downloads the Our World in Data energy table (~10 MB)
python -m energysim.prepare    # cleans it, checks it, writes data/processed/energy.parquet
python -m pytest               # run the checks
```

`prepare` keeps real countries only (not regions like "Europe" or "World"), years from 1965, and these columns:

| Column | Meaning |
|--------|---------|
| `country`, `iso_code`, `year` | Which country and year |
| `population`, `gdp` | People, and GDP in international dollars |
| `total` | Primary energy consumption, TWh |
| `coal`, `oil`, `gas`, `nuclear`, `hydro`, `solar`, `wind`, `biofuel`, `other_renewable` | Consumption by source, TWh |

It then prints a quality report: how often the sources add up to the total, and how much of the world's energy the listed countries cover.

## Data

Energy data from [Our World in Data](https://github.com/owid/energy-data), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Their table combines data from the Energy Institute Statistical Review of World Energy, Ember, the U.S. EIA and others. Downloaded files live in `data/` and are not committed.
