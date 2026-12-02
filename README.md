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

**Status:** steps 1–4 (step 3b model improvements included).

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

## Step 2: the first simulator

```bash
python -m energysim.simulate                    # from the latest complete year to 2050
python -m energysim.simulate --base-year 2010 --to 2030 --window 15
python -m energysim.simulate --method trend     # step 2's original model, for comparison
```

For every country, year by year:

- **Demand** grows with population and income per person, minus efficiency gains:
  `energy × (1 + population growth) × (1 + income growth)^0.6 × (1 + intensity change)`.
  The 0.6 means 1% richer per person leads to 0.6% more energy use.
- **Mix:** each source's share drifts at its own yearly rate (solar up, coal down), then the shares are rescaled to add up to 100%. Energy the data doesn't break down by source is kept as **unspecified**, so totals stay exact.
- **Rates come from history:** each country's last 10 years (by default) of population, income, energy and mix. Countries with gaps get the typical (median) rate, and the output says how many.

The result is a **trend projection**: where current trends lead, not a forecast. It prints the world mix at milestone years, the top 5 energy users at the end, and an energy balance check, then saves every country-year to `data/results/`.

**Checks** (`tests/test_model.py`): each part of the demand formula behaves exactly as written; sources always add up to the total; a calibrated country continues its own historical trend; missing history falls back to the median.

## Step 3: checking against history

```bash
python -m energysim.hindcast                       # calibrate on 1990-2000, compare 2001-2019
python -m energysim.hindcast --base-year 2010 --to 2023 --target 0.05
```

The model is calibrated on data up to the base year **only** (a test makes sure it never sees later data), run forward, and compared with what actually happened. It ends in 2019 by default: in 2020 the pandemic cut world energy use by about 4%, which no trend model could predict.

It's compared with **hold still**, the simplest possible forecast: every country stays exactly as it was in the base year. A model that can't beat that isn't adding anything.

What it reports, for the model and for hold still:

| Measure | Meaning |
|---------|---------|
| World total error | How far off the world total is (misses in opposite directions cancel) |
| Country error, weighted by size | All countries' misses added up, as a share of all actual energy |
| Typical (median) country error | The middle country's miss, ignoring size |
| Energy mix in the wrong source | Share of the mix assigned to the wrong source (0% = perfect) |

Then world totals every 5 years, the top 20 energy users with their errors, and how many land within the target (±10% by default). A change to the model is only kept if it makes these better.

### Step 3b: four versions side by side

The first hindcast showed that copying each country's 1990s trend did *worse* country by country than holding still: rich countries kept growing in the model but leveled off in reality, and one-off 1990s events (Russia's collapse, the Asian boom) were treated as trends. So the hindcast now runs four versions:

| Version | What it does |
|---------|--------------|
| Hold still | Nothing changes after the base year; the one to beat |
| Own trend | Each country continues its own recent trends (step 2) |
| Income rule | Efficiency comes from one rule fitted across all countries before the base year: `intensity change = a + b × ln(income per person)`. With `b < 0`, richer countries level off. The rule is re-applied every year as countries get richer. Mix trends fade, halving every 10 years (`--half-life`). |
| + real economy | The income rule, given the actual population and GDP after the base year. It never sees actual energy data; it tests whether the model turns a known economy into the right energy use, separately from whether the economy was forecast right. |

The rule is fitted by weighted least squares on 5-year periods of every country's history (bigger countries count a bit more; wars and collapses beyond ±20%/yr are left out).

Result (calibrated on data up to 2000, compared in 2019):

| In 2019 | Hold still | Own trend | Income rule | + real economy |
|---|---|---|---|---|
| World total error | −32.4% | +11.8% | +1.5% | **−0.9%** |
| Country error, weighted by size | 37.2% | 42.5% | 34.3% | **26.3%** |
| Median country error | 40.9% | 52.2% | 33.1% | **26.8%** |
| Energy mix in the wrong source | 13.8% | 16.7% | **13.1%** | 13.1% |

So the income rule with fading mix trends is now the default for `simulate` and `export`.

**Known misses:** rich countries are still too high (UK +44%, France +29%, US +21% with the real economy) and China too low (−40%). From 2000 to 2019 heavy industry moved from rich countries to China, so rich countries' energy use per person fell and China's energy per unit of GDP rose, which one income rule for everyone can't capture yet. Russia (+26%) grew richer on oil while its energy use stayed flat.

### Step 3c: blending in each country's own pattern

To tackle the known misses, each country can keep part of its **own efficiency pattern** on top of the shared rule: how much more or less efficient it was than the rule during its calibration years (`intensity change = rule + weight × own offset`). A weight of 0 is the pure rule; 1 keeps the full own pattern.

The weight is **tuned on an earlier period (1990 → 2000)** and only then scored on 2000 → 2019, so the score isn't flattered by tuning on the test. The hindcast prints the tuning results and adds two versions: **Rule+own** and **Rule+own+econ**.

```bash
python -m energysim.hindcast                  # tunes the weight on 1990-2000, then scores 2000-2019
python -m energysim.hindcast --own-weight 0.5 # skip tuning, use a fixed weight
```

Result: tuning on 1990–2000 chose a weight of **0.25** (0 → 15.0% error, 0.25 → 14.0%, 0.5 → 14.1%, 1 → 16.1%). Scored on 2000–2019:

| In 2019 | Rule+econ | Rule+own+econ |
|---|---|---|
| World total error | −0.9% | −0.9% |
| Country error, weighted by size | 26.3% | **23.7%** |
| Median country error | 26.8% | **24.8%** |
| Top 20 within ±10% | 4 | **6** |

Without the real economy the gain is mixed (weighted error 34.3% → 34.1%, median 33.1% → 35.1%). Since scenarios give the simulator an economy path, the "+econ" comparison is the one that matters, so `simulate` and `export` now default to `--own-weight 0.25`.

Still unsolved: the UK (+41%), France (+33%) and China (−39%), the industry shift; and the energy mix error hasn't moved from 13.1% in any rule version, so the mix model is the next thing to improve.

## Step 4: the web app

```bash
cd web
npm install                   # first time only
npm run dev                   # exports fresh data, then serves http://localhost:5173
npm run dev:fast              # skip the export when nothing in the model or data changed
npm run export-data           # just the export
npm test
```

The web app can't run Python, so `npm run dev` first runs `python -m energysim.export` (using the project's `.venv`), which writes `data/web/energy.json`: real data to the latest complete year, plus the projection to 2050. The page reads that file.

- **World map** colored by energy use per person, total energy use, or the share of any source, for any year from 1965 to 2050. Hover a country for its value.
- **Year slider and Play**, with a badge showing whether the year is real data or projection.
- **Top 10** countries for the chosen measure and year.
- **Energy mix chart** for the world or any clicked country: stacked areas by source, with the projection years shaded.

Built with React, TypeScript and Vite; ECharts for the chart; d3-geo and the `world-atlas` package for the map, which uses [Natural Earth](https://www.naturalearthdata.com/) country shapes (public domain).

## Data

Energy data from [Our World in Data](https://github.com/owid/energy-data), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Their table combines data from the Energy Institute Statistical Review of World Energy, Ember, the U.S. EIA and others. Downloaded files live in `data/` and are not committed.
