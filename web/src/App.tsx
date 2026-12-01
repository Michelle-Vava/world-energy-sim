import { useEffect, useMemo, useState } from 'react';
import {
  SOURCE_LABELS,
  domainFor,
  formatValue,
  loadEnergy,
  measureLabel,
  parseMeasure,
  topCountries,
  worldSeries,
  type EnergyData,
} from './data';
import { MapLegend, WorldMap } from './WorldMap';
import { MixChart } from './MixChart';

/** Milliseconds per year while playing. Slow enough for a laggy remote desktop to keep up. */
const PLAY_STEP_MS = 400;

export default function App() {
  const [data, setData] = useState<EnergyData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [year, setYear] = useState(2023);
  const [measureKey, setMeasureKey] = useState('perPerson');
  const [selected, setSelected] = useState<string | null>(null);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    loadEnergy()
      .then((d) => {
        setData(d);
        setYear(d.lastActualYear);
      })
      .catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)));
  }, []);

  useEffect(() => {
    if (!playing || !data) return;
    const id = setInterval(
      () => setYear((y) => (y >= data.lastYear ? data.firstYear : y + 1)),
      PLAY_STEP_MS,
    );
    return () => clearInterval(id);
  }, [playing, data]);

  const measure = useMemo(() => parseMeasure(measureKey), [measureKey]);
  const domain = useMemo(() => (data ? domainFor(data, measure) : ([0, 1] as [number, number])), [data, measure]);
  const world = useMemo<Record<string, number[]>>(() => (data ? worldSeries(data) : {}), [data]);

  if (error) return <main className="message">{error}</main>;
  if (!data) return <main className="message">Loading energy data…</main>;

  const country = selected ? data.countries.find((c) => c.iso === selected) : undefined;
  const isProjection = year > data.lastActualYear;
  const leaders = topCountries(data, year, measure, 10);

  return (
    <main>
      <header>
        <h1>World Energy Simulator</h1>
        <p className="muted">
          Real data {data.firstYear}–{data.lastActualYear} from Our World in Data · simulator projection{' '}
          {data.lastActualYear + 1}–{data.lastYear} (where current trends lead, not a forecast)
        </p>
      </header>

      <section className="controls">
        <label>
          Color by{' '}
          <select value={measureKey} onChange={(e) => setMeasureKey(e.target.value)}>
            <option value="perPerson">Energy use per person</option>
            <option value="total">Total energy use</option>
            <optgroup label="Share of energy from">
              {data.sources.map((s) => (
                <option key={s} value={`share:${s}`}>
                  {SOURCE_LABELS[s] ?? s}
                </option>
              ))}
            </optgroup>
          </select>
        </label>
        <button onClick={() => setPlaying((p) => !p)}>{playing ? 'Pause' : 'Play'}</button>
        <input
          type="range"
          min={data.firstYear}
          max={data.lastYear}
          value={year}
          onChange={(e) => setYear(Number(e.target.value))}
          aria-label="Year"
        />
        <span className="year">{year}</span>
        <span className={isProjection ? 'badge projection' : 'badge actual'}>
          {isProjection ? 'Projection' : 'Actual'}
        </span>
      </section>

      <section className="panel map-panel">
        <div className="map-area">
          <h2>
            {measureLabel(measure)}, {year}
          </h2>
          <WorldMap
            data={data}
            year={year}
            measure={measure}
            domain={domain}
            selected={selected}
            onSelect={setSelected}
          />
          <MapLegend measure={measure} domain={domain} />
        </div>
        <aside className="leaders">
          <h2>Top 10</h2>
          <ol>
            {leaders.map(({ country: c, value }) => (
              <li key={c.iso}>
                <button className={c.iso === selected ? 'link active' : 'link'} onClick={() => setSelected(c.iso)}>
                  {c.name}
                </button>
                <span>{formatValue(measure, value)}</span>
              </li>
            ))}
          </ol>
        </aside>
      </section>

      <section className="panel">
        <div className="chart-header">
          <h2>{country ? country.name : 'World'}: energy use by source (TWh)</h2>
          {country && (
            <button className="link" onClick={() => setSelected(null)}>
              Show world
            </button>
          )}
        </div>
        <MixChart
          years={data.years}
          sources={country ? country.sources : world}
          order={data.sources}
          lastActualYear={data.lastActualYear}
          year={year}
        />
        <p className="muted small">
          Click a country on the map or in the Top 10 to see its mix. The shaded part is the simulator's projection.
        </p>
      </section>
    </main>
  );
}
