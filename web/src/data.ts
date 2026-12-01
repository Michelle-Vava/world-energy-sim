// Loading the exported data and turning it into what the map and charts show.

import isoCountries from 'i18n-iso-countries';

/** One country's yearly series, from the first year of data to the end of the projection. */
export interface CountrySeries {
  iso: string;
  name: string;
  /** Total energy use, TWh (null where there's no data). */
  total: (number | null)[];
  population: (number | null)[];
  /** Energy use by source, TWh. */
  sources: Record<string, (number | null)[]>;
}

/** What `python -m energysim.export` writes. */
export interface EnergyData {
  sources: string[];
  firstYear: number;
  /** Last year of real data; later years are the simulator's projection. */
  lastActualYear: number;
  lastYear: number;
  years: number[];
  model: { method: string; incomeElasticity: number; rule: [number, number] | null; shareHalfLife: number };
  countries: CountrySeries[];
}

/** What the map colors countries by. */
export type Measure = { kind: 'perPerson' } | { kind: 'total' } | { kind: 'share'; source: string };

export const SOURCE_LABELS: Record<string, string> = {
  coal: 'Coal',
  oil: 'Oil',
  gas: 'Gas',
  nuclear: 'Nuclear',
  hydro: 'Hydro',
  solar: 'Solar',
  wind: 'Wind',
  biofuel: 'Biofuels',
  other_renewable: 'Other renewables',
  unspecified: 'Unspecified',
};

export const SOURCE_COLORS: Record<string, string> = {
  coal: '#6b7280',
  oil: '#a16207',
  gas: '#f59e0b',
  nuclear: '#a855f7',
  hydro: '#3b82f6',
  solar: '#facc15',
  wind: '#22d3ee',
  biofuel: '#16a34a',
  other_renewable: '#86efac',
  unspecified: '#cbd5e1',
};

/** Map colors, from low to high. */
export const COLOR_STOPS = ['#1e3a5f', '#1f6f8b', '#2a9d8f', '#8ab17d', '#e9c46a', '#f4a261', '#e76f51'];

export function measureKey(measure: Measure): string {
  return measure.kind === 'share' ? `share:${measure.source}` : measure.kind;
}

export function parseMeasure(key: string): Measure {
  if (key === 'total') return { kind: 'total' };
  if (key.startsWith('share:')) return { kind: 'share', source: key.slice('share:'.length) };
  return { kind: 'perPerson' };
}

export function measureLabel(measure: Measure): string {
  if (measure.kind === 'total') return 'Total energy use';
  if (measure.kind === 'perPerson') return 'Energy use per person';
  return `${SOURCE_LABELS[measure.source] ?? measure.source} share of energy`;
}

/** A country's value for one year and measure, or null if unknown. */
export function valueFor(country: CountrySeries, data: EnergyData, year: number, measure: Measure): number | null {
  const i = year - data.firstYear;
  if (i < 0 || i >= data.years.length) return null;
  const total = country.total[i];
  if (total == null) return null;
  if (measure.kind === 'total') return total;
  if (measure.kind === 'perPerson') {
    const people = country.population[i];
    return people ? (total * 1e9) / people : null; // TWh -> kWh per person
  }
  const part = country.sources[measure.source]?.[i];
  return part == null || total <= 0 ? null : part / total;
}

/** World totals per year, adding up every country (missing values count as zero). */
export function worldSeries(data: EnergyData): Record<string, number[]> {
  const sums: Record<string, number[]> = {};
  for (const source of data.sources) {
    sums[source] = data.years.map((_, i) =>
      data.countries.reduce((acc, c) => acc + (c.sources[source]?.[i] ?? 0), 0),
    );
  }
  return sums;
}

/**
 * The color range for a measure, over every country and every year, so colors mean the same
 * thing as the years change. Shares run 0-100%; other measures use the 2nd to 98th percentile,
 * so a few extreme small countries don't wash out the map.
 */
export function domainFor(data: EnergyData, measure: Measure): [number, number] {
  if (measure.kind === 'share') return [0, 1];
  const values: number[] = [];
  for (const c of data.countries) {
    for (const year of data.years) {
      const v = valueFor(c, data, year, measure);
      if (v != null && v > 0) values.push(v);
    }
  }
  if (values.length === 0) return [1, 10];
  values.sort((a, b) => a - b);
  const at = (q: number) => values[Math.min(values.length - 1, Math.max(0, Math.round(q * (values.length - 1))))];
  const lo = at(0.02);
  const hi = at(0.98);
  return hi > lo ? [lo, hi] : [lo, lo * 10];
}

/** Color for a value within a range; `log` spreads out values that span many orders of magnitude. */
export function colorFor(value: number, [lo, hi]: [number, number], log: boolean): string {
  const scale = (v: number) => (log ? Math.log(Math.max(v, lo)) : v);
  const span = scale(hi) - scale(lo);
  const t = span > 0 ? Math.min(1, Math.max(0, (scale(value) - scale(lo)) / span)) : 0;
  const pos = t * (COLOR_STOPS.length - 1);
  const k = Math.min(Math.floor(pos), COLOR_STOPS.length - 2);
  return mixColors(COLOR_STOPS[k], COLOR_STOPS[k + 1], pos - k);
}

function mixColors(a: string, b: string, f: number): string {
  const channel = (hex: string, at: number) => parseInt(hex.slice(at, at + 2), 16);
  const out = [1, 3, 5].map((at) => Math.round(channel(a, at) + (channel(b, at) - channel(a, at)) * f));
  return '#' + out.map((v) => v.toString(16).padStart(2, '0')).join('');
}

export function formatValue(measure: Measure, value: number): string {
  if (measure.kind === 'share') return `${(value * 100).toFixed(1)}%`;
  if (measure.kind === 'perPerson') return `${Math.round(value).toLocaleString('en-US')} kWh`;
  return `${Math.round(value).toLocaleString('en-US')} TWh`;
}

/** The `n` countries with the highest value in a year. */
export function topCountries(
  data: EnergyData,
  year: number,
  measure: Measure,
  n: number,
): { country: CountrySeries; value: number }[] {
  return data.countries
    .map((country) => ({ country, value: valueFor(country, data, year, measure) }))
    .filter((r): r is { country: CountrySeries; value: number } => r.value != null)
    .sort((a, b) => b.value - a.value)
    .slice(0, n);
}

/** World-map shapes use numeric country codes; our data uses three-letter codes. */
export function alpha3FromNumeric(id: string | number | undefined): string | undefined {
  if (id == null) return undefined;
  return isoCountries.numericToAlpha3(id) ?? undefined;
}

export async function loadEnergy(): Promise<EnergyData> {
  const missing = 'No exported data found. Run `python -m energysim.export` in the project root, then reload.';
  const res = await fetch('/energy.json');
  if (!res.ok) throw new Error(missing);
  try {
    return (await res.json()) as EnergyData;
  } catch {
    // The dev server answers unknown paths with the web page itself, which isn't JSON.
    throw new Error(missing);
  }
}
