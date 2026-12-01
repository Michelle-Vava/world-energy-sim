import { describe, expect, it } from 'vitest';
import {
  COLOR_STOPS,
  alpha3FromNumeric,
  colorFor,
  domainFor,
  formatValue,
  measureKey,
  parseMeasure,
  topCountries,
  valueFor,
  worldSeries,
  type CountrySeries,
  type EnergyData,
} from './data';

function country(iso: string, total: (number | null)[], population: (number | null)[], coal: (number | null)[]): CountrySeries {
  const gas = total.map((t, i) => (t == null || coal[i] == null ? null : t - (coal[i] as number)));
  return { iso, name: iso, total, population, sources: { coal, gas } };
}

const DATA: EnergyData = {
  sources: ['coal', 'gas'],
  firstYear: 2000,
  lastActualYear: 2001,
  lastYear: 2002,
  years: [2000, 2001, 2002],
  model: { method: 'income', incomeElasticity: 0.5, rule: [0.01, -0.002], shareHalfLife: 10 },
  countries: [
    country('AAA', [100, 110, 121], [1e6, 1e6, 1e6], [60, 60, 60]),
    country('BBB', [10, null, 12], [2e6, 2e6, null], [10, null, 0]),
  ],
};
const [A, B] = DATA.countries;

describe('valueFor', () => {
  it('gives total energy in TWh', () => {
    expect(valueFor(A, DATA, 2001, { kind: 'total' })).toBe(110);
  });

  it('gives energy per person in kWh', () => {
    // 100 TWh = 1e11 kWh, over a million people
    expect(valueFor(A, DATA, 2000, { kind: 'perPerson' })).toBe(100_000);
  });

  it('gives the share of a source', () => {
    expect(valueFor(A, DATA, 2000, { kind: 'share', source: 'coal' })).toBeCloseTo(0.6);
    expect(valueFor(B, DATA, 2002, { kind: 'share', source: 'gas' })).toBe(1);
  });

  it('returns null for missing data and years out of range', () => {
    expect(valueFor(B, DATA, 2001, { kind: 'total' })).toBeNull();
    expect(valueFor(B, DATA, 2002, { kind: 'perPerson' })).toBeNull();
    expect(valueFor(A, DATA, 1999, { kind: 'total' })).toBeNull();
    expect(valueFor(A, DATA, 2003, { kind: 'total' })).toBeNull();
  });
});

describe('worldSeries', () => {
  it('adds up every country, treating gaps as zero', () => {
    const world = worldSeries(DATA);
    expect(world.coal).toEqual([70, 60, 60]);
    expect(world.gas).toEqual([40, 50, 73]);
  });
});

describe('colors', () => {
  it('maps the ends of the range to the first and last color', () => {
    expect(colorFor(1, [1, 100], true)).toBe(COLOR_STOPS[0]);
    expect(colorFor(100, [1, 100], true)).toBe(COLOR_STOPS[COLOR_STOPS.length - 1]);
    expect(colorFor(1000, [1, 100], true)).toBe(COLOR_STOPS[COLOR_STOPS.length - 1]);
    expect(colorFor(-5, [0, 1], false)).toBe(COLOR_STOPS[0]);
  });

  it('uses 0-100% for shares and a data-based range otherwise', () => {
    expect(domainFor(DATA, { kind: 'share', source: 'coal' })).toEqual([0, 1]);
    const [lo, hi] = domainFor(DATA, { kind: 'total' });
    expect(lo).toBeGreaterThan(0);
    expect(hi).toBeGreaterThan(lo);
  });
});

describe('measures', () => {
  it('round-trips through its key', () => {
    for (const key of ['perPerson', 'total', 'share:solar']) {
      expect(measureKey(parseMeasure(key))).toBe(key);
    }
  });

  it('formats values with units', () => {
    expect(formatValue({ kind: 'total' }, 1234.4)).toBe('1,234 TWh');
    expect(formatValue({ kind: 'perPerson' }, 80000)).toBe('80,000 kWh');
    expect(formatValue({ kind: 'share', source: 'coal' }, 0.256)).toBe('25.6%');
  });
});

describe('topCountries', () => {
  it('ranks countries with data, highest first', () => {
    const top = topCountries(DATA, 2001, { kind: 'total' }, 5);
    expect(top.map((r) => r.country.iso)).toEqual(['AAA']);
    expect(topCountries(DATA, 2002, { kind: 'total' }, 1)[0].value).toBe(121);
  });
});

describe('alpha3FromNumeric', () => {
  it('converts the map’s numeric codes to three-letter codes', () => {
    expect(alpha3FromNumeric('840')).toBe('USA');
    expect(alpha3FromNumeric('076')).toBe('BRA');
    expect(alpha3FromNumeric(undefined)).toBeUndefined();
  });
});
