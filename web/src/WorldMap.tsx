// The world map: every country colored by the chosen measure in the chosen year.
// Country shapes come from Natural Earth (public domain) via the world-atlas package.

import { useMemo } from 'react';
import { geoNaturalEarth1, geoPath } from 'd3-geo';
import { feature } from 'topojson-client';
import type { GeometryCollection, Topology } from 'topojson-specification';
import type { FeatureCollection, Geometry } from 'geojson';
import world from 'world-atlas/countries-110m.json';
import {
  COLOR_STOPS,
  alpha3FromNumeric,
  colorFor,
  formatValue,
  valueFor,
  type EnergyData,
  type Measure,
} from './data';

const WIDTH = 960;
const HEIGHT = 470;

// Shapes and outlines are worked out once, when the module loads.
const topology = world as unknown as Topology<{ countries: GeometryCollection<{ name: string }> }>;
const collection = feature(topology, topology.objects.countries) as FeatureCollection<Geometry, { name: string }>;
const shapes = collection.features.filter((f) => f.properties.name !== 'Antarctica');
const projection = geoNaturalEarth1().fitSize([WIDTH, HEIGHT], { type: 'FeatureCollection', features: shapes });
const toPath = geoPath(projection);
const OUTLINES = shapes.map((f) => ({ d: toPath(f) ?? '', iso: alpha3FromNumeric(f.id), name: f.properties.name }));

interface Props {
  data: EnergyData;
  year: number;
  measure: Measure;
  domain: [number, number];
  selected: string | null;
  onSelect: (iso: string | null) => void;
}

export function WorldMap({ data, year, measure, domain, selected, onSelect }: Props) {
  const byIso = useMemo(() => new Map(data.countries.map((c) => [c.iso, c])), [data]);
  const log = measure.kind !== 'share';

  return (
    <svg className="map" viewBox={`0 0 ${WIDTH} ${HEIGHT}`} role="img" aria-label="World map">
      {OUTLINES.map((outline, i) => {
        const country = outline.iso ? byIso.get(outline.iso) : undefined;
        const value = country ? valueFor(country, data, year, measure) : null;
        const isSelected = country != null && country.iso === selected;
        return (
          <path
            key={i}
            d={outline.d}
            fill={value == null ? 'var(--no-data)' : colorFor(value, domain, log)}
            className={isSelected ? 'country selected' : 'country'}
            onClick={() => country && onSelect(isSelected ? null : country.iso)}
          >
            <title>{`${country?.name ?? outline.name}: ${value == null ? 'no data' : formatValue(measure, value)}`}</title>
          </path>
        );
      })}
    </svg>
  );
}

export function MapLegend({ measure, domain }: { measure: Measure; domain: [number, number] }) {
  const gradient = `linear-gradient(to right, ${COLOR_STOPS.join(', ')})`;
  return (
    <div className="legend">
      <span>{formatValue(measure, domain[0])}</span>
      <div className="legend-bar" style={{ background: gradient }} />
      <span>{formatValue(measure, domain[1])}</span>
      {measure.kind !== 'share' && <span className="muted">(log scale)</span>}
      <span className="no-data-swatch" /> <span className="muted">no data</span>
    </div>
  );
}
