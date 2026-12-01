// Energy mix over time for the world or one country: stacked areas, with the projection
// years shaded and the selected year marked.

import { useEffect, useRef } from 'react';
import * as echarts from 'echarts';
import { SOURCE_COLORS, SOURCE_LABELS } from './data';

interface Props {
  years: number[];
  sources: Record<string, (number | null)[]>;
  order: string[];
  lastActualYear: number;
  year: number;
}

export function MixChart({ years, sources, order, lastActualYear, year }: Props) {
  const box = useRef<HTMLDivElement>(null);
  const chart = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    if (!box.current) return;
    const instance = echarts.init(box.current, 'dark');
    chart.current = instance;
    const onResize = () => instance.resize();
    window.addEventListener('resize', onResize);
    return () => {
      window.removeEventListener('resize', onResize);
      instance.dispose();
      chart.current = null;
    };
  }, []);

  useEffect(() => {
    const projectionStart = lastActualYear - years[0];
    chart.current?.setOption(
      {
        backgroundColor: 'transparent',
        animation: false,
        tooltip: {
          trigger: 'axis',
          valueFormatter: (v: unknown) => (typeof v === 'number' ? `${Math.round(v).toLocaleString('en-US')} TWh` : '–'),
        },
        legend: { top: 0, type: 'scroll' },
        grid: { left: 64, right: 24, top: 40, bottom: 32 },
        xAxis: { type: 'category', data: years, boundaryGap: false },
        yAxis: { type: 'value', name: 'TWh' },
        series: order.map((source, k) => ({
          name: SOURCE_LABELS[source] ?? source,
          type: 'line',
          stack: 'mix',
          areaStyle: { opacity: 0.85 },
          lineStyle: { width: 0 },
          showSymbol: false,
          color: SOURCE_COLORS[source],
          data: sources[source],
          ...(k === 0
            ? {
                markArea: {
                  silent: true,
                  itemStyle: { color: 'rgba(255,255,255,0.06)' },
                  label: { color: '#94a3b8', position: 'insideTop' },
                  data: [[{ name: 'Projection', xAxis: projectionStart }, { xAxis: years.length - 1 }]],
                },
                markLine: {
                  silent: true,
                  symbol: 'none',
                  label: { show: false },
                  lineStyle: { color: '#f59e0b', width: 2, type: 'solid' },
                  data: [{ xAxis: year - years[0] }],
                },
              }
            : {}),
        })),
      },
      true,
    );
  }, [years, sources, order, lastActualYear, year]);

  return <div ref={box} className="mix-chart" />;
}
