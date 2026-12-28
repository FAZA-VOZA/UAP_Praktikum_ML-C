import React, { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  Database,
  Download,
  Filter,
  RotateCcw,
  Scale,
  Search,
  Sparkles,
} from 'lucide-react';
import {
  ConflictSummary,
  LABEL_COLORS,
  LABEL_DISPLAY,
  LABEL_TEXT_COLORS,
  OversampleConfig,
  SENTIMENT_LABELS,
  SentimentLabel,
  SplitComputation,
} from '../types';
import { exportAuditSampleCsv } from '../lib/artifactParser';

interface DatasetSplitViewProps {
  summary: ConflictSummary;
  oversampleConfig: OversampleConfig;
  splitStats: SplitComputation;
  onChangeOversample: (next: OversampleConfig) => void;
  onResetOversample: () => void;
  isSampleDataset: boolean;
  sourceFileName: string | null;
}

const fmtInt = (n: number) => n.toLocaleString('id-ID');

export const DatasetSplitView: React.FC<DatasetSplitViewProps> = ({
  summary,
  oversampleConfig,
  splitStats,
  onChangeOversample,
  onResetOversample,
  isSampleDataset,
  sourceFileName,
}) => {
  const [filterLabel, setFilterLabel] = useState<'all' | SentimentLabel>('all');
  const [search, setSearch] = useState('');

  const distChartData = useMemo(
    () =>
      SENTIMENT_LABELS.map((lbl) => ({
        kelas: LABEL_DISPLAY[lbl],
        key: lbl,
        jumlah: summary.classCounts[lbl],
        fill: LABEL_COLORS[lbl],
      })),
    [summary.classCounts]
  );

  const splitChartData = useMemo(
    () =>
      SENTIMENT_LABELS.map((lbl) => ({
        kelas: LABEL_DISPLAY[lbl],
        'Train Asal': splitStats.trainOrigCounts[lbl],
        'Sintetis (+)': splitStats.syntheticByClass[lbl],
        Val: splitStats.valCounts[lbl],
        Test: splitStats.testCounts[lbl],
      })),
    [splitStats]
  );

  const filteredRows = useMemo(() => {
    const q = search.trim().toLowerCase();
    return summary.rows.filter((r) => {
      if (filterLabel !== 'all' && r.label !== filterLabel) return false;
      if (q && !r.rawText.toLowerCase().includes(q) && !r.normText.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [summary.rows, filterLabel, search]);

  return (
    <div className="space-y-6">
      {/* Eduplex KPI Cards */}
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="eduplex-card p-5 flex items-start justify-between gap-3">
          <div className="min-w-0">
            <div className="text-xs font-medium text-ink-muted">Total Baris Mentah</div>
            <div className="mt-2 font-mono text-2xl font-bold text-ink tabular-nums">
              {fmtInt(summary.rawCount)}
            </div>
            <div className="mt-1 text-xs text-lavender-ink font-semibold truncate" title={sourceFileName ?? 'Data contoh'}>
              {isSampleDataset ? 'Data contoh' : sourceFileName}
            </div>
          </div>
          <div className="h-10 w-10 rounded-full bg-lavender-soft text-lavender-ink flex items-center justify-center shrink-0">
            <Database className="h-5 w-5" />
          </div>
        </div>

        <div className="eduplex-card p-5 flex items-start justify-between gap-3">
          <div>
            <div className="text-xs font-medium text-ink-muted">Data Bersih (Unik)</div>
            <div className="mt-2 font-mono text-2xl font-bold text-ink tabular-nums">
              {fmtInt(summary.afterDedup)}
            </div>
            <div className="mt-1 text-xs text-mint-ink font-semibold tabular-nums">
              {fmtInt(summary.duplicatesRemoved)} duplikat dihapus
            </div>
          </div>
          <div className="h-10 w-10 rounded-full bg-mint-soft text-mint-ink flex items-center justify-center shrink-0">
            <Filter className="h-5 w-5" />
          </div>
        </div>

        <div className="eduplex-card p-5 flex items-start justify-between gap-3">
          <div>
            <div className="text-xs font-medium text-ink-muted">Konflik Label</div>
            <div className="mt-2 font-mono text-2xl font-bold text-ink tabular-nums">
              {fmtInt(summary.conflictGroups)}
            </div>
            <div className="mt-1 text-xs text-peach-ink font-semibold">
              {summary.filteredShortCount > 0
                ? `${fmtInt(summary.filteredShortCount)} baris kosong/pendek`
                : 'Resolusi mayoritas'}
            </div>
          </div>
          <div className="h-10 w-10 rounded-full bg-peach-soft text-peach-ink flex items-center justify-center shrink-0">
            <Scale className="h-5 w-5" />
          </div>
        </div>

        <div className="eduplex-card p-5 flex items-start justify-between gap-3">
          <div>
            <div className="text-xs font-medium text-ink-muted">Train Seimbang</div>
            <div className="mt-2 font-mono text-2xl font-bold text-ink tabular-nums">
              {fmtInt(splitStats.trainBalancedCount)}
            </div>
            <div className="mt-1 text-xs text-ink font-semibold tabular-nums">
              +{fmtInt(splitStats.syntheticAdded)} variasi sintetis
            </div>
          </div>
          <div className="h-10 w-10 rounded-full bg-accent text-accent-ink flex items-center justify-center shrink-0">
            <Sparkles className="h-5 w-5" />
          </div>
        </div>
      </section>

      {/* Distribution & Split Charts */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-5 eduplex-card p-6">
          <div className="mb-5">
            <h2 className="text-base font-semibold text-ink">Jumlah Ulasan per Kelas</h2>
            <p className="text-xs text-ink-muted mt-0.5">
              Setelah pembersihan teks dan penghapusan duplikat.
            </p>
          </div>
          <div className="h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={distChartData} margin={{ top: 8, right: 12, left: -4, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#eceef2" vertical={false} />
                <XAxis dataKey="kelas" tick={{ fontSize: 12, fill: '#6b7280' }} axisLine={{ stroke: '#eceef2' }} tickLine={false} />
                <YAxis allowDecimals={false} tickFormatter={fmtInt} tick={{ fontSize: 11, fill: '#9ca3af' }} axisLine={false} tickLine={false} width={54} />
                <Tooltip
                  formatter={(value: unknown) => [fmtInt(Number(value)), 'Ulasan']}
                  cursor={{ fill: '#f3f4f8' }}
                  contentStyle={{ borderRadius: '14px', border: '1px solid #28293b', backgroundColor: '#161722', color: '#ffffff', fontSize: '12px' }}
                />
                <Bar dataKey="jumlah" name="Ulasan" radius={[8, 8, 0, 0]} maxBarSize={48}>
                  {distChartData.map((entry) => (
                    <Cell key={entry.key} fill={entry.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-7 eduplex-card p-6">
          <div className="mb-5">
            <h2 className="text-base font-semibold text-ink">Pembagian Data (70% / 15% / 15%)</h2>
            <p className="text-xs text-ink-muted mt-0.5 tabular-nums">
              Train asal: {fmtInt(splitStats.trainOrigCount)} · Val: {fmtInt(splitStats.valCount)} · Test: {fmtInt(splitStats.testCount)}
            </p>
          </div>
          <div className="h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={splitChartData} margin={{ top: 8, right: 12, left: -4, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#eceef2" vertical={false} />
                <XAxis dataKey="kelas" tick={{ fontSize: 12, fill: '#6b7280' }} axisLine={{ stroke: '#eceef2' }} tickLine={false} />
                <YAxis allowDecimals={false} tickFormatter={fmtInt} tick={{ fontSize: 11, fill: '#9ca3af' }} axisLine={false} tickLine={false} width={54} />
                <Tooltip
                  formatter={(value: unknown) => [fmtInt(Number(value)), '']}
                  cursor={{ fill: '#f3f4f8' }}
                  contentStyle={{ borderRadius: '14px', border: '1px solid #28293b', backgroundColor: '#161722', color: '#ffffff', fontSize: '12px' }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Bar dataKey="Train Asal" stackId="train" fill="#161722" maxBarSize={36} />
                <Bar dataKey="Sintetis (+)" stackId="train" fill="#c8f159" stroke="#a7d136" strokeWidth={1} radius={[8, 8, 0, 0]} maxBarSize={36} />
                <Bar dataKey="Val" fill="#6d5ce7" maxBarSize={24} radius={[8, 8, 0, 0]} />
                <Bar dataKey="Test" fill="#e07a5f" maxBarSize={24} radius={[8, 8, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Oversampling & Weights */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-5 eduplex-card p-6 space-y-5">
          <div className="flex items-start justify-between gap-3">
            <div>
              <h2 className="text-base font-semibold text-ink">Atur Penyeimbangan</h2>
              <p className="text-xs text-ink-muted mt-0.5">
                Geser untuk mensimulasikan jumlah data latih &amp; bobot kelas.
              </p>
            </div>
            <button
              type="button"
              onClick={onResetOversample}
              className="inline-flex items-center gap-1 px-3 py-1 rounded-full bg-surface-subtle text-xs font-semibold text-ink hover:bg-accent hover:text-accent-ink transition-colors whitespace-nowrap shrink-0"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset
            </button>
          </div>

          <label className="flex items-center justify-between text-sm text-ink cursor-pointer">
            <span>Aktifkan oversampling minoritas</span>
            <input
              type="checkbox"
              checked={oversampleConfig.enableMinorityOversample}
              onChange={(e) =>
                onChangeOversample({
                  ...oversampleConfig,
                  enableMinorityOversample: e.target.checked,
                })
              }
              className="h-4 w-4 accent-sidebar rounded"
            />
          </label>

          <div className="space-y-4">
            <div>
              <div className="flex justify-between text-xs mb-2">
                <span className="text-ink-muted font-medium">Target rasio minoritas</span>
                <span className="font-mono font-bold text-ink tabular-nums">
                  {oversampleConfig.minorityTargetRatio.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.2}
                max={1.0}
                step={0.05}
                value={oversampleConfig.minorityTargetRatio}
                onChange={(e) =>
                  onChangeOversample({
                    ...oversampleConfig,
                    minorityTargetRatio: Number(e.target.value),
                  })
                }
                className="w-full studio-slider"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-2">
                <span className="text-ink-muted font-medium">Maks. variasi per ulasan</span>
                <span className="font-mono font-bold text-ink tabular-nums">
                  {oversampleConfig.maxPerOriginal}x
                </span>
              </div>
              <input
                type="range"
                min={1}
                max={5}
                step={1}
                value={oversampleConfig.maxPerOriginal}
                onChange={(e) =>
                  onChangeOversample({
                    ...oversampleConfig,
                    maxPerOriginal: Number(e.target.value),
                  })
                }
                className="w-full studio-slider"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-2">
                <span className="text-ink-muted font-medium">Peredaman bobot kelas</span>
                <span className="font-mono font-bold text-ink tabular-nums">
                  {oversampleConfig.weightPower.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.25}
                max={1.0}
                step={0.05}
                value={oversampleConfig.weightPower}
                onChange={(e) =>
                  onChangeOversample({
                    ...oversampleConfig,
                    weightPower: Number(e.target.value),
                  })
                }
                className="w-full studio-slider"
              />
            </div>
          </div>
        </div>

        <div className="lg:col-span-7 eduplex-card p-6">
          <div className="mb-4">
            <h2 className="text-base font-semibold text-ink">Bobot Kelas untuk Pelatihan</h2>
            <p className="text-xs text-ink-muted mt-0.5">
              Membantu model lebih memperhatikan kelas dengan jumlah ulasan sedikit.
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-sm border-collapse">
              <thead>
                <tr className="border-b border-line text-xs text-ink-subtle">
                  <th className="py-2.5 text-left font-medium">Kelas</th>
                  <th className="py-2.5 text-right font-medium">Train Asal</th>
                  <th className="py-2.5 text-right font-medium">Sintetis</th>
                  <th className="py-2.5 text-right font-medium">Total</th>
                  <th className="py-2.5 text-right font-medium">Bobot</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line tabular-nums">
                {SENTIMENT_LABELS.map((lbl) => (
                  <tr key={lbl} className="hover:bg-canvas">
                    <td
                      className="py-3 font-semibold"
                      style={{ color: LABEL_TEXT_COLORS[lbl] }}
                    >
                      {LABEL_DISPLAY[lbl]}
                    </td>
                    <td className="py-3 text-right font-mono text-xs text-ink-muted">
                      {fmtInt(splitStats.trainOrigCounts[lbl])}
                    </td>
                    <td className="py-3 text-right font-mono text-xs font-semibold text-mint-ink">
                      +{fmtInt(splitStats.syntheticByClass[lbl])}
                    </td>
                    <td className="py-3 text-right font-mono text-xs font-medium text-ink">
                      {fmtInt(splitStats.trainBalancedCounts[lbl])}
                    </td>
                    <td className="py-3 text-right font-mono text-xs font-semibold text-lavender-ink">
                      {splitStats.dampedWeights[lbl].toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* Clean Preview Table */}
      <section className="eduplex-card overflow-hidden">
        <div className="p-6 border-b border-line flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-ink">Pratinjau Ulasan</h2>
            <p className="text-xs text-ink-muted mt-0.5 tabular-nums">
              {fmtInt(Math.min(60, filteredRows.length))} dari {fmtInt(filteredRows.length)} ulasan cocok
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="h-3.5 w-3.5 text-ink-subtle absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Cari ulasan..."
                className="pl-8 pr-3.5 py-1.5 text-xs bg-surface-subtle border border-line rounded-full text-ink placeholder:text-ink-subtle focus:outline-none focus:ring-2 focus:ring-accent focus:bg-surface w-44"
              />
            </div>

            <div className="flex items-center gap-1 p-1 bg-surface-subtle rounded-full">
              {(['all', ...SENTIMENT_LABELS] as const).map((opt) => (
                <button
                  key={opt}
                  type="button"
                  onClick={() => setFilterLabel(opt)}
                  className={`px-3 py-1 text-xs font-medium rounded-full transition-colors whitespace-nowrap shrink-0 ${
                    filterLabel === opt
                      ? 'bg-sidebar text-white'
                      : 'text-ink-muted hover:text-ink'
                  }`}
                >
                  {opt === 'all' ? 'Semua' : LABEL_DISPLAY[opt]}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={() => exportAuditSampleCsv(summary.auditSample)}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full border border-line bg-surface text-xs font-medium text-ink hover:bg-surface-subtle transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="h-3.5 w-3.5" />
              Audit CSV
            </button>
          </div>
        </div>

        <div className="overflow-x-auto max-h-96">
          <table className="w-full text-xs border-collapse">
            <thead className="bg-canvas sticky top-0 z-10">
              <tr className="border-b border-line text-ink-subtle">
                <th className="py-2.5 px-5 text-left font-medium w-10">#</th>
                <th className="py-2.5 px-3 text-left font-medium">Ulasan Asli</th>
                <th className="py-2.5 px-3 text-left font-medium">Hasil Normalisasi</th>
                <th className="py-2.5 px-5 text-left font-medium">Label</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {filteredRows.slice(0, 60).map((row) => (
                <tr key={row.id} className="hover:bg-canvas/70">
                  <td className="py-3 px-5 font-mono text-ink-subtle tabular-nums">
                    {row.id}
                  </td>
                  <td className="py-3 px-3 text-ink max-w-md">{row.rawText}</td>
                  <td className="py-3 px-3 font-mono text-ink-muted max-w-sm">
                    {row.normText}
                  </td>
                  <td className="py-3 px-5 font-semibold whitespace-nowrap">
                    <span style={{ color: LABEL_TEXT_COLORS[row.label] }}>
                      {LABEL_DISPLAY[row.label]}
                    </span>
                  </td>
                </tr>
              ))}
              {filteredRows.length === 0 && (
                <tr>
                  <td colSpan={4} className="py-10 text-center text-ink-muted">
                    Tidak ada ulasan yang cocok dengan filter.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
