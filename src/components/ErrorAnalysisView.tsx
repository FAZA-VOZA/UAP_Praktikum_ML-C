import React, { useMemo, useState } from 'react';
import {
  AlertCircle,
  ArrowUpDown,
  CheckCircle2,
  Download,
  Gauge,
  Search,
  X,
} from 'lucide-react';
import {
  LABEL_COLORS,
  LABEL_DISPLAY,
  LABEL_TEXT_COLORS,
  PredictionRow,
  SENTIMENT_LABELS,
  SentimentLabel,
} from '../types';
import { getMisclassificationPairs, predictReviewLive } from '../lib/nlpPipeline';
import { exportPredictionsCsv } from '../lib/artifactParser';

interface ErrorAnalysisViewProps {
  predictions: PredictionRow[];
  tau: number;
  hasProbabilities: boolean;
  onChangeTau: (val: number) => void;
  initialTrueFilter?: 'all' | SentimentLabel;
  initialPredFilter?: 'all' | SentimentLabel;
  onClearPresetFilter?: () => void;
}

type SortKey = 'confidence' | 'unweightedLoss' | 'id';

export const ErrorAnalysisView: React.FC<ErrorAnalysisViewProps> = ({
  predictions,
  tau,
  hasProbabilities,
  onChangeTau,
  initialTrueFilter = 'all',
  initialPredFilter = 'all',
  onClearPresetFilter,
}) => {
  const [statusFilter, setStatusFilter] = useState<'all' | 'BENAR' | 'SALAH'>(
    initialTrueFilter !== 'all' || initialPredFilter !== 'all' ? 'all' : 'SALAH'
  );
  const [trueFilter, setTrueFilter] = useState<'all' | SentimentLabel>(initialTrueFilter);
  const [predFilter, setPredFilter] = useState<'all' | SentimentLabel>(initialPredFilter);
  const [search, setSearch] = useState('');
  const [sortBy, setSortBy] = useState<SortKey>('confidence');
  const [sortDesc, setSortDesc] = useState(true);
  const [selectedRow, setSelectedRow] = useState<PredictionRow | null>(null);

  const avgLoss = useMemo(() => {
    if (predictions.length === 0) return 0;
    return predictions.reduce((s, r) => s + r.unweightedLoss, 0) / predictions.length;
  }, [predictions]);

  const wrongCount = useMemo(
    () => predictions.filter((r) => r.status === 'SALAH').length,
    [predictions]
  );

  const accuracy = predictions.length > 0 ? (predictions.length - wrongCount) / predictions.length : 0;

  const pairs = useMemo(() => getMisclassificationPairs(predictions), [predictions]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return predictions
      .filter((r) => {
        if (statusFilter !== 'all' && r.status !== statusFilter) return false;
        if (trueFilter !== 'all' && r.trueLabel !== trueFilter) return false;
        if (predFilter !== 'all' && r.predLabel !== predFilter) return false;
        if (
          q &&
          !r.rawReview.toLowerCase().includes(q) &&
          !r.normReview.toLowerCase().includes(q)
        ) {
          return false;
        }
        return true;
      })
      .sort((a, b) => {
        const diff = a[sortBy] - b[sortBy];
        return sortDesc ? -diff : diff;
      });
  }, [predictions, statusFilter, trueFilter, predFilter, search, sortBy, sortDesc]);

  const toggleSort = (key: SortKey) => {
    if (sortBy === key) setSortDesc((d) => !d);
    else {
      setSortBy(key);
      setSortDesc(true);
    }
  };

  const selectedExplain = useMemo(() => {
    if (!selectedRow) return null;
    return predictReviewLive(selectedRow.rawReview, tau);
  }, [selectedRow, tau]);

  return (
    <div className="space-y-6">
      {/* Calibration & Summary Row */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
        <div className="lg:col-span-6 eduplex-card p-6">
          <div className="flex items-start justify-between gap-4 mb-3">
            <div>
              <h2 className="text-base font-semibold text-ink">Sensitivitas Kelas Negatif (τ)</h2>
              <p className="text-xs text-ink-muted mt-0.5">
                {hasProbabilities
                  ? 'Geser ke kiri agar ulasan negatif lebih cepat terdeteksi.'
                  : 'Berkas unggahan tidak menyertakan probabilitas per kelas; τ berlaku untuk Coba Prediksi.'}
              </p>
            </div>
            <span className="inline-flex items-center px-3 py-1 rounded-full bg-accent text-accent-ink font-mono text-lg font-bold tabular-nums shrink-0">
              {tau.toFixed(2)}
            </span>
          </div>
          <input
            type="range"
            min={0.25}
            max={0.85}
            step={0.025}
            value={tau}
            onChange={(e) => onChangeTau(Number(e.target.value))}
            className="w-full studio-slider mt-2"
            aria-label="Threshold kelas negatif"
          />
          <div className="flex justify-between text-[11px] font-medium text-ink-subtle mt-2">
            <span>0.25 · Lebih peka</span>
            <span>0.50 · Seimbang</span>
            <span>0.85 · Lebih ketat</span>
          </div>
        </div>

        <div className="lg:col-span-6 grid grid-cols-3 gap-4">
          <div className="eduplex-card p-5 flex flex-col justify-between">
            <div className="h-9 w-9 rounded-full bg-mint-soft text-mint-ink flex items-center justify-center">
              <CheckCircle2 className="h-4.5 w-4.5" />
            </div>
            <div className="mt-3">
              <div className="text-xs text-ink-muted">Akurasi</div>
              <div className="font-mono text-xl font-bold text-ink tabular-nums">
                {(accuracy * 100).toFixed(1)}%
              </div>
            </div>
          </div>

          <div className="eduplex-card p-5 flex flex-col justify-between">
            <div className="h-9 w-9 rounded-full bg-lavender-soft text-lavender-ink flex items-center justify-center">
              <Gauge className="h-4.5 w-4.5" />
            </div>
            <div className="mt-3">
              <div className="text-xs text-ink-muted">Rata-rata Loss</div>
              <div className="font-mono text-xl font-bold text-ink tabular-nums">
                {avgLoss.toFixed(3)}
              </div>
            </div>
          </div>

          <div className="eduplex-card p-5 flex flex-col justify-between">
            <div className="h-9 w-9 rounded-full bg-coral-soft text-coral-ink flex items-center justify-center">
              <AlertCircle className="h-4.5 w-4.5" />
            </div>
            <div className="mt-3">
              <div className="text-xs text-ink-muted">Salah Tebak</div>
              <div className="font-mono text-xl font-bold text-coral-ink tabular-nums">
                {wrongCount}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Misclassified Pairs */}
      {pairs.length > 0 && (
        <section className="eduplex-card p-6">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-base font-semibold text-ink">Kesalahan yang Paling Sering</h2>
              <p className="text-xs text-ink-muted mt-0.5">
                Klik salah satu kartu untuk menyaring daftar ulasan di bawah.
              </p>
            </div>
            {(trueFilter !== 'all' || predFilter !== 'all') && (
              <button
                type="button"
                onClick={() => {
                  setTrueFilter('all');
                  setPredFilter('all');
                  onClearPresetFilter?.();
                }}
                className="px-3 py-1 rounded-full bg-surface-subtle text-xs font-semibold text-ink hover:bg-accent hover:text-accent-ink transition-colors"
              >
                Reset filter
              </button>
            )}
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            {pairs.slice(0, 8).map((p) => {
              const isSelected = trueFilter === p.trueLabel && predFilter === p.predLabel;
              return (
                <button
                  key={`${p.trueLabel}-${p.predLabel}`}
                  type="button"
                  onClick={() => {
                    setStatusFilter('SALAH');
                    setTrueFilter(p.trueLabel);
                    setPredFilter(p.predLabel);
                  }}
                  className={`text-left px-4 py-3 rounded-2xl border transition-colors flex items-center justify-between ${
                    isSelected
                      ? 'border-coral bg-coral-soft'
                      : 'border-line bg-canvas hover:bg-coral-soft/60 hover:border-coral/40'
                  }`}
                >
                  <span className="text-xs">
                    <span className="font-semibold" style={{ color: LABEL_TEXT_COLORS[p.trueLabel] }}>
                      {LABEL_DISPLAY[p.trueLabel]}
                    </span>
                    <span className="mx-1.5 text-ink-subtle">→</span>
                    <span className="font-semibold" style={{ color: LABEL_TEXT_COLORS[p.predLabel] }}>
                      {LABEL_DISPLAY[p.predLabel]}
                    </span>
                  </span>
                  <span className="inline-flex items-center justify-center min-w-6 h-5 px-1.5 rounded-full bg-coral text-white font-mono text-[11px] font-bold tabular-nums">
                    {p.count}
                  </span>
                </button>
              );
            })}
          </div>
        </section>
      )}

      {/* Predictions Table */}
      <section className="eduplex-card overflow-hidden">
        <div className="p-6 border-b border-line flex flex-col xl:flex-row xl:items-center xl:justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-ink">Daftar Hasil Prediksi</h2>
            <p className="text-xs text-ink-muted mt-0.5">
              {filtered.length} dari {predictions.length} sampel · klik baris untuk melihat detail.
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
              {(['all', 'SALAH', 'BENAR'] as const).map((s) => (
                <button
                  key={s}
                  type="button"
                  onClick={() => setStatusFilter(s)}
                  className={`px-3 py-1 text-xs font-medium rounded-full transition-colors whitespace-nowrap shrink-0 ${
                    statusFilter === s ? 'bg-sidebar text-white' : 'text-ink-muted hover:text-ink'
                  }`}
                >
                  {s === 'all' ? 'Semua' : s === 'SALAH' ? 'Salah' : 'Benar'}
                </button>
              ))}
            </div>

            <select
              value={trueFilter}
              onChange={(e) => setTrueFilter(e.target.value as 'all' | SentimentLabel)}
              aria-label="Filter label aktual"
              className="px-3 py-1.5 text-xs border border-line rounded-full bg-surface-subtle text-ink"
            >
              <option value="all">Aktual: Semua</option>
              {SENTIMENT_LABELS.map((l) => (
                <option key={l} value={l}>
                  Aktual: {LABEL_DISPLAY[l]}
                </option>
              ))}
            </select>

            <select
              value={predFilter}
              onChange={(e) => setPredFilter(e.target.value as 'all' | SentimentLabel)}
              aria-label="Filter label prediksi"
              className="px-3 py-1.5 text-xs border border-line rounded-full bg-surface-subtle text-ink"
            >
              <option value="all">Prediksi: Semua</option>
              {SENTIMENT_LABELS.map((l) => (
                <option key={l} value={l}>
                  Prediksi: {LABEL_DISPLAY[l]}
                </option>
              ))}
            </select>

            <button
              type="button"
              onClick={() => exportPredictionsCsv(predictions)}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full border border-line bg-surface text-xs font-medium text-ink hover:bg-surface-subtle transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="h-3.5 w-3.5" />
              Ekspor CSV
            </button>
          </div>
        </div>

        <div className="overflow-x-auto max-h-[460px]">
          <table className="w-full text-xs border-collapse">
            <thead className="bg-canvas sticky top-0 z-10">
              <tr className="border-b border-line text-ink-subtle">
                <th className="py-2.5 px-5 text-left font-medium w-10">#</th>
                <th className="py-2.5 px-3 text-left font-medium">Ulasan</th>
                <th className="py-2.5 px-3 text-left font-medium">Aktual</th>
                <th className="py-2.5 px-3 text-left font-medium">Prediksi</th>
                <th className="py-2.5 px-3 text-right font-medium">
                  <button
                    type="button"
                    onClick={() => toggleSort('confidence')}
                    className="inline-flex items-center gap-1 hover:text-ink"
                  >
                    Confidence
                    <ArrowUpDown className="h-3 w-3" />
                  </button>
                </th>
                <th className="py-2.5 px-3 text-right font-medium">
                  <button
                    type="button"
                    onClick={() => toggleSort('unweightedLoss')}
                    className="inline-flex items-center gap-1 hover:text-ink"
                  >
                    Loss
                    <ArrowUpDown className="h-3 w-3" />
                  </button>
                </th>
                <th className="py-2.5 px-5 text-left font-medium">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {filtered.map((row) => (
                <tr
                  key={row.id}
                  onClick={() => setSelectedRow(row)}
                  className="hover:bg-accent-soft/60 cursor-pointer transition-colors"
                >
                  <td className="py-3 px-5 font-mono text-ink-subtle tabular-nums">
                    {row.id}
                  </td>
                  <td className="py-3 px-3 text-ink max-w-md">{row.rawReview}</td>
                  <td
                    className="py-3 px-3 font-semibold whitespace-nowrap"
                    style={{ color: LABEL_TEXT_COLORS[row.trueLabel] }}
                  >
                    {LABEL_DISPLAY[row.trueLabel]}
                  </td>
                  <td
                    className="py-3 px-3 font-semibold whitespace-nowrap"
                    style={{ color: LABEL_TEXT_COLORS[row.predLabel] }}
                  >
                    {LABEL_DISPLAY[row.predLabel]}
                  </td>
                  <td className="py-3 px-3 text-right font-mono tabular-nums text-ink">
                    {(row.confidence * 100).toFixed(1)}%
                  </td>
                  <td className="py-3 px-3 text-right font-mono tabular-nums text-ink-muted">
                    {row.unweightedLoss.toFixed(3)}
                  </td>
                  <td className="py-3 px-5 whitespace-nowrap">
                    <span
                      className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-[11px] font-semibold ${
                        row.status === 'SALAH'
                          ? 'bg-coral-soft text-coral-ink'
                          : 'bg-mint-soft text-mint-ink'
                      }`}
                    >
                      {row.status === 'SALAH' ? 'Salah' : 'Benar'}
                    </span>
                  </td>
                </tr>
              ))}
              {filtered.length === 0 && (
                <tr>
                  <td colSpan={7} className="py-10 text-center text-ink-muted">
                    Tidak ada sampel yang cocok dengan filter ini.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Inspection Drawer */}
      {selectedRow && (
        <div className="fixed inset-0 z-50 flex justify-end">
          <div
            className="absolute inset-0 bg-ink/25 backdrop-blur-[1px]"
            onClick={() => setSelectedRow(null)}
            aria-hidden="true"
          />
          <div className="relative w-full max-w-md bg-surface h-full border-l border-line shadow-2xl flex flex-col overflow-y-auto">
            <div className="flex items-center justify-between px-6 py-4 border-b border-line">
              <h3 className="text-base font-semibold text-ink">
                Detail Ulasan #{selectedRow.id}
              </h3>
              <button
                type="button"
                onClick={() => setSelectedRow(null)}
                aria-label="Tutup panel inspeksi"
                className="inline-flex h-8 w-8 items-center justify-center rounded-full text-ink-muted hover:bg-surface-subtle"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="p-6 space-y-5 text-sm">
              <div>
                <div className="text-xs font-medium text-ink-subtle mb-1">Ulasan Asli</div>
                <p className="text-ink leading-relaxed">{selectedRow.rawReview}</p>
              </div>
              <div>
                <div className="text-xs font-medium text-ink-subtle mb-1">Teks Bersih</div>
                <p className="font-mono text-xs text-ink-muted bg-canvas rounded-lg p-3 border border-line">
                  {selectedRow.normReview}
                </p>
              </div>
              <div className="grid grid-cols-2 gap-4 py-4 border-y border-line text-xs tabular-nums">
                <div>
                  <span className="text-ink-subtle block">Label Aktual</span>
                  <span className="font-semibold text-sm" style={{ color: LABEL_TEXT_COLORS[selectedRow.trueLabel] }}>
                    {LABEL_DISPLAY[selectedRow.trueLabel]}
                  </span>
                </div>
                <div>
                  <span className="text-ink-subtle block">Prediksi DistilBERT</span>
                  <span className="font-semibold text-sm" style={{ color: LABEL_TEXT_COLORS[selectedRow.predLabel] }}>
                    {LABEL_DISPLAY[selectedRow.predLabel]}
                  </span>
                </div>
                <div>
                  <span className="text-ink-subtle block">Confidence</span>
                  <span className="font-mono text-sm font-semibold text-ink">
                    {(selectedRow.confidence * 100).toFixed(1)}%
                  </span>
                </div>
                <div>
                  <span className="text-ink-subtle block">Loss</span>
                  <span className="font-mono text-sm font-semibold text-ink">
                    {selectedRow.unweightedLoss.toFixed(4)}
                  </span>
                </div>
              </div>

              {selectedRow.probs && (
                <div>
                  <div className="text-xs font-medium text-ink-subtle mb-3">
                    Probabilitas Tiap Kelas
                  </div>
                  <div className="space-y-2.5">
                    {SENTIMENT_LABELS.map((lbl) => {
                      const p = selectedRow.probs?.[lbl] ?? 0;
                      return (
                        <div key={lbl}>
                          <div className="flex justify-between text-xs mb-1 tabular-nums">
                            <span className="font-medium text-ink">{LABEL_DISPLAY[lbl]}</span>
                            <span className="font-mono text-ink-muted">{(p * 100).toFixed(1)}%</span>
                          </div>
                          <div className="h-2.5 bg-surface-subtle rounded-full overflow-hidden">
                            <div
                              style={{
                                width: `${Math.max(2, p * 100)}%`,
                                backgroundColor: LABEL_COLORS[lbl],
                              }}
                              className="h-full rounded-full"
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {selectedExplain && selectedExplain.impacts.length > 0 && (
                <div>
                  <div className="text-xs font-medium text-ink-subtle mb-2">
                    Kata yang Paling Berpengaruh
                  </div>
                  <div className="space-y-1.5">
                    {selectedExplain.impacts.slice(0, 6).map((item) => (
                      <div
                        key={item.token}
                        className="flex items-center justify-between text-xs py-1.5 border-b border-line/60 last:border-b-0"
                      >
                        <span className="font-mono text-ink">{item.token}</span>
                        <span
                          className={`font-mono font-semibold tabular-nums ${
                            item.impact > 0
                              ? 'text-mint-ink'
                              : item.impact < 0
                                ? 'text-coral-ink'
                                : 'text-ink-subtle'
                          }`}
                        >
                          {item.impact > 0 ? '+' : ''}
                          {item.impact.toFixed(4)}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
