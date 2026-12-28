import React, { useMemo } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  Activity,
  Award,
  CheckCircle2,
  Download,
  GitCompareArrows,
  Sprout,
} from 'lucide-react';
import {
  AgreementStats,
  ConfusionMatrixData,
  EpochMetric,
  LABEL_DISPLAY,
  LABEL_TEXT_COLORS,
  ModelMetricsRow,
  PerClassF1Row,
  SentimentLabel,
} from '../types';
import { ConfusionMatrixCard } from './ConfusionMatrixCard';
import { exportComparisonCsv } from '../lib/artifactParser';

interface OverviewViewProps {
  metrics: ModelMetricsRow[];
  perClassF1: PerClassF1Row[];
  agreement: AgreementStats;
  gruHistory: EpochMetric[];
  bertHistory: EpochMetric[];
  gruMatrix: ConfusionMatrixData;
  bertMatrix: ConfusionMatrixData;
  tau: number;
  isSampleMetrics: boolean;
  predictionSourceFile: string | null;
  predictionCount: number;
  hasGruPreds: boolean;
  hasCustomRawDataset: boolean;
  onInspectConfusionCell: (trueLabel: SentimentLabel, predLabel: SentimentLabel) => void;
  onNavigateArtifacts: () => void;
}

const fmtPct = (v: number) => `${(v * 100).toFixed(1)}%`;
const fmtDec = (v: number) => v.toFixed(4);

export const OverviewView: React.FC<OverviewViewProps> = ({
  metrics,
  perClassF1,
  agreement,
  gruHistory,
  bertHistory,
  gruMatrix,
  bertMatrix,
  tau,
  isSampleMetrics,
  predictionSourceFile,
  predictionCount,
  hasGruPreds,
  hasCustomRawDataset,
  onInspectConfusionCell,
  onNavigateArtifacts,
}) => {
  const gruMetrics = metrics.find((m) => m.model.toLowerCase().includes('gru')) ?? metrics[0];
  const bertMetrics = metrics.find((m) => m.model.toLowerCase().includes('bert')) ?? metrics[1];

  const barData = useMemo(() => {
    if (!gruMetrics || !bertMetrics) return [];
    return [
      { metric: 'Akurasi', BiGRU: Number(gruMetrics.accuracy.toFixed(4)), DistilBERT: Number(bertMetrics.accuracy.toFixed(4)) },
      { metric: 'Precision', BiGRU: Number(gruMetrics.precisionMacro.toFixed(4)), DistilBERT: Number(bertMetrics.precisionMacro.toFixed(4)) },
      { metric: 'Recall', BiGRU: Number(gruMetrics.recallMacro.toFixed(4)), DistilBERT: Number(bertMetrics.recallMacro.toFixed(4)) },
      { metric: 'F1 Macro', BiGRU: Number(gruMetrics.f1Macro.toFixed(4)), DistilBERT: Number(bertMetrics.f1Macro.toFixed(4)) },
      { metric: 'F1 Weighted', BiGRU: Number(gruMetrics.f1Weighted.toFixed(4)), DistilBERT: Number(bertMetrics.f1Weighted.toFixed(4)) },
    ];
  }, [gruMetrics, bertMetrics]);

  const valLossCurve = useMemo(() => {
    const maxEp = Math.max(gruHistory.length, bertHistory.length);
    return Array.from({ length: maxEp }, (_, idx) => {
      const ep = idx + 1;
      return {
        epoch: `E${ep}`,
        BiGRU: gruHistory[idx]?.valLoss ?? null,
        DistilBERT: bertHistory[idx]?.valLoss ?? null,
      };
    });
  }, [gruHistory, bertHistory]);

  const totalOverlap =
    agreement.bothCorrect + agreement.onlyGru + agreement.onlyBert + agreement.bothWrong || 1;

  const deltaAcc = bertMetrics && gruMetrics ? bertMetrics.accuracy - gruMetrics.accuracy : 0;
  const deltaMacroF1 = bertMetrics && gruMetrics ? bertMetrics.f1Macro - gruMetrics.f1Macro : 0;

  return (
    <div className="space-y-6">
      {/* Research Title & Farm Theme Header */}
      <section className="eduplex-card px-6 py-5 flex flex-col sm:flex-row sm:items-center gap-4">
        <div className="h-11 w-11 rounded-full bg-mint-soft text-mint-ink flex items-center justify-center shrink-0">
          <Sprout className="h-5.5 w-5.5" />
        </div>
        <div className="min-w-0">
          <h2 className="font-display text-base sm:text-lg font-bold text-ink leading-snug">
            Analisis Sentimen Ulasan Produk Sarana Farm Menggunakan GRU dan DistilBERT
          </h2>
          <p className="text-xs sm:text-sm text-ink-muted mt-1 leading-relaxed">
            Berfokus pada tema <strong className="font-semibold text-ink">farm</strong> — mengklasifikasikan ulasan produk sarana pertanian dan peternakan (pupuk, benih, pakan, nutrisi, pestisida, dan alat farm) ke dalam 4 kelas sentimen: <span className="text-mint-ink font-medium">Positif</span>, <span className="text-lavender-ink font-medium">Netral</span>, <span className="text-coral-ink font-medium">Negatif</span>, dan <span className="text-peach-ink font-medium">Others</span>.
          </p>
        </div>
      </section>

      {isSampleMetrics && (
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 bg-lavender-soft border border-lavender-ink/15 rounded-2xl px-5 py-3.5 text-sm">
          <p className="text-ink">
            Saat ini menampilkan <strong className="font-semibold">data contoh</strong>. Unggah hasil evaluasi CSV/JSON dari Colab agar grafik berubah ke hasil asli.
          </p>
          <button
            type="button"
            onClick={onNavigateArtifacts}
            className="inline-flex items-center px-4 py-1.5 rounded-full bg-sidebar text-white hover:bg-sidebar-elevated text-xs font-semibold whitespace-nowrap shrink-0 self-start sm:self-center transition-colors"
          >
            Unggah sekarang →
          </button>
        </div>
      )}

      {/* Eduplex KPI Cards */}
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="eduplex-card p-5 flex items-start justify-between gap-3">
          <div>
            <div className="text-xs font-medium text-ink-muted">Akurasi DistilBERT</div>
            <div className="mt-2 font-mono text-2xl font-bold text-ink tabular-nums">
              {bertMetrics ? fmtPct(bertMetrics.accuracy) : '—'}
            </div>
            <div className="mt-1 inline-flex items-center px-2 py-0.5 rounded-full bg-accent-soft text-xs text-ink font-semibold tabular-nums">
              {deltaAcc >= 0 ? '+' : ''}
              {(deltaAcc * 100).toFixed(1)}% vs BiGRU
            </div>
          </div>
          <div className="h-10 w-10 rounded-full bg-accent text-accent-ink flex items-center justify-center shrink-0">
            <Award className="h-5 w-5" />
          </div>
        </div>

        <div className="eduplex-card p-5 flex items-start justify-between gap-3">
          <div>
            <div className="text-xs font-medium text-ink-muted">F1 Macro DistilBERT</div>
            <div className="mt-2 font-mono text-2xl font-bold text-ink tabular-nums">
              {bertMetrics ? fmtDec(bertMetrics.f1Macro) : '—'}
            </div>
            <div className="mt-1 text-xs text-mint-ink font-semibold tabular-nums">
              {deltaMacroF1 >= 0 ? '+' : ''}
              {deltaMacroF1.toFixed(4)} selisih
            </div>
          </div>
          <div className="h-10 w-10 rounded-full bg-mint-soft text-mint-ink flex items-center justify-center shrink-0">
            <CheckCircle2 className="h-5 w-5" />
          </div>
        </div>

        <div className="eduplex-card p-5 flex items-start justify-between gap-3">
          <div>
            <div className="text-xs font-medium text-ink-muted">F1 Macro BiGRU</div>
            <div className="mt-2 font-mono text-2xl font-bold text-ink tabular-nums">
              {gruMetrics ? fmtDec(gruMetrics.f1Macro) : '—'}
            </div>
            <div className="mt-1 text-xs text-peach-ink font-semibold tabular-nums">
              Akurasi {gruMetrics ? fmtPct(gruMetrics.accuracy) : '—'}
            </div>
          </div>
          <div className="h-10 w-10 rounded-full bg-peach-soft text-peach-ink flex items-center justify-center shrink-0">
            <Activity className="h-5 w-5" />
          </div>
        </div>

        <div className="eduplex-card p-5 flex items-start justify-between gap-3">
          <div>
            <div className="text-xs font-medium text-ink-muted">Kesepakatan Model</div>
            <div className="mt-2 font-mono text-2xl font-bold text-ink tabular-nums">
              {fmtPct(agreement.agreementRate)}
            </div>
            <div className="mt-1 text-xs text-lavender-ink font-semibold tabular-nums">
              {bertMetrics?.testSamples ?? 0} data uji · τ={tau.toFixed(2)}
            </div>
          </div>
          <div className="h-10 w-10 rounded-full bg-lavender-soft text-lavender-ink flex items-center justify-center shrink-0">
            <GitCompareArrows className="h-5 w-5" />
          </div>
        </div>
      </section>

      {/* Main Comparison Charts */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-7 eduplex-card p-6 flex flex-col">
          <div className="flex items-start justify-between gap-4 mb-5">
            <div>
              <h2 className="text-base font-semibold text-ink">Perbandingan Skor Model</h2>
              <p className="text-xs text-ink-muted mt-0.5">
                Semakin tinggi bar, semakin baik performa model pada data uji.
              </p>
            </div>
            <button
              type="button"
              onClick={() => exportComparisonCsv(metrics)}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full border border-line bg-surface text-xs font-medium text-ink hover:bg-surface-subtle transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="h-3.5 w-3.5" />
              Unduh CSV
            </button>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={barData} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#eceef2" vertical={false} />
                <XAxis
                  dataKey="metric"
                  tick={{ fontSize: 12, fill: '#6b7280' }}
                  axisLine={{ stroke: '#eceef2' }}
                  tickLine={false}
                />
                <YAxis
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: '#9ca3af' }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  formatter={(value: unknown) => [Number(value).toFixed(4), '']}
                  cursor={{ fill: '#f3f4f8' }}
                  contentStyle={{
                    borderRadius: '14px',
                    border: '1px solid #28293b',
                    backgroundColor: '#161722',
                    color: '#ffffff',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Bar dataKey="BiGRU" fill="#161722" radius={[8, 8, 0, 0]} maxBarSize={32} />
                <Bar dataKey="DistilBERT" fill="#c8f159" stroke="#a7d136" strokeWidth={1} radius={[8, 8, 0, 0]} maxBarSize={32} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-5 eduplex-card p-6 flex flex-col">
          <div className="mb-5">
            <h2 className="text-base font-semibold text-ink">Validation Loss per Epoch</h2>
            <p className="text-xs text-ink-muted mt-0.5">
              Semakin rendah garis, semakin sedikit kesalahan validasi.
            </p>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={valLossCurve} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#eceef2" vertical={false} />
                <XAxis
                  dataKey="epoch"
                  tick={{ fontSize: 12, fill: '#6b7280' }}
                  axisLine={{ stroke: '#eceef2' }}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fontSize: 11, fill: '#9ca3af' }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  formatter={(value: unknown) => [value === null ? '—' : Number(value).toFixed(4), '']}
                  contentStyle={{
                    borderRadius: '14px',
                    border: '1px solid #28293b',
                    backgroundColor: '#161722',
                    color: '#ffffff',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Line
                  type="monotone"
                  dataKey="BiGRU"
                  stroke="#161722"
                  strokeWidth={2.5}
                  dot={{ r: 4, fill: '#161722' }}
                  connectNulls={false}
                />
                <Line
                  type="monotone"
                  dataKey="DistilBERT"
                  stroke="#6d5ce7"
                  strokeWidth={2.5}
                  dot={{ r: 4.5, fill: '#c8f159', stroke: '#161722', strokeWidth: 1.5 }}
                  connectNulls={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Per-Class F1 Table & Agreement Overlap */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-7 eduplex-card p-6">
          <div className="mb-4">
            <h2 className="text-base font-semibold text-ink">Performa per Kelas</h2>
            <p className="text-xs text-ink-muted mt-0.5">
              Perbandingan skor F1 untuk masing-masing sentimen.
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-sm border-collapse">
              <thead>
                <tr className="border-b border-line text-xs text-ink-subtle">
                  <th className="py-2.5 text-left font-medium">Kelas</th>
                  <th className="py-2.5 text-right font-medium">Jumlah</th>
                  <th className="py-2.5 text-right font-medium">BiGRU</th>
                  <th className="py-2.5 text-right font-medium">DistilBERT</th>
                  <th className="py-2.5 text-right font-medium">Selisih</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line tabular-nums">
                {perClassF1.map((row) => (
                  <tr key={row.kelas} className="hover:bg-canvas transition-colors">
                    <td
                      className="py-3 font-semibold"
                      style={{ color: LABEL_TEXT_COLORS[row.kelas] }}
                    >
                      {LABEL_DISPLAY[row.kelas]}
                    </td>
                    <td className="py-3 text-right font-mono text-xs text-ink-muted">
                      {row.support}
                    </td>
                    <td className="py-3 text-right font-mono text-xs text-ink font-medium">
                      {row.bigruF1.toFixed(4)}
                    </td>
                    <td className="py-3 text-right font-mono text-xs font-semibold text-lavender-ink">
                      {row.distilbertF1.toFixed(4)}
                    </td>
                    <td
                      className={`py-3 text-right font-mono text-xs font-semibold ${
                        row.selisih > 0
                          ? 'text-mint-ink'
                          : row.selisih < 0
                            ? 'text-coral-ink'
                            : 'text-ink-subtle'
                      }`}
                    >
                      {row.selisih > 0 ? '+' : ''}
                      {row.selisih.toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="lg:col-span-5 eduplex-card p-6 flex flex-col justify-between">
          <div>
            <h2 className="text-base font-semibold text-ink">Perbandingan Prediksi</h2>
            <p className="text-xs text-ink-muted mt-0.5 mb-5">
              Ringkasan kecocokan tebakan antara dua model.
            </p>

            <div className="h-3.5 w-full rounded-full overflow-hidden flex bg-line mb-5">
              <div
                style={{ width: `${(agreement.bothCorrect / totalOverlap) * 100}%` }}
                className="bg-sidebar h-full"
                title={`Keduanya benar: ${agreement.bothCorrect}`}
              />
              <div
                style={{ width: `${(agreement.onlyBert / totalOverlap) * 100}%` }}
                className="bg-accent h-full"
                title={`Hanya DistilBERT benar: ${agreement.onlyBert}`}
              />
              <div
                style={{ width: `${(agreement.onlyGru / totalOverlap) * 100}%` }}
                className="bg-lavender-ink h-full"
                title={`Hanya BiGRU benar: ${agreement.onlyGru}`}
              />
              <div
                style={{ width: `${(agreement.bothWrong / totalOverlap) * 100}%` }}
                className="bg-coral h-full"
                title={`Keduanya salah: ${agreement.bothWrong}`}
              />
            </div>

            <dl className="space-y-3 text-sm tabular-nums">
              <div className="flex items-center justify-between">
                <dt className="flex items-center gap-2.5 text-ink-muted">
                  <span className="h-2.5 w-2.5 rounded-full bg-sidebar shrink-0" />
                  Keduanya benar
                </dt>
                <dd className="font-mono text-xs font-semibold text-ink">
                  {agreement.bothCorrect} ({((agreement.bothCorrect / totalOverlap) * 100).toFixed(0)}%)
                </dd>
              </div>
              <div className="flex items-center justify-between">
                <dt className="flex items-center gap-2.5 text-ink-muted">
                  <span className="h-2.5 w-2.5 rounded-full bg-accent border border-accent-strong shrink-0" />
                  Hanya DistilBERT benar
                </dt>
                <dd className="font-mono text-xs font-semibold text-ink">
                  {agreement.onlyBert} ({((agreement.onlyBert / totalOverlap) * 100).toFixed(0)}%)
                </dd>
              </div>
              <div className="flex items-center justify-between">
                <dt className="flex items-center gap-2.5 text-ink-muted">
                  <span className="h-2.5 w-2.5 rounded-full bg-lavender-ink shrink-0" />
                  Hanya BiGRU benar
                </dt>
                <dd className="font-mono text-xs font-semibold text-ink">
                  {agreement.onlyGru} ({((agreement.onlyGru / totalOverlap) * 100).toFixed(0)}%)
                </dd>
              </div>
              <div className="flex items-center justify-between">
                <dt className="flex items-center gap-2.5 text-ink-muted">
                  <span className="h-2.5 w-2.5 rounded-full bg-coral shrink-0" />
                  Keduanya salah
                </dt>
                <dd className="font-mono text-xs font-semibold text-ink">
                  {agreement.bothWrong} ({((agreement.bothWrong / totalOverlap) * 100).toFixed(0)}%)
                </dd>
              </div>
            </dl>
          </div>
        </div>
      </section>

      {/* Confusion Matrices */}
      <section className="space-y-3">
        {!predictionSourceFile && hasCustomRawDataset && (
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 bg-peach-soft border border-peach-ink/20 rounded-2xl px-5 py-3 text-xs">
            <p className="text-ink leading-relaxed">
              Confusion Matrix saat ini masih menampilkan <strong className="font-semibold">{predictionCount} data contoh</strong>. Dataset ulasan mentah hanya memperbarui <strong>Distribusi Data &amp; Split</strong>; untuk memperbarui Confusion Matrix, unggah berkas prediksi hasil evaluasi Colab (<span className="font-mono">test_predictions_distilbert.csv</span> atau CSV berkolom <span className="font-mono">true_label</span> &amp; <span className="font-mono">pred_label</span>).
            </p>
            <button
              type="button"
              onClick={onNavigateArtifacts}
              className="inline-flex items-center px-3.5 py-1.5 rounded-full bg-sidebar text-white hover:bg-sidebar-elevated font-semibold whitespace-nowrap shrink-0 self-start sm:self-center"
            >
              Impor Prediksi →
            </button>
          </div>
        )}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <ConfusionMatrixCard
            title="Confusion Matrix — BiGRU"
            subtitle={
              predictionSourceFile
                ? hasGruPreds
                  ? `Sumber: ${predictionSourceFile} (${predictionCount.toLocaleString('id-ID')} sampel)`
                  : 'Kolom gru_pred tidak ditemukan pada berkas prediksi'
                : `Data contoh (${predictionCount} sampel) · Charcoal = tepat · Coral = salah`
            }
            data={gruMatrix}
            accent="gru"
            missingNotice={
              predictionSourceFile && !hasGruPreds
                ? `Berkas "${predictionSourceFile}" hanya berisi prediksi DistilBERT (tanpa kolom gru_pred). Tambahkan kolom gru_pred di CSV hasil Colab agar Confusion Matrix GRU tampil terpisah dan akurat.`
                : undefined
            }
          />
          <ConfusionMatrixCard
            title="Confusion Matrix — DistilBERT"
            subtitle={
              predictionSourceFile
                ? `Sumber: ${predictionSourceFile} (${predictionCount.toLocaleString('id-ID')} sampel) · Klik sel untuk detail`
                : `Data contoh (${predictionCount} sampel) · Klik sel untuk lihat ulasannya (τ = ${tau.toFixed(2)})`
            }
            data={bertMatrix}
            accent="bert"
            onCellClick={onInspectConfusionCell}
          />
        </div>
      </section>

      {/* Epoch Accuracy Curves */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="eduplex-card p-6">
          <div className="mb-4">
            <h3 className="text-base font-semibold text-ink">Akurasi Belajar — BiGRU</h3>
            <p className="text-xs text-ink-muted mt-0.5">Perbandingan akurasi data latih vs validasi</p>
          </div>
          <div className="h-52 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={gruHistory} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#eceef2" vertical={false} />
                <XAxis dataKey="epoch" tickFormatter={(v) => `E${v}`} tick={{ fontSize: 12, fill: '#6b7280' }} axisLine={{ stroke: '#eceef2' }} tickLine={false} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#9ca3af' }} axisLine={false} tickLine={false} />
                <Tooltip formatter={(value: unknown) => [Number(value).toFixed(4), '']} />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Line type="monotone" dataKey="trainAcc" name="Train Acc" stroke="#9ca3af" strokeWidth={2} dot={{ r: 3 }} />
                <Line type="monotone" dataKey="valAcc" name="Val Acc" stroke="#161722" strokeWidth={2.5} dot={{ r: 4, fill: '#161722' }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="eduplex-card p-6">
          <div className="mb-4">
            <h3 className="text-base font-semibold text-ink">Akurasi Belajar — DistilBERT</h3>
            <p className="text-xs text-ink-muted mt-0.5">Perbandingan akurasi data latih vs validasi</p>
          </div>
          <div className="h-52 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={bertHistory} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#eceef2" vertical={false} />
                <XAxis dataKey="epoch" tickFormatter={(v) => `E${v}`} tick={{ fontSize: 12, fill: '#6b7280' }} axisLine={{ stroke: '#eceef2' }} tickLine={false} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#9ca3af' }} axisLine={false} tickLine={false} />
                <Tooltip formatter={(value: unknown) => [Number(value).toFixed(4), '']} />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Line type="monotone" dataKey="trainAcc" name="Train Acc" stroke="#c8b6ff" strokeWidth={2.5} dot={{ r: 3, fill: '#6d5ce7' }} />
                <Line type="monotone" dataKey="valAcc" name="Val Acc" stroke="#6d5ce7" strokeWidth={2.5} dot={{ r: 4.5, fill: '#c8f159', stroke: '#161722', strokeWidth: 1.5 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>
    </div>
  );
};
