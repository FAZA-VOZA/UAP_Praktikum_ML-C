import React, { useRef, useState } from 'react';
import { ArrowRight, Loader2, RotateCcw, UploadCloud } from 'lucide-react';
import {
  AgreementStats,
  InferenceConfig,
  ModelMetricsRow,
  PerClassF1Row,
  PredictionRow,
  RawReviewRow,
  SENTIMENT_LABELS,
  SentimentLabel,
} from '../types';
import {
  detectArtifactType,
  detectBestColumns,
  mapRawDatasetRows,
  parseAgreement,
  parseF1PerClass,
  parseManualOverrides,
  parseModelComparison,
  parseTestPredictions,
  readJsonTextWithProgress,
  readSpreadsheetRows,
} from '../lib/artifactParser';

interface ImportArtifactsViewProps {
  onImportRawDataset: (rows: RawReviewRow[], fileName: string, append?: boolean) => void;
  onImportOverrides: (overrides: Record<string, SentimentLabel>, fileName: string) => void;
  onImportTestPredictions: (rows: PredictionRow[], fileName: string) => void;
  onImportModelComparison: (rows: ModelMetricsRow[], fileName: string) => void;
  onImportF1PerClass: (rows: PerClassF1Row[], fileName: string) => void;
  onImportAgreement: (stats: AgreementStats, fileName: string) => void;
  onImportInferenceConfig: (cfg: InferenceConfig, fileName: string) => void;
  onResetAll: () => void;
  onNavigateDataset: () => void;
  hasCustomRawDataset: boolean;
}

const HYPERPARAMS = [
  { group: 'Pembagian Data', param: 'Split Ratio', value: '70% Train · 15% Val · 15% Test (Stratified)' },
  { group: 'Oversampling', param: 'Target Minoritas', value: 'Rasio 0.50 · maks. 3x variasi aman' },
  { group: 'Bobot Kelas', param: 'Peredaman', value: 'Power 0.50 · clip maks. 4.0' },
  { group: 'Loss Function', param: 'Focal Loss', value: 'gamma = 1.5' },
  { group: 'BiGRU', param: 'Model 1', value: '2-layer BiGRU · 6 epoch · lr 1e-3' },
  { group: 'DistilBERT', param: 'Model 2', value: 'multilingual-cased · 3 epoch · lr 2e-5' },
  { group: 'Kalibrasi', param: 'Threshold Negatif (τ)', value: 'Pencarian grid 0.25–0.85' },
];

function parseInferenceConfigText(text: string): InferenceConfig {
  const data = JSON.parse(text.replace(/^\uFEFF/, '')) as Record<string, unknown>;
  const rawLabels = Array.isArray(data.labels) ? data.labels : SENTIMENT_LABELS;
  const validLabels = rawLabels
    .map((l) => String(l ?? '').trim().toLowerCase())
    .filter((l): l is SentimentLabel => SENTIMENT_LABELS.includes(l as SentimentLabel));
  return {
    negThreshold: Number(data.neg_threshold ?? 0.5),
    labels: validLabels.length === 4 ? validLabels : [...SENTIMENT_LABELS],
    numClasses: Number(data.num_classes ?? 4),
    maxLenBert: Number(data.max_len_bert ?? 128),
  };
}

export const ImportArtifactsView: React.FC<ImportArtifactsViewProps> = ({
  onImportRawDataset,
  onImportOverrides,
  onImportTestPredictions,
  onImportModelComparison,
  onImportF1PerClass,
  onImportAgreement,
  onImportInferenceConfig,
  onResetAll,
  onNavigateDataset,
  hasCustomRawDataset,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [progress, setProgress] = useState<{
    percent: number;
    fileName: string;
    stage: string;
    fileIndex: number;
    fileTotal: number;
  } | null>(null);
  const [appendMode, setAppendMode] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [importedRawNow, setImportedRawNow] = useState(false);

  const [lastRaw, setLastRaw] = useState<{
    fileName: string;
    headers: string[];
    rows: Record<string, unknown>[];
    textCol: string;
    labelCol: string;
  } | null>(null);

  const handleFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const files = Array.from(fileList);
    setError(null);
    setMessage(null);
    setImportedRawNow(false);
    setLoading(true);
    setProgress({
      percent: 0,
      fileName: files[0].name,
      stage: 'Menyiapkan berkas...',
      fileIndex: 1,
      fileTotal: files.length,
    });

    await new Promise((resolve) => setTimeout(resolve, 20));

    const messages: string[] = [];
    const errors: string[] = [];
    const batchedRawRows: RawReviewRow[] = [];
    const batchedRawNames: string[] = [];
    let singleRawMeta: typeof lastRaw = null;

    for (let fIdx = 0; fIdx < files.length; fIdx++) {
      const file = files[fIdx];
      const basePct = (fIdx / files.length) * 100;
      const slicePct = 100 / files.length;

      try {
        if (file.name.toLowerCase().endsWith('.json')) {
          const jsonText = await readJsonTextWithProgress(file, (p) => {
            const overall = Math.min(99, Math.round(basePct + (p.percent / 100) * slicePct));
            setProgress({
              percent: overall,
              fileName: file.name,
              stage: p.stage,
              fileIndex: fIdx + 1,
              fileTotal: files.length,
            });
          });
          const cfg = parseInferenceConfigText(jsonText);
          onImportInferenceConfig(cfg, file.name);
          messages.push(`Konfigurasi dimuat dari ${file.name} (τ = ${cfg.negThreshold.toFixed(2)}).`);
          continue;
        }

        const { headers, rows } = await readSpreadsheetRows(file, (p) => {
          const overall = Math.min(95, Math.round(basePct + (p.percent / 100) * slicePct));
          setProgress({
            percent: overall,
            fileName: file.name,
            stage: p.stage,
            fileIndex: fIdx + 1,
            fileTotal: files.length,
          });
        });

        if (rows.length === 0) {
          errors.push(`Berkas ${file.name} kosong.`);
          continue;
        }

        if (headers.length === 0) {
          errors.push(`Berkas ${file.name} tidak memiliki header kolom yang valid.`);
          continue;
        }

        const detected = detectArtifactType(file.name, headers);
        if (detected === 'test_predictions') {
          const parsed = parseTestPredictions(rows);
          if (parsed.length === 0) {
            errors.push(`Kolom prediksi di ${file.name} tidak valid.`);
            continue;
          }
          onImportTestPredictions(parsed, file.name);
          const hasGru = parsed.some((r) => Boolean(r.gruPredLabel));
          messages.push(
            `${parsed.length.toLocaleString('id-ID')} baris prediksi uji dimuat dari ${file.name} (Confusion Matrix DistilBERT diperbarui${hasGru ? ' & BiGRU' : '; tanpa kolom gru_pred'}).`
          );
        } else if (detected === 'model_comparison') {
          const parsed = parseModelComparison(rows);
          onImportModelComparison(parsed, file.name);
          messages.push(`Metrik komparasi dimuat dari ${file.name}.`);
        } else if (detected === 'f1_per_class') {
          const parsed = parseF1PerClass(rows);
          onImportF1PerClass(parsed, file.name);
          messages.push(`F1-Score per kelas dimuat dari ${file.name}.`);
        } else if (detected === 'model_agreement') {
          const parsed = parseAgreement(rows);
          if (parsed) {
            onImportAgreement(parsed, file.name);
            messages.push(`Kesepakatan model dimuat dari ${file.name}.`);
          }
        } else if (detected === 'manual_override') {
          const parsed = parseManualOverrides(rows);
          onImportOverrides(parsed, file.name);
          messages.push(`${Object.keys(parsed).length.toLocaleString('id-ID')} koreksi label dimuat dari ${file.name}.`);
        } else {
          setProgress({
            percent: Math.min(96, Math.round(basePct + 0.96 * slicePct)),
            fileName: file.name,
            stage: `Menyiapkan ${rows.length.toLocaleString('id-ID')} baris...`,
            fileIndex: fIdx + 1,
            fileTotal: files.length,
          });
          await new Promise((r) => setTimeout(r, 16));

          const { textCol, labelCol } = detectBestColumns(headers, rows);
          const mapped = mapRawDatasetRows(
            rows,
            textCol,
            labelCol || null,
            file.name
          );
          for (let i = 0; i < mapped.length; i++) {
            batchedRawRows.push(mapped[i]);
          }
          batchedRawNames.push(file.name);
          singleRawMeta = {
            fileName: file.name,
            headers,
            rows,
            textCol,
            labelCol,
          };
        }
      } catch (err) {
        const detail = err instanceof Error && err.message ? ` (${err.message})` : '';
        errors.push(`Gagal membaca ${file.name}${detail}.`);
      }
    }

    if (batchedRawRows.length > 0) {
      setProgress({
        percent: 98,
        fileName: batchedRawNames[batchedRawNames.length - 1],
        stage: `Memperbarui ${batchedRawRows.length.toLocaleString('id-ID')} baris...`,
        fileIndex: files.length,
        fileTotal: files.length,
      });
      await new Promise((r) => setTimeout(r, 20));

      const shouldAppend = appendMode && hasCustomRawDataset;
      const combinedName =
        batchedRawNames.length === 1
          ? batchedRawNames[0]
          : `${batchedRawNames.length} berkas (${batchedRawNames[0]} dkk.)`;
      onImportRawDataset(batchedRawRows, combinedName, shouldAppend);
      setImportedRawNow(true);
      setLastRaw(batchedRawNames.length === 1 ? singleRawMeta : null);
      const colInfo =
        batchedRawNames.length === 1 && singleRawMeta
          ? ` Kolom teks: "${singleRawMeta.textCol}"${
              singleRawMeta.labelCol
                ? `, label: "${singleRawMeta.labelCol}"`
                : ' (label otomatis)'
            }.`
          : '';
      messages.push(
        `${batchedRawRows.length.toLocaleString('id-ID')} baris ulasan ${
          shouldAppend ? 'ditambahkan' : 'dimuat'
        } dari ${combinedName}.${colInfo}`
      );
    }

    if (messages.length > 0) {
      setProgress({
        percent: 100,
        fileName: files[files.length - 1].name,
        stage: 'Selesai',
        fileIndex: files.length,
        fileTotal: files.length,
      });
      setMessage(messages.join(' '));
    } else {
      setProgress(null);
    }

    if (errors.length > 0) setError(errors.join(' '));
    setLoading(false);
  };

  const applyColumnMapping = () => {
    if (!lastRaw) return;
    const mapped = mapRawDatasetRows(
      lastRaw.rows,
      lastRaw.textCol,
      lastRaw.labelCol || null,
      lastRaw.fileName
    );
    onImportRawDataset(mapped, lastRaw.fileName, false);
    setImportedRawNow(true);
    setMessage(
      `${mapped.length.toLocaleString('id-ID')} baris ulasan diproses ulang dari ${lastRaw.fileName} memakai kolom "${lastRaw.textCol}".`
    );
  };

  const samplePreviewValue =
    lastRaw && lastRaw.rows.length > 0
      ? String(lastRaw.rows[0][lastRaw.textCol] ?? '').trim()
      : '';

  return (
    <div className="space-y-6">
      {/* Friendly Dropzone */}
      <section className="eduplex-card p-6">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            if (!loading) void handleFiles(e.dataTransfer.files);
          }}
          className={`border-2 border-dashed rounded-2xl px-6 py-12 text-center transition-colors ${
            dragging
              ? 'border-sidebar bg-accent-soft/70'
              : 'border-line-strong bg-canvas'
          }`}
        >
          <div className="h-12 w-12 rounded-full bg-lavender-soft text-lavender-ink mx-auto mb-4 flex items-center justify-center">
            {loading ? (
              <Loader2 className="h-6 w-6 animate-spin" />
            ) : (
              <UploadCloud className="h-6 w-6" />
            )}
          </div>
          <h2 className="text-base font-semibold text-ink">
            {loading
              ? `Mengimpor berkas... ${progress?.percent ?? 0}%`
              : 'Tarik & letakkan berkas CSV, Excel, atau JSON'}
          </h2>
          <p className="text-xs text-ink-muted mt-1.5 max-w-md mx-auto">
            Bisa mengunggah satu atau beberapa file sekaligus (seperti Part-1 &amp; Part-2) maupun hasil evaluasi dari Colab.
          </p>

          {hasCustomRawDataset && (
            <label className="mt-4 inline-flex items-center gap-2 text-xs text-ink-muted cursor-pointer select-none">
              <input
                type="checkbox"
                checked={appendMode}
                disabled={loading}
                onChange={(e) => setAppendMode(e.target.checked)}
                className="h-3.5 w-3.5 accent-sidebar rounded"
              />
              Tambahkan ke dataset saat ini (jangan timpa)
            </label>
          )}

          <div className="mt-5 flex flex-wrap items-center justify-center gap-3">
            <button
              type="button"
              disabled={loading}
              onClick={() => fileInputRef.current?.click()}
              className="px-6 py-2.5 text-xs font-bold text-accent-ink bg-accent hover:bg-accent-hover disabled:opacity-60 rounded-full transition-colors whitespace-nowrap shrink-0"
            >
              Pilih Berkas
            </button>
            <button
              type="button"
              disabled={loading}
              onClick={() => {
                onResetAll();
                setLastRaw(null);
                setImportedRawNow(false);
                setAppendMode(false);
                setProgress(null);
                setMessage('Dashboard dikembalikan ke data contoh.');
                setError(null);
              }}
              className="inline-flex items-center gap-1.5 px-5 py-2.5 text-xs font-medium text-ink border border-line bg-surface hover:bg-surface-subtle disabled:opacity-60 rounded-full transition-colors whitespace-nowrap shrink-0"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset ke Data Contoh
            </button>
          </div>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".csv,.xlsx,.xls,.json"
            onChange={(e) => {
              void handleFiles(e.target.files);
              e.target.value = '';
            }}
            className="hidden"
          />
        </div>

        {/* Upload Progress Bar */}
        {progress && (
          <div className="mt-4 rounded-2xl bg-sidebar text-white px-5 py-4">
            <div className="flex items-center justify-between gap-3 text-xs mb-2.5">
              <div className="min-w-0 truncate font-medium">
                {progress.fileTotal > 1 && (
                  <span className="text-accent mr-1.5 font-mono">
                    [{progress.fileIndex}/{progress.fileTotal}]
                  </span>
                )}
                {progress.fileName}
                <span className="text-sidebar-muted font-normal ml-2">
                  · {progress.stage}
                </span>
              </div>
              <span className="font-mono font-bold text-accent tabular-nums shrink-0">
                {progress.percent}%
              </span>
            </div>
            <div
              className="h-2.5 w-full rounded-full bg-sidebar-elevated overflow-hidden"
              role="progressbar"
              aria-valuenow={progress.percent}
              aria-valuemin={0}
              aria-valuemax={100}
              aria-label="Progres impor berkas"
            >
              <div
                style={{ width: `${progress.percent}%` }}
                className="h-full rounded-full bg-accent transition-[width] duration-150 ease-out"
              />
            </div>
          </div>
        )}

        {message && (
          <div className="mt-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 text-xs bg-mint-soft border border-mint-ink/15 rounded-2xl px-4 py-3">
            <span className="font-medium text-mint-ink">{message}</span>
            {importedRawNow && (
              <button
                type="button"
                onClick={onNavigateDataset}
                className="inline-flex items-center gap-1 px-3 py-1 rounded-full bg-mint-ink text-white hover:opacity-90 font-semibold whitespace-nowrap shrink-0 self-start sm:self-center"
              >
                Lihat Distribusi Data
                <ArrowRight className="h-3.5 w-3.5" />
              </button>
            )}
          </div>
        )}

        {error && (
          <div className="mt-4 text-xs font-medium text-coral-ink bg-coral-soft border border-coral/25 rounded-2xl px-4 py-3">
            {error}
          </div>
        )}

        {lastRaw && lastRaw.headers.length > 1 && (
          <div className="mt-5 pt-5 border-t border-line flex flex-col sm:flex-row sm:items-end gap-4">
            <div className="flex-1 min-w-0">
              <div className="text-xs font-semibold text-ink mb-2">
                Sesuaikan Kolom ({lastRaw.fileName} · {lastRaw.rows.length.toLocaleString('id-ID')} baris)
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <label className="text-xs text-ink-muted block">
                  Kolom Teks Ulasan
                  <select
                    value={lastRaw.textCol}
                    onChange={(e) =>
                      setLastRaw({ ...lastRaw, textCol: e.target.value })
                    }
                    className="mt-1 w-full px-3 py-2 border border-line rounded-lg bg-surface text-ink text-xs"
                  >
                    {lastRaw.headers.map((h) => (
                      <option key={h} value={h}>
                        {h}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="text-xs text-ink-muted block">
                  Kolom Label (opsional)
                  <select
                    value={lastRaw.labelCol}
                    onChange={(e) =>
                      setLastRaw({ ...lastRaw, labelCol: e.target.value })
                    }
                    className="mt-1 w-full px-3 py-2 border border-line rounded-lg bg-surface text-ink text-xs"
                  >
                    <option value="">Otomatis (aturan leksikon)</option>
                    {lastRaw.headers.map((h) => (
                      <option key={h} value={h}>
                        {h}
                      </option>
                    ))}
                  </select>
                </label>
              </div>
              {samplePreviewValue && (
                <p className="mt-2 text-[11px] text-ink-subtle truncate">
                  Contoh isi: <span className="font-mono text-ink-muted">"{samplePreviewValue}"</span>
                </p>
              )}
            </div>
            <button
              type="button"
              onClick={applyColumnMapping}
              className="px-5 py-2 text-xs font-bold text-accent-ink bg-accent hover:bg-accent-hover rounded-full whitespace-nowrap shrink-0"
            >
              Terapkan Kolom
            </button>
          </div>
        )}
      </section>

      {/* Lightweight Hyperparameter Reference */}
      <section className="eduplex-card p-6">
        <div className="mb-4">
          <h2 className="text-base font-semibold text-ink">Ringkasan Pengaturan Model</h2>
          <p className="text-xs text-ink-muted mt-0.5">
            Parameter utama yang dipakai pada notebook Google Colab.
          </p>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 text-xs">
          {HYPERPARAMS.map((hp) => (
            <div key={hp.param} className="rounded-2xl bg-canvas border border-line p-4">
              <div className="text-ink-subtle font-medium">{hp.group}</div>
              <div className="font-semibold text-ink mt-1">{hp.param}</div>
              <div className="text-ink-muted mt-0.5">{hp.value}</div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
};
