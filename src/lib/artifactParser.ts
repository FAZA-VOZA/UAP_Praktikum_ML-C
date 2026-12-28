import Papa from 'papaparse';
import * as XLSX from 'xlsx';
import {
  AgreementStats,
  InferenceConfig,
  ModelMetricsRow,
  PerClassF1Row,
  PredictionRow,
  ProcessedReviewRow,
  RawReviewRow,
  SENTIMENT_LABELS,
  SentimentLabel,
} from '../types';

function normalizeLabel(val: unknown): SentimentLabel | undefined {
  const s = String(val ?? '')
    .trim()
    .toLowerCase();
  if (SENTIMENT_LABELS.includes(s as SentimentLabel)) return s as SentimentLabel;
  if (s === 'negatif' || s === 'neg' || s === '0') return 'negative';
  if (s === 'netral' || s === 'neu' || s === '1') return 'neutral';
  if (s === 'positif' || s === 'pos' || s === '2') return 'positive';
  if (s === 'other' || s === 'lainnya' || s === '3') return 'others';
  return undefined;
}

function stripBomAndTrim(val: unknown): string {
  return String(val ?? '').replace(/^\uFEFF/, '').trim();
}

function getRowField(
  row: Record<string, unknown>,
  candidates: string[]
): unknown {
  const keys = Object.keys(row);
  const lowerMap = new Map<string, string>();
  for (let i = 0; i < keys.length; i++) {
    lowerMap.set(keys[i].trim().toLowerCase(), keys[i]);
  }
  for (let i = 0; i < candidates.length; i++) {
    const actualKey = lowerMap.get(candidates[i].toLowerCase());
    if (actualKey !== undefined) {
      const val = row[actualKey];
      if (val !== undefined && val !== null && String(val).trim() !== '') {
        return val;
      }
    }
  }
  return undefined;
}

export interface ReadProgress {
  percent: number;
  stage: string;
  loadedRows?: number;
}

export async function readSpreadsheetRows(
  file: File,
  onProgress?: (progress: ReadProgress) => void
): Promise<{ headers: string[]; rows: Record<string, unknown>[] }> {
  const lower = file.name.toLowerCase();

  if (lower.endsWith('.xlsx') || lower.endsWith('.xls')) {
    const buf = await new Promise<ArrayBuffer>((resolve, reject) => {
      const reader = new FileReader();
      reader.onprogress = (ev) => {
        if (ev.lengthComputable && onProgress) {
          const pct = Math.min(70, Math.round((ev.loaded / Math.max(1, ev.total)) * 70));
          onProgress({ percent: pct, stage: 'Membaca berkas Excel...' });
        }
      };
      reader.onerror = () => reject(reader.error ?? new Error('Gagal membaca berkas Excel.'));
      reader.onload = () => resolve(reader.result as ArrayBuffer);
      reader.readAsArrayBuffer(file);
    });

    onProgress?.({ percent: 75, stage: 'Mengurai lembar Excel...' });
    await new Promise((r) => setTimeout(r, 16));

    const wb = XLSX.read(buf, { type: 'array' });
    const firstSheet = wb.SheetNames[0];
    if (!firstSheet) return { headers: [], rows: [] };
    const sheet = wb.Sheets[firstSheet];
    const rawRows = XLSX.utils.sheet_to_json<Record<string, unknown>>(sheet, {
      defval: '',
    });
    if (rawRows.length === 0) return { headers: [], rows: [] };

    onProgress?.({
      percent: 90,
      stage: 'Merapikan kolom Excel...',
      loadedRows: rawRows.length,
    });
    await new Promise((r) => setTimeout(r, 16));

    const originalHeaders = Object.keys(rawRows[0]);
    const cleanHeaders = originalHeaders.map(stripBomAndTrim).filter(Boolean);
    const headerPairs = originalHeaders
      .map((orig) => ({ orig, clean: stripBomAndTrim(orig) }))
      .filter((p) => p.clean.length > 0);
    const needsRename = headerPairs.some((p) => p.orig !== p.clean) || headerPairs.length !== originalHeaders.length;
    if (!needsRename) {
      onProgress?.({ percent: 95, stage: 'Selesai membaca Excel', loadedRows: rawRows.length });
      return { headers: cleanHeaders, rows: rawRows };
    }
    const normalizedRows: Record<string, unknown>[] = new Array(rawRows.length);
    for (let rIdx = 0; rIdx < rawRows.length; rIdx++) {
      const src = rawRows[rIdx];
      const out: Record<string, unknown> = {};
      for (let i = 0; i < headerPairs.length; i++) {
        out[headerPairs[i].clean] = src[headerPairs[i].orig];
      }
      normalizedRows[rIdx] = out;
    }
    onProgress?.({ percent: 95, stage: 'Selesai membaca Excel', loadedRows: normalizedRows.length });
    return { headers: cleanHeaders, rows: normalizedRows };
  }

  // Stream CSV files in 512 KB chunks for low memory use and smooth real-time progress percentage
  const CHUNK_SIZE = 512 * 1024;
  const totalBytes = Math.max(1, file.size);
  onProgress?.({ percent: 1, stage: 'Memulai pembacaan CSV...' });

  return new Promise<{ headers: string[]; rows: Record<string, unknown>[] }>((resolve, reject) => {
    const collectedRows: Record<string, unknown>[] = [];
    let detectedFields: string[] = [];
    let lastPaintedPct = -1;
    let chunkCount = 0;

    Papa.parse<Record<string, unknown>>(file, {
      header: true,
      skipEmptyLines: 'greedy',
      chunkSize: CHUNK_SIZE,
      delimitersToGuess: [',', ';', '\t', '|'],
      transformHeader: (h: string) => stripBomAndTrim(h),
      chunk: (results, parser) => {
        chunkCount += 1;
        if (detectedFields.length === 0 && results.meta.fields && results.meta.fields.length > 0) {
          detectedFields = results.meta.fields.map(stripBomAndTrim).filter(Boolean);
        }
        const chunkData = results.data;
        for (let i = 0; i < chunkData.length; i++) {
          const item = chunkData[i];
          if (item && typeof item === 'object') {
            collectedRows.push(item);
          }
        }
        const cursor = Number(results.meta.cursor ?? 0);
        const estimatedBytes = Math.max(cursor, Math.min(totalBytes, chunkCount * CHUNK_SIZE));
        const pct = Math.min(92, Math.max(lastPaintedPct + 1, Math.round((estimatedBytes / totalBytes) * 92)));
        if (pct !== lastPaintedPct) {
          lastPaintedPct = pct;
          onProgress?.({
            percent: pct,
            stage: `Membaca CSV (${collectedRows.length.toLocaleString('id-ID')} baris)...`,
            loadedRows: collectedRows.length,
          });
          parser.pause();
          window.setTimeout(() => parser.resume(), 0);
        }
      },
      complete: () => {
        if (detectedFields.length === 0 && collectedRows.length > 0) {
          detectedFields = Object.keys(collectedRows[0]).map(stripBomAndTrim).filter(Boolean);
        }
        onProgress?.({
          percent: 94,
          stage: `Selesai membaca ${collectedRows.length.toLocaleString('id-ID')} baris`,
          loadedRows: collectedRows.length,
        });
        resolve({ headers: detectedFields, rows: collectedRows });
      },
      error: (err) => {
        reject(new Error(err?.message || 'Gagal mengurai berkas CSV.'));
      },
    });
  });
}

export function readJsonTextWithProgress(
  file: File,
  onProgress?: (progress: ReadProgress) => void
): Promise<string> {
  return new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onprogress = (ev) => {
      if (ev.lengthComputable && onProgress) {
        const pct = Math.min(95, Math.round((ev.loaded / Math.max(1, ev.total)) * 95));
        onProgress({ percent: pct, stage: 'Membaca berkas JSON...' });
      }
    };
    reader.onerror = () => reject(reader.error ?? new Error('Gagal membaca berkas JSON.'));
    reader.onload = () => resolve(String(reader.result ?? ''));
    reader.readAsText(file);
  });
}

const TEXT_COL_PRIORITY = [
  'ulasan',
  'review',
  'komentar',
  'comment',
  'isi_ulasan',
  'isi ulasan',
  'review_text',
  'norm_text',
  'text',
  'pesan',
  'feedback',
  'deskripsi',
  'content',
];

const LABEL_COL_NAMES = new Set([
  'label',
  'sentimen',
  'sentiment',
  'kelas',
  'class',
  'target',
  'label_sentimen',
]);

export function detectBestColumns(
  headers: string[],
  rows: Record<string, unknown>[]
): { textCol: string; labelCol: string } {
  if (headers.length === 0) return { textCol: '', labelCol: '' };

  // 1. Exact header match (case-insensitive)
  let textCol = headers.find((h) => TEXT_COL_PRIORITY.includes(h.toLowerCase()));

  // 2. Partial match
  if (!textCol) {
    textCol = headers.find((h) => {
      const l = h.toLowerCase();
      return (
        l.includes('ulasan') ||
        l.includes('review') ||
        l.includes('komentar') ||
        l.includes('comment') ||
        l.includes('text') ||
        l.includes('isi') ||
        l.includes('pesan')
      );
    });
  }

  // 3. Fallback: pick column with longest average text among first 60 non-empty rows
  if (!textCol) {
    const sampleSize = Math.min(rows.length, 60);
    let bestCol = headers[0];
    let bestScore = -1;
    for (const h of headers) {
      let sumLen = 0;
      let nonEmpty = 0;
      let alphaRows = 0;
      for (let i = 0; i < sampleSize; i++) {
        const rowObj = rows[i];
        if (!rowObj || typeof rowObj !== 'object') continue;
        const s = String(rowObj[h] ?? '').trim();
        if (!s) continue;
        nonEmpty += 1;
        sumLen += s.length;
        if (/[a-zA-Z]{2,}/.test(s) && !/^https?:\/\//i.test(s)) alphaRows += 1;
      }
      const avgLen = nonEmpty > 0 ? sumLen / nonEmpty : 0;
      const score = alphaRows > 0 ? avgLen * (alphaRows / Math.max(1, nonEmpty)) : 0;
      if (score > bestScore) {
        bestScore = score;
        bestCol = h;
      }
    }
    textCol = bestCol;
  }

  const labelCol =
    headers.find((h) => LABEL_COL_NAMES.has(h.toLowerCase())) ?? '';

  return { textCol, labelCol };
}

export type DetectedArtifactType =
  | 'test_predictions'
  | 'model_comparison'
  | 'f1_per_class'
  | 'model_agreement'
  | 'inference_config'
  | 'manual_override'
  | 'raw_dataset';

const TRUE_LABEL_ALIASES = [
  'true_label',
  'y_true',
  'actual',
  'actual_label',
  'true_class',
  'label_aktual',
  'label_asli',
  'ground_truth',
  'true',
];

const PRED_LABEL_ALIASES = [
  'pred_label',
  'y_pred',
  'predicted',
  'predicted_label',
  'pred_class',
  'distilbert_pred',
  'bert_pred',
  'pred_bert',
  'label_prediksi',
  'prediksi',
  'pred',
];

const GRU_PRED_ALIASES = [
  'gru_pred',
  'bigru_pred',
  'pred_gru',
  'pred_bigru',
  'gru_label',
  'bigru_label',
  'y_pred_gru',
];

export function detectArtifactType(
  fileName: string,
  headers: string[]
): DetectedArtifactType {
  const lowerName = fileName.toLowerCase();
  const h = new Set(headers.map((x) => x.trim().toLowerCase()));
  const hasAny = (list: string[]) => list.some((k) => h.has(k));

  if (lowerName.endsWith('.json') || lowerName.includes('inference_config')) {
    return 'inference_config';
  }
  if (
    (hasAny(TRUE_LABEL_ALIASES) && hasAny(PRED_LABEL_ALIASES)) ||
    (lowerName.includes('test_prediction') && hasAny(TRUE_LABEL_ALIASES))
  ) {
    return 'test_predictions';
  }
  if (h.has('model') && h.has('accuracy') && (h.has('f1-score (macro)') || h.has('precision (macro)') || h.has('f1_macro'))) {
    return 'model_comparison';
  }
  if (h.has('kelas') && (h.has('bigru f1') || h.has('bigru_f1')) && (h.has('distilbert f1') || h.has('distilbert_f1'))) {
    return 'f1_per_class';
  }
  if (h.has('agreement_rate') && h.has('both_correct')) {
    return 'model_agreement';
  }
  if (h.has('norm_text') && h.has('label_override')) {
    return 'manual_override';
  }
  return 'raw_dataset';
}

export function parseTestPredictions(rows: Record<string, unknown>[]): PredictionRow[] {
  const out: PredictionRow[] = [];
  for (let idx = 0; idx < rows.length; idx++) {
    const r = rows[idx];
    const trueLabel = normalizeLabel(getRowField(r, TRUE_LABEL_ALIASES));
    const predLabel = normalizeLabel(getRowField(r, PRED_LABEL_ALIASES));
    if (!trueLabel || !predLabel) continue;

    const rawReviewVal = getRowField(r, [
      'raw_review',
      'ulasan',
      'review',
      'review_text',
      'text',
      'komentar',
      'norm_review',
    ]);
    const rawReview = rawReviewVal ? String(rawReviewVal).trim() : `(Ulasan #${idx + 1})`;
    const normReviewVal = getRowField(r, ['norm_review', 'norm_text']);
    const normReview = normReviewVal ? String(normReviewVal).trim() : rawReview;

    const conf = Number(getRowField(r, ['confidence', 'conf', 'score', 'prob_max']) ?? 0.5);
    const loss = Number(getRowField(r, ['unweighted_loss', 'loss', 'sample_loss']) ?? 0);
    const statusRaw = String(getRowField(r, ['status']) ?? '').toUpperCase();
    const status: 'BENAR' | 'SALAH' =
      statusRaw === 'BENAR' || statusRaw === 'SALAH'
        ? (statusRaw as 'BENAR' | 'SALAH')
        : trueLabel === predLabel
          ? 'BENAR'
          : 'SALAH';

    const gruRaw = getRowField(r, GRU_PRED_ALIASES);
    const gruPredLabel = gruRaw !== undefined ? normalizeLabel(gruRaw) : undefined;

    const pNeg = getRowField(r, ['prob_negative', 'p_neg', 'prob_neg', 'prob_0']);
    const pNeu = getRowField(r, ['prob_neutral', 'p_neu', 'prob_neu', 'prob_1']);
    const pPos = getRowField(r, ['prob_positive', 'p_pos', 'prob_pos', 'prob_2']);
    const pOth = getRowField(r, ['prob_others', 'p_oth', 'prob_oth', 'prob_other', 'prob_3']);
    const hasProbs =
      pNeg !== undefined && pNeu !== undefined && pPos !== undefined && pOth !== undefined;
    const probs = hasProbs
      ? {
          negative: Number(pNeg),
          neutral: Number(pNeu),
          positive: Number(pPos),
          others: Number(pOth),
        }
      : undefined;

    out.push({
      id: out.length + 1,
      rawReview,
      normReview,
      trueLabel,
      predLabel,
      gruPredLabel,
      confidence: Number.isFinite(conf) ? conf : 0,
      unweightedLoss: Number.isFinite(loss) ? loss : 0,
      status,
      probs:
        probs &&
        Number.isFinite(probs.negative) &&
        Number.isFinite(probs.neutral) &&
        Number.isFinite(probs.positive) &&
        Number.isFinite(probs.others)
          ? probs
          : undefined,
    });
  }
  return out;
}

export function parseModelComparison(rows: Record<string, unknown>[]): ModelMetricsRow[] {
  return rows
    .filter((r) => {
      const m = String(getRowField(r, ['Model', 'model']) ?? '').toLowerCase();
      return m && !m.startsWith('selisih');
    })
    .map((r) => ({
      model: String(getRowField(r, ['Model', 'model']) ?? 'Model'),
      testSamples: Number(getRowField(r, ['Test Samples', 'test_samples']) ?? 0),
      accuracy: Number(getRowField(r, ['Accuracy', 'accuracy']) ?? 0),
      precisionMacro: Number(getRowField(r, ['Precision (Macro)', 'precision_macro']) ?? 0),
      recallMacro: Number(getRowField(r, ['Recall (Macro)', 'recall_macro']) ?? 0),
      f1Macro: Number(getRowField(r, ['F1-Score (Macro)', 'f1_macro']) ?? 0),
      f1Weighted: Number(getRowField(r, ['F1-Score (Weighted)', 'f1_weighted']) ?? 0),
    }));
}

export function parseF1PerClass(rows: Record<string, unknown>[]): PerClassF1Row[] {
  const out: PerClassF1Row[] = [];
  for (const r of rows) {
    const kelas = normalizeLabel(getRowField(r, ['Kelas', 'kelas', 'class']));
    if (!kelas) continue;
    const bigruF1 = Number(getRowField(r, ['BiGRU F1', 'bigru_f1', 'gru_f1']) ?? 0);
    const distilbertF1 = Number(getRowField(r, ['DistilBERT F1', 'distilbert_f1', 'bert_f1']) ?? 0);
    out.push({
      kelas,
      support: Number(getRowField(r, ['Support', 'support']) ?? 0),
      bigruF1,
      distilbertF1,
      selisih: Number(getRowField(r, ['Selisih', 'selisih']) ?? distilbertF1 - bigruF1),
    });
  }
  return out;
}

export function parseAgreement(rows: Record<string, unknown>[]): AgreementStats | null {
  if (rows.length === 0) return null;
  const r = rows[0];
  return {
    agreementRate: Number(getRowField(r, ['agreement_rate']) ?? 0),
    bothCorrect: Number(getRowField(r, ['both_correct']) ?? 0),
    onlyGru: Number(getRowField(r, ['only_gru']) ?? 0),
    onlyBert: Number(getRowField(r, ['only_bert']) ?? 0),
    bothWrong: Number(getRowField(r, ['both_wrong']) ?? 0),
  };
}

export async function parseInferenceConfig(file: File): Promise<InferenceConfig> {
  const data = JSON.parse(await file.text()) as Record<string, unknown>;
  const rawLabels = Array.isArray(data.labels) ? data.labels : SENTIMENT_LABELS;
  const labels = rawLabels
    .map((l) => normalizeLabel(l))
    .filter((l): l is SentimentLabel => Boolean(l));
  return {
    negThreshold: Number(data.neg_threshold ?? 0.5),
    labels: labels.length === 4 ? labels : [...SENTIMENT_LABELS],
    numClasses: Number(data.num_classes ?? 4),
    maxLenBert: Number(data.max_len_bert ?? 128),
  };
}

export function mapRawDatasetRows(
  rows: Record<string, unknown>[],
  textCol: string,
  labelCol: string | null,
  sourceFile: string
): RawReviewRow[] {
  return rows.map((r) => ({
    rawText: String(r[textCol] ?? ''),
    explicitLabel: labelCol ? normalizeLabel(r[labelCol]) : undefined,
    sourceFile,
  }));
}

export function parseManualOverrides(rows: Record<string, unknown>[]): Record<string, SentimentLabel> {
  const overrides: Record<string, SentimentLabel> = {};
  for (const r of rows) {
    const k = String(getRowField(r, ['norm_text']) ?? '').trim();
    const lbl = normalizeLabel(getRowField(r, ['label_override']));
    if (k && lbl) overrides[k] = lbl;
  }
  return overrides;
}

export function downloadCsv(filename: string, data: Record<string, unknown>[]): void {
  const csv = Papa.unparse(data);
  const blob = new Blob(['\uFEFF' + csv], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export function exportAuditSampleCsv(rows: ProcessedReviewRow[]): void {
  downloadCsv(
    'audit_label_sample.csv',
    rows.map((r) => ({
      Ulasan: r.rawText,
      norm_text: r.normText,
      rule_score: r.ruleScore,
      label: r.label,
    }))
  );
}

export function exportPredictionsCsv(rows: PredictionRow[]): void {
  downloadCsv(
    'test_predictions_distilbert.csv',
    rows.map((r) => ({
      raw_review: r.rawReview,
      norm_review: r.normReview,
      true_label: r.trueLabel,
      pred_label: r.predLabel,
      confidence: r.confidence,
      unweighted_loss: r.unweightedLoss,
      status: r.status,
    }))
  );
}

export function exportComparisonCsv(metrics: ModelMetricsRow[]): void {
  downloadCsv(
    'model_comparison.csv',
    metrics.map((m) => ({
      Model: m.model,
      'Test Samples': m.testSamples,
      Accuracy: Number(m.accuracy.toFixed(4)),
      'Precision (Macro)': Number(m.precisionMacro.toFixed(4)),
      'Recall (Macro)': Number(m.recallMacro.toFixed(4)),
      'F1-Score (Macro)': Number(m.f1Macro.toFixed(4)),
      'F1-Score (Weighted)': Number(m.f1Weighted.toFixed(4)),
    }))
  );
}
