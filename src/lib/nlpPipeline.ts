import {
  AgreementStats,
  ConflictSummary,
  ConfusionMatrixData,
  LivePredictionResult,
  ModelMetricsRow,
  OversampleConfig,
  PerClassF1Row,
  PredictionRow,
  ProcessedReviewRow,
  RawReviewRow,
  SENTIMENT_LABELS,
  SentimentLabel,
  SplitComputation,
  TokenImpact,
} from '../types';

export const SEED = 42;

export const LABEL2ID: Record<SentimentLabel, number> = {
  negative: 0,
  neutral: 1,
  positive: 2,
  others: 3,
};

export const ID2LABEL: Record<number, SentimentLabel> = {
  0: 'negative',
  1: 'neutral',
  2: 'positive',
  3: 'others',
};

export const SLANG_MAP: Record<string, string> = {
  yg: 'yang',
  bgt: 'banget',
  bngt: 'banget',
  bgtu: 'begitu',
  tdk: 'tidak',
  gak: 'tidak',
  ga: 'tidak',
  nggak: 'tidak',
  ngga: 'tidak',
  gk: 'tidak',
  kagak: 'tidak',
  blm: 'belum',
  blom: 'belum',
  jgn: 'jangan',
  udh: 'sudah',
  sdh: 'sudah',
  dah: 'sudah',
  kmrn: 'kemarin',
  bgs: 'bagus',
  bgus: 'bagus',
  bsg: 'bagus',
  bgtus: 'bagus',
  dgn: 'dengan',
  dr: 'dari',
  jg: 'juga',
  aja: 'saja',
  aj: 'saja',
  sy: 'saya',
  trs: 'terus',
  sm: 'sama',
  tp: 'tapi',
  tpi: 'tapi',
  kl: 'kalau',
  klo: 'kalau',
  kalo: 'kalau',
  krn: 'karena',
  karna: 'karena',
  recomended: 'recommended',
  rekomen: 'recommended',
  rekomendasi: 'recommended',
  mantul: 'mantap betul',
  cpt: 'cepat',
  cepet: 'cepat',
  cpet: 'cepat',
  bocor: 'rusak',
  layu: 'mati',
  kering: 'mati',
  zonk: 'buruk',
};

export const EMOJI_MAP: Record<string, string> = {
  '👍': ' bagus ',
  '👌': ' oke ',
  '❤️': ' suka ',
  '❤': ' suka ',
  '😍': ' sangat suka ',
  '🥰': ' sangat suka ',
  '⭐': ' bintang ',
  '🌟': ' sangat bagus ',
  '💯': ' mantap ',
  '😡': ' marah ',
  '🤬': ' sangat kecewa ',
  '👎': ' jelek ',
  '😭': ' kecewa ',
  '😢': ' kecewa ',
  '💔': ' rusak ',
  '🙏': ' terima kasih ',
  '🙂': ' biasa ',
};

const NEGATION_PHRASES: Array<[RegExp, string]> = [
  [
    /\b(tidak|bukan|jangan|kurang|belum|tanpa|batal)\s+(bagus|mantap|oke|ok|sip|puas|sesuai|subur|segar|bermanfaat|recommended)\b/g,
    'neg_$2',
  ],
  [
    /\b(tidak|bukan|jangan|kurang|belum|tanpa)\s+(kecewa|rusak|mati|busuk|jelek|buruk|mahal|lama)\b/g,
    'pos_$2',
  ],
];

export const POS_TERMS: Record<string, number> = {
  bagus: 1.5,
  mantap: 1.8,
  oke: 1.0,
  ok: 1.0,
  sip: 1.2,
  recommended: 2.0,
  puas: 1.8,
  cepat: 1.0,
  ramah: 1.0,
  subur: 2.0,
  segar: 1.8,
  bermanfaat: 1.6,
  alhamdulillah: 1.2,
  ori: 1.5,
  original: 1.5,
  sesuai: 1.2,
  tebal: 1.0,
  rapi: 1.0,
  pos_kecewa: 1.5,
  pos_rusak: 1.5,
  pos_mati: 1.5,
  pos_jelek: 1.5,
};

export const NEG_TERMS: Record<string, number> = {
  jelek: -1.8,
  buruk: -1.8,
  kecewa: -2.2,
  rusak: -2.0,
  mati: -2.2,
  busuk: -2.2,
  parah: -2.0,
  zonk: -2.5,
  bohong: -2.5,
  palsu: -2.5,
  bocor: -2.0,
  layu: -1.8,
  kering: -1.2,
  mahal: -1.0,
  lama: -0.8,
  neg_bagus: -1.8,
  neg_mantap: -1.8,
  neg_oke: -1.4,
  neg_sip: -1.4,
  neg_puas: -2.0,
  neg_sesuai: -2.0,
  neg_subur: -1.8,
  neg_recommended: -2.0,
};

const DOMAIN_REGEX =
  /\b(pupuk|benih|bibit|tanaman|daun|akar|buah|cabai|padi|jagung|media|tanam|pot|polybag|kemasan|packing|pengiriman|kurir|ongkir|toko|seller|barang|produk|harga|kualitas)\b/;

const OTHERS_REGEX =
  /\b(promo|diskon|voucher|affiliate|affiliasi|slot|judi|pinjol|crypto|wa\b|whatsapp|instagram|tiktok|cek profil|follow|subscribe|cuaca|politik|bola|film|resep|curhat)\b/;

const PRODUCT_ISSUE_REGEX =
  /\b(bocor|rusak|mati|busuk|palsu|zonk|neg_sesuai|neg_puas)\b/;

const EMOJI_NORMALIZED_MAP = new Map<string, string>();
for (const [emo, rep] of Object.entries(EMOJI_MAP)) {
  const cleanKey = emo.replace(/\ufe0f|\u200d/g, '');
  EMOJI_NORMALIZED_MAP.set(cleanKey, rep);
}
const EMOJI_REGEX = new RegExp(
  Array.from(EMOJI_NORMALIZED_MAP.keys())
    .sort((a, b) => b.length - a.length)
    .map((k) => k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
    .join('|'),
  'g'
);

const SLANG_LOOKUP = new Map<string, string>(Object.entries(SLANG_MAP));
const POS_LOOKUP = new Map<string, number>(Object.entries(POS_TERMS));
const NEG_LOOKUP = new Map<string, number>(Object.entries(NEG_TERMS));
const VARIATION_REGEX = /\ufe0f|\u200d/g;
const URL_REGEX = /https?:\/\/\S+|www\.\S+/g;
const NON_WORD_REGEX = /[^\w\s.,!?]/g;
const ELONGATION_REGEX = /([a-z])\1{2,}/g;
const MULTI_SPACE_REGEX = /\s+/g;
const PUNCT_CLEAN_REGEX = /[.,!?]/g;

export function normalizeIndonesianReview(text: string): string {
  let t = String(text ?? '').toLowerCase();
  if (VARIATION_REGEX.test(t)) {
    VARIATION_REGEX.lastIndex = 0;
    t = t.replace(VARIATION_REGEX, '');
  }
  t = t.replace(EMOJI_REGEX, (m) => EMOJI_NORMALIZED_MAP.get(m) ?? ' ');
  if (t.indexOf('http') !== -1 || t.indexOf('www.') !== -1) {
    t = t.replace(URL_REGEX, ' ');
  }
  t = t.replace(NON_WORD_REGEX, ' ');
  t = t.replace(ELONGATION_REGEX, '$1$1');
  t = t.trim();
  if (!t) return '';
  const rawTokens = t.split(MULTI_SPACE_REGEX);
  for (let i = 0; i < rawTokens.length; i++) {
    const mapped = SLANG_LOOKUP.get(rawTokens[i]);
    if (mapped !== undefined) rawTokens[i] = mapped;
  }
  t = rawTokens.join(' ');
  for (let i = 0; i < NEGATION_PHRASES.length; i++) {
    const [pattern, repl] = NEGATION_PHRASES[i];
    pattern.lastIndex = 0;
    t = t.replace(pattern, repl);
  }
  return t.replace(MULTI_SPACE_REGEX, ' ').trim();
}

export function isOutOfDomainReview(normText: string): boolean {
  const cleaned = normText.replace(PUNCT_CLEAN_REGEX, ' ').trim();
  const cleanTokens = cleaned ? cleaned.split(MULTI_SPACE_REGEX) : [];
  const hasDomain = DOMAIN_REGEX.test(normText);
  const hasOthersKw = OTHERS_REGEX.test(normText);
  let hasLex = false;
  for (let i = 0; i < cleanTokens.length; i++) {
    if (POS_LOOKUP.has(cleanTokens[i]) || NEG_LOOKUP.has(cleanTokens[i])) {
      hasLex = true;
      break;
    }
  }
  if (hasOthersKw && !hasDomain) return true;
  if (cleanTokens.length <= 2 && !hasDomain && !hasLex) return true;
  return false;
}

export function scoredRuleLabel(normText: string): {
  label: SentimentLabel;
  score: number;
  posScore: number;
  negScore: number;
  isOutOfDomain: boolean;
} {
  if (isOutOfDomainReview(normText)) {
    return { label: 'others', score: 0, posScore: 0, negScore: 0, isOutOfDomain: true };
  }
  const cleaned = normText.replace(PUNCT_CLEAN_REGEX, ' ').trim();
  const tokens = cleaned ? cleaned.split(MULTI_SPACE_REGEX) : [];
  let posScore = 0;
  let negScore = 0;
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    const p = POS_LOOKUP.get(tok);
    if (p !== undefined) posScore += p;
    const n = NEG_LOOKUP.get(tok);
    if (n !== undefined) negScore += Math.abs(n);
  }
  if (PRODUCT_ISSUE_REGEX.test(normText) && posScore > 0) {
    negScore += 1.0;
  }
  const total = Math.round((posScore - negScore) * 100) / 100;
  if (total >= 1.5 && negScore <= 1.0) {
    return { label: 'positive', score: total, posScore, negScore, isOutOfDomain: false };
  }
  if (total <= -1.2 && posScore <= 1.5) {
    return { label: 'negative', score: total, posScore, negScore, isOutOfDomain: false };
  }
  return { label: 'neutral', score: total, posScore, negScore, isOutOfDomain: false };
}

function emptyLabelCounts(): Record<SentimentLabel, number> {
  return { negative: 0, neutral: 0, positive: 0, others: 0 };
}

// Seeded deterministic PRNG (Mulberry32) mirroring SEED=42 reproducibility
function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function processRawDataset(
  rawRows: RawReviewRow[],
  overrides?: Record<string, SentimentLabel>
): ConflictSummary {
  const rawCount = rawRows.length;
  let filteredShortCount = 0;

  const normalizedEntries: Array<{
    rawText: string;
    normText: string;
    label: SentimentLabel;
    ruleScore: number;
    sourceFile: string;
    isManualOverride: boolean;
  }> = [];

  const hasOverrides = Boolean(overrides && Object.keys(overrides).length > 0);
  const overrideMap = hasOverrides ? new Map(Object.entries(overrides!)) : null;

  for (let i = 0; i < rawRows.length; i++) {
    const r = rawRows[i];
    const raw = String(r.rawText ?? '').trim();
    if (!raw) {
      filteredShortCount += 1;
      continue;
    }
    const normText = normalizeIndonesianReview(raw);
    if (normText.length < 2) {
      filteredShortCount += 1;
      continue;
    }
    const scored = scoredRuleLabel(normText);
    let label: SentimentLabel =
      r.explicitLabel && SENTIMENT_LABELS.includes(r.explicitLabel)
        ? r.explicitLabel
        : scored.label;
    let isManualOverride = false;
    if (overrideMap && overrideMap.has(normText)) {
      label = overrideMap.get(normText)!;
      isManualOverride = true;
    }
    normalizedEntries.push({
      rawText: raw,
      normText,
      label,
      ruleScore: scored.score,
      sourceFile: r.sourceFile ?? 'dataset',
      isManualOverride,
    });
  }

  // Group by normText to detect label conflicts & resolve via majority vote (using flat integer counters)
  const grouped = new Map<string, [number, number, number, number]>();
  for (let i = 0; i < normalizedEntries.length; i++) {
    const item = normalizedEntries[i];
    let counts = grouped.get(item.normText);
    if (!counts) {
      counts = [0, 0, 0, 0];
      grouped.set(item.normText, counts);
    }
    counts[LABEL2ID[item.label]] += 1;
  }

  let conflictGroups = 0;
  const resolvedLabel = new Map<string, SentimentLabel>();
  for (const [text, counts] of grouped.entries()) {
    let nonZero = 0;
    let bestId = 1;
    let bestCnt = -1;
    for (let id = 0; id < 4; id++) {
      if (counts[id] > 0) nonZero += 1;
      if (counts[id] > bestCnt) {
        bestCnt = counts[id];
        bestId = id;
      }
    }
    if (nonZero > 1) conflictGroups += 1;
    resolvedLabel.set(text, ID2LABEL[bestId]);
  }

  // Deduplicate keeping first occurrence
  const seen = new Set<string>();
  const deduped: ProcessedReviewRow[] = [];
  const classCounts = emptyLabelCounts();
  let nextId = 1;
  for (let i = 0; i < normalizedEntries.length; i++) {
    const item = normalizedEntries[i];
    if (seen.has(item.normText)) continue;
    seen.add(item.normText);
    const finalLabel = resolvedLabel.get(item.normText) ?? item.label;
    classCounts[finalLabel] += 1;
    deduped.push({
      id: nextId++,
      rawText: item.rawText,
      normText: item.normText,
      label: finalLabel,
      labelId: LABEL2ID[finalLabel],
      ruleScore: item.ruleScore,
      sourceFile: item.sourceFile,
      isManualOverride: item.isManualOverride,
    });
  }

  // Build audit sample mirroring Cell 4: borderline (<= 1.2) + others + random (O(k) Fisher-Yates)
  const borderline: ProcessedReviewRow[] = [];
  const othersSample: ProcessedReviewRow[] = [];
  for (let i = 0; i < deduped.length && (borderline.length < 100 || othersSample.length < 50); i++) {
    const row = deduped[i];
    if (borderline.length < 100 && Math.abs(row.ruleScore) <= 1.2) borderline.push(row);
    if (othersSample.length < 50 && row.label === 'others') othersSample.push(row);
  }

  const rng = createRng(SEED);
  const sampleTarget = Math.min(150, deduped.length);
  const pickedIndices = new Set<number>();
  const randomSample: ProcessedReviewRow[] = [];
  if (sampleTarget === deduped.length) {
    randomSample.push(...deduped);
  } else {
    while (randomSample.length < sampleTarget) {
      const idx = Math.floor(rng() * deduped.length);
      if (!pickedIndices.has(idx)) {
        pickedIndices.add(idx);
        randomSample.push(deduped[idx]);
      }
    }
  }

  const auditSeen = new Set<string>();
  const auditSample: ProcessedReviewRow[] = [];
  for (const row of [...borderline, ...othersSample, ...randomSample]) {
    if (!auditSeen.has(row.normText)) {
      auditSeen.add(row.normText);
      auditSample.push(row);
    }
  }

  return {
    rawCount,
    filteredShortCount,
    conflictGroups,
    beforeDedup: normalizedEntries.length,
    afterDedup: deduped.length,
    duplicatesRemoved: normalizedEntries.length - deduped.length,
    rows: deduped,
    auditSample,
    classCounts,
  };
}

export function computeStratifiedSplitAndWeights(
  classCounts: Record<SentimentLabel, number>,
  config: OversampleConfig
): SplitComputation {
  const trainOrigCounts = emptyLabelCounts();
  const valCounts = emptyLabelCounts();
  const testCounts = emptyLabelCounts();

  for (const lbl of SENTIMENT_LABELS) {
    const total = classCounts[lbl] ?? 0;
    const trainN = Math.round(total * 0.7);
    const remaining = Math.max(0, total - trainN);
    const valN = Math.floor(remaining * 0.5);
    const testN = remaining - valN;
    trainOrigCounts[lbl] = trainN;
    valCounts[lbl] = valN;
    testCounts[lbl] = testN;
  }

  const maxCnt = Math.max(...SENTIMENT_LABELS.map((l) => trainOrigCounts[l]), 1);
  const targetCnt = Math.floor(maxCnt * config.minorityTargetRatio);

  const syntheticByClass = emptyLabelCounts();
  const trainBalancedCounts = emptyLabelCounts();

  for (const lbl of SENTIMENT_LABELS) {
    const cnt = trainOrigCounts[lbl];
    let added = 0;
    if (config.enableMinorityOversample && cnt > 0) {
      const needed = Math.max(0, targetCnt - cnt);
      added = Math.min(needed, cnt * config.maxPerOriginal);
    }
    syntheticByClass[lbl] = added;
    trainBalancedCounts[lbl] = cnt + added;
  }

  const totalBal = SENTIMENT_LABELS.reduce((s, l) => s + trainBalancedCounts[l], 0);
  const rawWeights = emptyLabelCounts();
  const dampedPre = emptyLabelCounts();

  for (const lbl of SENTIMENT_LABELS) {
    const c = Math.max(trainBalancedCounts[lbl], 1);
    const rw = totalBal / (SENTIMENT_LABELS.length * c);
    rawWeights[lbl] = Math.round(rw * 10000) / 10000;
    const dw = Math.min(
      config.weightClipMax,
      Math.max(0.1, Math.pow(rw, config.weightPower))
    );
    dampedPre[lbl] = dw;
  }

  const meanDw =
    SENTIMENT_LABELS.reduce((s, l) => s + dampedPre[l], 0) / SENTIMENT_LABELS.length || 1;
  const dampedWeights = emptyLabelCounts();
  for (const lbl of SENTIMENT_LABELS) {
    dampedWeights[lbl] = Math.round((dampedPre[lbl] / meanDw) * 10000) / 10000;
  }

  const trainOrigCount = SENTIMENT_LABELS.reduce((s, l) => s + trainOrigCounts[l], 0);
  const trainBalancedCount = totalBal;
  const syntheticAdded = trainBalancedCount - trainOrigCount;
  const valCount = SENTIMENT_LABELS.reduce((s, l) => s + valCounts[l], 0);
  const testCount = SENTIMENT_LABELS.reduce((s, l) => s + testCounts[l], 0);

  return {
    trainOrigCount,
    trainBalancedCount,
    syntheticAdded,
    valCount,
    testCount,
    trainOrigCounts,
    trainBalancedCounts,
    valCounts,
    testCounts,
    syntheticByClass,
    dampedWeights,
    rawWeights,
  };
}

// Compute softmax probabilities deterministically from notebook rule scores for live preview
function softmax(logits: number[]): number[] {
  const maxL = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxL));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((v) => v / sum);
}

function getLexiconProbabilities(normText: string): {
  probs: Record<SentimentLabel, number>;
  scored: ReturnType<typeof scoredRuleLabel>;
} {
  const scored = scoredRuleLabel(normText);
  let logits: number[];
  if (scored.isOutOfDomain) {
    logits = [-1.4, -0.8, -1.5, 2.8];
  } else {
    const s = scored.score;
    const negLogit = -s * 0.95 + (scored.negScore > 1.2 ? 0.6 : -0.3);
    const posLogit = s * 0.9 + (scored.posScore > 1.2 ? 0.4 : -0.3);
    const neuLogit = 1.15 - Math.abs(s) * 0.65;
    const othLogit = -1.6 - (scored.posScore + scored.negScore) * 0.25;
    logits = [negLogit, neuLogit, posLogit, othLogit];
  }
  const p = softmax(logits);
  return {
    probs: {
      negative: p[0],
      neutral: p[1],
      positive: p[2],
      others: p[3],
    },
    scored,
  };
}

function argmaxLabel(probs: Record<SentimentLabel, number>): SentimentLabel {
  let best: SentimentLabel = 'neutral';
  let bestVal = -Infinity;
  for (const l of SENTIMENT_LABELS) {
    if (probs[l] > bestVal) {
      bestVal = probs[l];
      best = l;
    }
  }
  return best;
}

export function applyNegThreshold(
  probs: Record<SentimentLabel, number>,
  tau: number
): SentimentLabel {
  if (probs.negative >= tau) return 'negative';
  return argmaxLabel(probs);
}

export function predictReviewLive(text: string, tau: number): LivePredictionResult {
  const cleaned = normalizeIndonesianReview(text);
  const { probs, scored } = getLexiconProbabilities(cleaned);
  const rawPrediction = argmaxLabel(probs);
  const prediction = applyNegThreshold(probs, tau);
  const thresholdTriggered = rawPrediction !== prediction && prediction === 'negative';

  const tokens = cleaned.replace(/[.,!?]/g, ' ').split(/\s+/).filter(Boolean);
  const matchedTerms: LivePredictionResult['matchedTerms'] = [];
  const seenTerms = new Set<string>();
  for (const tok of tokens) {
    if (seenTerms.has(tok)) continue;
    if (tok in POS_TERMS) {
      seenTerms.add(tok);
      matchedTerms.push({ term: tok, score: POS_TERMS[tok], type: 'pos' });
    } else if (tok in NEG_TERMS) {
      seenTerms.add(tok);
      matchedTerms.push({ term: tok, score: NEG_TERMS[tok], type: 'neg' });
    } else if (DOMAIN_REGEX.test(tok)) {
      seenTerms.add(tok);
      matchedTerms.push({ term: tok, score: 0, type: 'domain' });
    } else if (OTHERS_REGEX.test(tok)) {
      seenTerms.add(tok);
      matchedTerms.push({ term: tok, score: 0, type: 'others' });
    }
  }

  // Exact token-occlusion logic from Cell 11
  const baseConf = probs[prediction];
  const impacts: TokenImpact[] = [];
  const rawWords = cleaned.split(/\s+/).filter(Boolean);
  for (let i = 0; i < rawWords.length; i++) {
    const masked = [...rawWords.slice(0, i), ...rawWords.slice(i + 1)].join(' ');
    if (!masked) continue;
    const maskedProbs = getLexiconProbabilities(masked).probs;
    const drop = Math.round((baseConf - maskedProbs[prediction]) * 10000) / 10000;
    impacts.push({
      token: rawWords[i],
      impact: drop,
      direction: drop > 0.005 ? 'mendukung' : drop < -0.005 ? 'melemahkan' : 'netral',
    });
  }
  impacts.sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));

  return {
    input: text,
    cleaned,
    prediction,
    rawPrediction,
    thresholdTriggered,
    confidence: probs[prediction],
    ruleScore: scored.score,
    posScore: scored.posScore,
    negScore: scored.negScore,
    isOutOfDomain: scored.isOutOfDomain,
    matchedTerms,
    probs,
    impacts: impacts.slice(0, 8),
  };
}

export function recalibratePredictions(
  predictions: PredictionRow[],
  tau: number
): PredictionRow[] {
  return predictions.map((row) => {
    if (!row.probs) return row;
    const predLabel = applyNegThreshold(row.probs, tau);
    const trueProb = Math.max(row.probs[row.trueLabel] ?? 1e-6, 1e-6);
    return {
      ...row,
      predLabel,
      confidence: Math.round(Math.max(...Object.values(row.probs)) * 10000) / 10000,
      unweightedLoss: Math.round(-Math.log(trueProb) * 10000) / 10000,
      status: predLabel === row.trueLabel ? 'BENAR' : 'SALAH',
    };
  });
}

export function buildConfusionMatrix(
  rows: PredictionRow[],
  useGru = false
): ConfusionMatrixData {
  const matrix = Array.from({ length: 4 }, () => [0, 0, 0, 0]);
  for (const r of rows) {
    const t = LABEL2ID[r.trueLabel];
    const pred = useGru && r.gruPredLabel ? r.gruPredLabel : r.predLabel;
    const p = LABEL2ID[pred];
    if (t !== undefined && p !== undefined) {
      matrix[t][p] += 1;
    }
  }
  return { labels: [...SENTIMENT_LABELS], matrix };
}

export function computeMetricsFromPredictions(
  rows: PredictionRow[],
  modelName: string,
  useGru = false
): ModelMetricsRow {
  const n = rows.length || 1;
  const cm = buildConfusionMatrix(rows, useGru).matrix;
  let correct = 0;
  const supports = [0, 0, 0, 0];
  const f1s = [0, 0, 0, 0];
  let sumPrec = 0;
  let sumRec = 0;
  let sumF1 = 0;
  let weightedF1Sum = 0;

  for (let i = 0; i < 4; i++) {
    const tp = cm[i][i];
    correct += tp;
    const rowSum = cm[i].reduce((a, b) => a + b, 0);
    const colSum = cm.reduce((a, row) => a + row[i], 0);
    supports[i] = rowSum;
    const prec = colSum > 0 ? tp / colSum : 0;
    const rec = rowSum > 0 ? tp / rowSum : 0;
    const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
    f1s[i] = f1;
    sumPrec += prec;
    sumRec += rec;
    sumF1 += f1;
    weightedF1Sum += f1 * rowSum;
  }

  return {
    model: modelName,
    testSamples: rows.length,
    accuracy: correct / n,
    precisionMacro: sumPrec / 4,
    recallMacro: sumRec / 4,
    f1Macro: sumF1 / 4,
    f1Weighted: weightedF1Sum / n,
  };
}

export function computePerClassF1(rows: PredictionRow[]): PerClassF1Row[] {
  const cmGru = buildConfusionMatrix(rows, true).matrix;
  const cmBert = buildConfusionMatrix(rows, false).matrix;

  const classF1 = (cm: number[][], i: number) => {
    const tp = cm[i][i];
    const rowSum = cm[i].reduce((a, b) => a + b, 0);
    const colSum = cm.reduce((a, row) => a + row[i], 0);
    const prec = colSum > 0 ? tp / colSum : 0;
    const rec = rowSum > 0 ? tp / rowSum : 0;
    return prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
  };

  return SENTIMENT_LABELS.map((kelas, i) => {
    const gru = classF1(cmGru, i);
    const bert = classF1(cmBert, i);
    const support = cmBert[i].reduce((a, b) => a + b, 0);
    return {
      kelas,
      support,
      bigruF1: Math.round(gru * 10000) / 10000,
      distilbertF1: Math.round(bert * 10000) / 10000,
      selisih: Math.round((bert - gru) * 10000) / 10000,
    };
  });
}

export function computeAgreement(rows: PredictionRow[]): AgreementStats {
  let bothCorrect = 0;
  let onlyGru = 0;
  let onlyBert = 0;
  let bothWrong = 0;
  let agree = 0;

  for (const r of rows) {
    const gruPred = r.gruPredLabel ?? r.predLabel;
    const gOk = gruPred === r.trueLabel;
    const bOk = r.predLabel === r.trueLabel;
    if (gruPred === r.predLabel) agree += 1;
    if (gOk && bOk) bothCorrect += 1;
    else if (gOk && !bOk) onlyGru += 1;
    else if (!gOk && bOk) onlyBert += 1;
    else bothWrong += 1;
  }

  return {
    agreementRate: rows.length > 0 ? agree / rows.length : 0,
    bothCorrect,
    onlyGru,
    onlyBert,
    bothWrong,
  };
}

export function getMisclassificationPairs(
  rows: PredictionRow[]
): Array<{ trueLabel: SentimentLabel; predLabel: SentimentLabel; count: number }> {
  const map = new Map<string, number>();
  for (const r of rows) {
    if (r.status === 'SALAH') {
      const k = `${r.trueLabel}__${r.predLabel}`;
      map.set(k, (map.get(k) ?? 0) + 1);
    }
  }
  return Array.from(map.entries())
    .map(([key, count]) => {
      const [trueLabel, predLabel] = key.split('__') as [SentimentLabel, SentimentLabel];
      return { trueLabel, predLabel, count };
    })
    .sort((a, b) => b.count - a.count);
}
