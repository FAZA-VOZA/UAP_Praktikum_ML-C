export type SentimentLabel = 'negative' | 'neutral' | 'positive' | 'others';

export const SENTIMENT_LABELS: SentimentLabel[] = [
  'negative',
  'neutral',
  'positive',
  'others',
];

export const LABEL_DISPLAY: Record<SentimentLabel, string> = {
  negative: 'Negatif',
  neutral: 'Netral',
  positive: 'Positif',
  others: 'Others',
};

export const LABEL_COLORS: Record<SentimentLabel, string> = {
  negative: '#e76f51',
  neutral: '#6d5ce7',
  positive: '#2d6a4f',
  others: '#e07a5f',
};

export const LABEL_TEXT_COLORS: Record<SentimentLabel, string> = {
  negative: '#c2412c',
  neutral: '#6d5ce7',
  positive: '#2d6a4f',
  others: '#b85c42',
};

export const LABEL_SOFT_BG: Record<SentimentLabel, string> = {
  negative: '#fdeee9',
  neutral: '#eae4ff',
  positive: '#e4f6e8',
  others: '#fff0e5',
};

export interface RawReviewRow {
  rawText: string;
  explicitLabel?: SentimentLabel;
  sourceFile?: string;
}

export interface ProcessedReviewRow {
  id: number;
  rawText: string;
  normText: string;
  label: SentimentLabel;
  labelId: number;
  ruleScore: number;
  sourceFile: string;
  isManualOverride?: boolean;
}

export interface ConflictSummary {
  rawCount: number;
  filteredShortCount: number;
  conflictGroups: number;
  beforeDedup: number;
  afterDedup: number;
  duplicatesRemoved: number;
  rows: ProcessedReviewRow[];
  auditSample: ProcessedReviewRow[];
  classCounts: Record<SentimentLabel, number>;
}

export interface OversampleConfig {
  enableMinorityOversample: boolean;
  minorityTargetRatio: number;
  maxPerOriginal: number;
  weightPower: number;
  weightClipMax: number;
}

export interface SplitComputation {
  trainOrigCount: number;
  trainBalancedCount: number;
  syntheticAdded: number;
  valCount: number;
  testCount: number;
  trainOrigCounts: Record<SentimentLabel, number>;
  trainBalancedCounts: Record<SentimentLabel, number>;
  valCounts: Record<SentimentLabel, number>;
  testCounts: Record<SentimentLabel, number>;
  syntheticByClass: Record<SentimentLabel, number>;
  dampedWeights: Record<SentimentLabel, number>;
  rawWeights: Record<SentimentLabel, number>;
}

export interface ModelMetricsRow {
  model: string;
  testSamples: number;
  accuracy: number;
  precisionMacro: number;
  recallMacro: number;
  f1Macro: number;
  f1Weighted: number;
}

export interface PerClassF1Row {
  kelas: SentimentLabel;
  support: number;
  bigruF1: number;
  distilbertF1: number;
  selisih: number;
}

export interface AgreementStats {
  agreementRate: number;
  bothCorrect: number;
  onlyGru: number;
  onlyBert: number;
  bothWrong: number;
}

export interface EpochMetric {
  epoch: number;
  trainLoss?: number;
  valLoss: number;
  trainAcc?: number;
  valAcc: number;
  valF1?: number;
}

export interface PredictionRow {
  id: number;
  rawReview: string;
  normReview: string;
  trueLabel: SentimentLabel;
  predLabel: SentimentLabel;
  gruPredLabel?: SentimentLabel;
  confidence: number;
  unweightedLoss: number;
  status: 'BENAR' | 'SALAH';
  probs?: Record<SentimentLabel, number>;
}

export interface ConfusionMatrixData {
  labels: SentimentLabel[];
  matrix: number[][];
}

export interface InferenceConfig {
  negThreshold: number;
  labels: SentimentLabel[];
  numClasses: number;
  maxLenBert: number;
}

export interface TokenImpact {
  token: string;
  impact: number;
  direction: 'mendukung' | 'melemahkan' | 'netral';
}

export interface LivePredictionResult {
  input: string;
  cleaned: string;
  prediction: SentimentLabel;
  rawPrediction: SentimentLabel;
  thresholdTriggered: boolean;
  confidence: number;
  ruleScore: number;
  posScore: number;
  negScore: number;
  isOutOfDomain: boolean;
  matchedTerms: { term: string; score: number; type: 'pos' | 'neg' | 'domain' | 'others' }[];
  probs: Record<SentimentLabel, number>;
  impacts: TokenImpact[];
}

export interface ImportedFlags {
  rawDataset: string | null;
  testPredictions: string | null;
  modelComparison: string | null;
  f1PerClass: string | null;
  agreement: string | null;
  inferenceConfig: string | null;
}

export type ViewId =
  | 'overview'
  | 'dataset'
  | 'errors'
  | 'predict'
  | 'artifacts';
