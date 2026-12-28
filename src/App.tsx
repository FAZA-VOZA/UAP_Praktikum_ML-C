import { useMemo, useState } from 'react';
import { Menu, Upload } from 'lucide-react';
import {
  AgreementStats,
  ImportedFlags,
  InferenceConfig,
  ModelMetricsRow,
  OversampleConfig,
  PerClassF1Row,
  PredictionRow,
  RawReviewRow,
  SentimentLabel,
  ViewId,
} from './types';
import {
  buildConfusionMatrix,
  computeAgreement,
  computeMetricsFromPredictions,
  computePerClassF1,
  computeStratifiedSplitAndWeights,
  processRawDataset,
  recalibratePredictions,
} from './lib/nlpPipeline';
import {
  SAMPLE_BERT_HISTORY,
  SAMPLE_BIGRU_HISTORY,
  SAMPLE_RAW_DATASET,
  SAMPLE_TEST_PREDICTIONS,
} from './lib/sampleData';
import { Sidebar } from './components/Sidebar';
import { OverviewView } from './components/OverviewView';
import { DatasetSplitView } from './components/DatasetSplitView';
import { ErrorAnalysisView } from './components/ErrorAnalysisView';
import { LivePredictView } from './components/LivePredictView';
import { ImportArtifactsView } from './components/ImportArtifactsView';

const DEFAULT_OVERSAMPLE: OversampleConfig = {
  enableMinorityOversample: true,
  minorityTargetRatio: 0.5,
  maxPerOriginal: 3,
  weightPower: 0.5,
  weightClipMax: 4.0,
};

const VIEW_TITLES: Record<ViewId, string> = {
  overview: 'Ringkasan',
  dataset: 'Distribusi Data',
  errors: 'Analisis Error',
  predict: 'Coba Prediksi',
  artifacts: 'Impor Data',
};

const VIEW_SUBTITLES: Record<ViewId, string> = {
  overview: 'Analisis sentimen ulasan produk sarana farm menggunakan GRU dan DistilBERT.',
  dataset: 'Sebaran 4 kelas ulasan sarana farm, pembagian data, dan simulasi penyeimbangan.',
  errors: 'Telusuri ulasan produk sarana farm yang salah ditebak dan atur sensitivitas negatif.',
  predict: 'Uji kalimat ulasan produk sarana farm baru dan lihat kata yang paling memengaruhi hasil.',
  artifacts: 'Unggah dataset CSV/Excel produk sarana farm atau hasil evaluasi dari Google Colab.',
};

export default function App() {
  const [activeView, setActiveView] = useState<ViewId>('overview');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  // Dataset & artifacts state
  const [rawDataset, setRawDataset] = useState<RawReviewRow[]>(SAMPLE_RAW_DATASET);
  const [manualOverrides, setManualOverrides] = useState<Record<string, SentimentLabel>>({});
  const [basePredictions, setBasePredictions] = useState<PredictionRow[]>(SAMPLE_TEST_PREDICTIONS);
  const [importedComparison, setImportedComparison] = useState<ModelMetricsRow[] | null>(null);
  const [importedPerClassF1, setImportedPerClassF1] = useState<PerClassF1Row[] | null>(null);
  const [importedAgreement, setImportedAgreement] = useState<AgreementStats | null>(null);

  const [imported, setImported] = useState<ImportedFlags>({
    rawDataset: null,
    testPredictions: null,
    modelComparison: null,
    f1PerClass: null,
    agreement: null,
    inferenceConfig: null,
  });

  // Interactive modeling controls
  const [tau, setTau] = useState<number>(0.5);
  const [oversampleConfig, setOversampleConfig] = useState<OversampleConfig>(DEFAULT_OVERSAMPLE);

  // Preset cross-filter when clicking a cell on the Confusion Matrix
  const [errorPreset, setErrorPreset] = useState<{
    trueLabel: 'all' | SentimentLabel;
    predLabel: 'all' | SentimentLabel;
    nonce: number;
  }>({ trueLabel: 'all', predLabel: 'all', nonce: 0 });

  // Live pipeline computations
  const datasetSummary = useMemo(
    () => processRawDataset(rawDataset, manualOverrides),
    [rawDataset, manualOverrides]
  );

  const splitStats = useMemo(
    () => computeStratifiedSplitAndWeights(datasetSummary.classCounts, oversampleConfig),
    [datasetSummary.classCounts, oversampleConfig]
  );

  const hasProbabilities = useMemo(
    () => basePredictions.some((r) => Boolean(r.probs)),
    [basePredictions]
  );

  const calibratedPredictions = useMemo(
    () => (hasProbabilities ? recalibratePredictions(basePredictions, tau) : basePredictions),
    [basePredictions, hasProbabilities, tau]
  );

  const gruMatrix = useMemo(
    () => buildConfusionMatrix(calibratedPredictions, true),
    [calibratedPredictions]
  );
  const bertMatrix = useMemo(
    () => buildConfusionMatrix(calibratedPredictions, false),
    [calibratedPredictions]
  );

  const metricsRows = useMemo(() => {
    if (importedComparison && importedComparison.length > 0) return importedComparison;
    return [
      computeMetricsFromPredictions(calibratedPredictions, 'BiGRU', true),
      computeMetricsFromPredictions(calibratedPredictions, 'DistilBERT', false),
    ];
  }, [importedComparison, calibratedPredictions]);

  const perClassF1 = useMemo(() => {
    if (importedPerClassF1 && importedPerClassF1.length > 0) return importedPerClassF1;
    return computePerClassF1(calibratedPredictions);
  }, [importedPerClassF1, calibratedPredictions]);

  const agreementStats = useMemo(() => {
    if (importedAgreement) return importedAgreement;
    return computeAgreement(calibratedPredictions);
  }, [importedAgreement, calibratedPredictions]);

  const handleInspectConfusionCell = (trueLabel: SentimentLabel, predLabel: SentimentLabel) => {
    setErrorPreset((prev) => ({ trueLabel, predLabel, nonce: prev.nonce + 1 }));
    setActiveView('errors');
  };

  const handleResetAll = () => {
    setRawDataset(SAMPLE_RAW_DATASET);
    setManualOverrides({});
    setBasePredictions(SAMPLE_TEST_PREDICTIONS);
    setImportedComparison(null);
    setImportedPerClassF1(null);
    setImportedAgreement(null);
    setTau(0.5);
    setOversampleConfig(DEFAULT_OVERSAMPLE);
    setImported({
      rawDataset: null,
      testPredictions: null,
      modelComparison: null,
      f1PerClass: null,
      agreement: null,
      inferenceConfig: null,
    });
  };

  const isSampleMetrics = !imported.modelComparison && !imported.testPredictions;

  return (
    <div className="min-h-screen bg-canvas text-ink">
      <Sidebar
        activeView={activeView}
        onSelectView={setActiveView}
        imported={imported}
        isOpenMobile={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />

      <div className="lg:pl-60 flex flex-col min-h-screen">
        {/* Clean Minimalist Top Bar */}
        <header className="sticky top-0 z-10 h-16 bg-surface/90 backdrop-blur-md border-b border-line px-4 sm:px-6 lg:px-8 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Buka navigasi"
              className="lg:hidden inline-flex h-9 w-9 items-center justify-center rounded-full text-ink-muted hover:bg-surface-subtle hover:text-ink shrink-0"
            >
              <Menu className="h-4.5 w-4.5" />
            </button>
            <div className="min-w-0">
              <h1 className="text-base font-bold text-ink truncate leading-tight">
                {VIEW_TITLES[activeView]}
              </h1>
              <p className="hidden sm:block text-xs text-ink-muted truncate">
                {VIEW_SUBTITLES[activeView]}
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={() => setActiveView('artifacts')}
            className="inline-flex items-center gap-1.5 px-5 py-2 rounded-full bg-accent hover:bg-accent-hover text-accent-ink text-xs font-bold transition-colors whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ink/30"
          >
            <Upload className="h-3.5 w-3.5" />
            Impor Data
          </button>
        </header>

        <main className="flex-1 w-full max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
          {activeView === 'overview' && (
            <OverviewView
              metrics={metricsRows}
              perClassF1={perClassF1}
              agreement={agreementStats}
              gruHistory={SAMPLE_BIGRU_HISTORY}
              bertHistory={SAMPLE_BERT_HISTORY}
              gruMatrix={gruMatrix}
              bertMatrix={bertMatrix}
              tau={tau}
              isSampleMetrics={isSampleMetrics}
              predictionSourceFile={imported.testPredictions}
              predictionCount={calibratedPredictions.length}
              hasGruPreds={calibratedPredictions.some((r) => Boolean(r.gruPredLabel))}
              hasCustomRawDataset={Boolean(imported.rawDataset)}
              onInspectConfusionCell={handleInspectConfusionCell}
              onNavigateArtifacts={() => setActiveView('artifacts')}
            />
          )}

          {activeView === 'dataset' && (
            <DatasetSplitView
              summary={datasetSummary}
              oversampleConfig={oversampleConfig}
              splitStats={splitStats}
              onChangeOversample={setOversampleConfig}
              onResetOversample={() => setOversampleConfig(DEFAULT_OVERSAMPLE)}
              isSampleDataset={!imported.rawDataset}
              sourceFileName={imported.rawDataset}
            />
          )}

          {activeView === 'errors' && (
            <ErrorAnalysisView
              key={errorPreset.nonce}
              predictions={calibratedPredictions}
              tau={tau}
              hasProbabilities={hasProbabilities}
              onChangeTau={setTau}
              initialTrueFilter={errorPreset.trueLabel}
              initialPredFilter={errorPreset.predLabel}
              onClearPresetFilter={() =>
                setErrorPreset((p) => ({ ...p, trueLabel: 'all', predLabel: 'all' }))
              }
            />
          )}

          {activeView === 'predict' && (
            <LivePredictView tau={tau} onChangeTau={setTau} />
          )}

          {activeView === 'artifacts' && (
            <ImportArtifactsView
              hasCustomRawDataset={Boolean(imported.rawDataset)}
              onNavigateDataset={() => setActiveView('dataset')}
              onImportRawDataset={(rows, fileName, append) => {
                if (append && imported.rawDataset) {
                  setRawDataset((prev) => [...prev, ...rows]);
                  setImported((prev) => ({
                    ...prev,
                    rawDataset: `${prev.rawDataset} + ${fileName}`,
                  }));
                } else {
                  setRawDataset(rows);
                  setImported((prev) => ({ ...prev, rawDataset: fileName }));
                }
              }}
              onImportOverrides={(overrides, fileName) => {
                setManualOverrides(overrides);
                setImported((prev) => ({ ...prev, rawDataset: prev.rawDataset ?? fileName }));
              }}
              onImportTestPredictions={(rows, fileName) => {
                setBasePredictions(rows);
                setImported((prev) => ({ ...prev, testPredictions: fileName }));
              }}
              onImportModelComparison={(rows, fileName) => {
                setImportedComparison(rows);
                setImported((prev) => ({ ...prev, modelComparison: fileName }));
              }}
              onImportF1PerClass={(rows, fileName) => {
                setImportedPerClassF1(rows);
                setImported((prev) => ({ ...prev, f1PerClass: fileName }));
              }}
              onImportAgreement={(stats, fileName) => {
                setImportedAgreement(stats);
                setImported((prev) => ({ ...prev, agreement: fileName }));
              }}
              onImportInferenceConfig={(cfg: InferenceConfig, fileName: string) => {
                setTau(cfg.negThreshold);
                setImported((prev) => ({ ...prev, inferenceConfig: fileName }));
              }}
              onResetAll={handleResetAll}
            />
          )}
        </main>
      </div>
    </div>
  );
}
