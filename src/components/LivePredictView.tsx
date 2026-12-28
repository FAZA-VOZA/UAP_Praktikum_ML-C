import React, { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  LABEL_COLORS,
  LABEL_DISPLAY,
  LABEL_SOFT_BG,
  LABEL_TEXT_COLORS,
  SENTIMENT_LABELS,
} from '../types';
import { predictReviewLive } from '../lib/nlpPipeline';
import { SAMPLE_QUICK_REVIEWS } from '../lib/sampleData';

interface LivePredictViewProps {
  tau: number;
  onChangeTau: (val: number) => void;
}

export const LivePredictView: React.FC<LivePredictViewProps> = ({
  tau,
  onChangeTau,
}) => {
  const [inputText, setInputText] = useState(
    SAMPLE_QUICK_REVIEWS[0].text
  );

  const result = useMemo(() => predictReviewLive(inputText, tau), [inputText, tau]);

  const occlusionChartData = useMemo(
    () =>
      result.impacts.map((it) => ({
        token: it.token,
        impact: it.impact,
        fill: it.impact >= 0 ? '#c8f159' : '#e76f51',
        stroke: it.impact >= 0 ? '#a7d136' : '#c2412c',
      })),
    [result.impacts]
  );

  return (
    <div className="space-y-6">
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* Input Column */}
        <div className="lg:col-span-7 eduplex-card p-6 flex flex-col justify-between space-y-5">
          <div>
            <div className="flex items-center justify-between gap-3 mb-2">
              <label htmlFor="review-input" className="text-base font-semibold text-ink">
                Tulis atau Pilih Ulasan
              </label>
              <button
                type="button"
                onClick={() => setInputText('')}
                className="px-3 py-1 rounded-full bg-surface-subtle text-xs font-medium text-ink-muted hover:text-ink hover:bg-line transition-colors"
              >
                Kosongkan
              </button>
            </div>
            <textarea
              id="review-input"
              rows={3}
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              placeholder="Contoh: Pupuk cairnya bgs bgt, pengiriman cpt..."
              className="w-full rounded-2xl border border-line bg-canvas px-4 py-3 text-sm text-ink placeholder:text-ink-subtle focus:outline-none focus:ring-2 focus:ring-accent focus:bg-surface transition-colors resize-y"
            />

            <div className="mt-5">
              <div className="text-xs font-medium text-ink-muted mb-2.5">
                Coba contoh dari 4 kelas:
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                {SAMPLE_QUICK_REVIEWS.map((sample) => {
                  const isActive = inputText.trim() === sample.text.trim();
                  return (
                    <button
                      key={sample.label}
                      type="button"
                      onClick={() => setInputText(sample.text)}
                      style={{
                        backgroundColor: isActive ? LABEL_SOFT_BG[sample.label] : '#ffffff',
                        borderColor: isActive ? LABEL_COLORS[sample.label] : '#eceef2',
                      }}
                      className="text-left px-3.5 py-3 rounded-2xl border transition-all hover:opacity-95"
                    >
                      <div
                        className="text-xs font-bold mb-1"
                        style={{ color: LABEL_TEXT_COLORS[sample.label] }}
                      >
                        {LABEL_DISPLAY[sample.label]}
                      </div>
                      <p className="text-xs text-ink leading-snug">
                        {sample.text}
                      </p>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          <div className="pt-4 border-t border-line space-y-3">
            <div>
              <div className="text-xs font-medium text-ink-subtle mb-1">
                Teks setelah dirapikan otomatis
              </div>
              <div className="font-mono text-xs bg-canvas border border-line rounded-lg px-3.5 py-2.5 text-ink min-h-[36px]">
                {result.cleaned || '—'}
              </div>
            </div>

            <div className="flex flex-col sm:flex-row sm:items-center gap-3 pt-1">
              <span className="text-xs font-medium text-ink-muted whitespace-nowrap">
                Batas sensitivitas Negatif (τ):
              </span>
              <input
                type="range"
                min={0.25}
                max={0.85}
                step={0.025}
                value={tau}
                onChange={(e) => onChangeTau(Number(e.target.value))}
                className="flex-1 studio-slider"
                aria-label="Threshold kelas negatif"
              />
              <span className="inline-flex items-center justify-center px-2.5 py-0.5 rounded-full bg-accent text-accent-ink font-mono text-xs font-bold tabular-nums w-12">
                {tau.toFixed(2)}
              </span>
            </div>
          </div>
        </div>

        {/* Result Column */}
        <div className="lg:col-span-5 eduplex-card p-6 flex flex-col justify-between space-y-5">
          <div>
            <div
              className="rounded-2xl p-5 mb-5"
              style={{ backgroundColor: LABEL_SOFT_BG[result.prediction] }}
            >
              <div className="text-xs font-medium text-ink-muted">Hasil Prediksi</div>
              <div className="mt-1.5 flex items-baseline justify-between gap-3">
                <span
                  className="font-display text-3xl font-bold tracking-tight"
                  style={{ color: LABEL_TEXT_COLORS[result.prediction] }}
                >
                  {LABEL_DISPLAY[result.prediction]}
                </span>
                <span
                  className="font-mono text-xl font-bold tabular-nums"
                  style={{ color: LABEL_TEXT_COLORS[result.prediction] }}
                >
                  {(result.confidence * 100).toFixed(1)}%
                </span>
              </div>
              <div className="mt-2 text-xs text-ink-muted tabular-nums">
                Skor: <span className="font-mono text-ink font-medium">{result.ruleScore.toFixed(2)}</span>
                {' · '}Positif: <span className="font-mono text-mint-ink font-semibold">{result.posScore.toFixed(1)}</span>
                {' · '}Negatif: <span className="font-mono text-coral-ink font-semibold">{result.negScore.toFixed(1)}</span>
              </div>
              {result.thresholdTriggered && (
                <p className="mt-2 text-xs font-semibold text-coral-ink">
                  Dialihkan ke Negatif karena melewati batas τ = {tau.toFixed(2)}.
                </p>
              )}
              {result.isOutOfDomain && (
                <p className="mt-2 text-xs font-semibold text-peach-ink">
                  Di luar topik ulasan produk sarana farm (kelas Others).
                </p>
              )}
            </div>

            <div className="space-y-3">
              {SENTIMENT_LABELS.map((lbl) => {
                const prob = result.probs[lbl];
                const isNegCutoff = lbl === 'negative';
                return (
                  <div key={lbl}>
                    <div className="flex justify-between text-xs mb-1 tabular-nums">
                      <span className="font-semibold" style={{ color: LABEL_TEXT_COLORS[lbl] }}>
                        {LABEL_DISPLAY[lbl]}
                      </span>
                      <span className="font-mono text-ink font-medium">
                        {(prob * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="relative h-2.5 w-full bg-surface-subtle rounded-full overflow-hidden">
                      <div
                        style={{
                          width: `${Math.max(2, prob * 100)}%`,
                          backgroundColor: LABEL_COLORS[lbl],
                        }}
                        className="h-full rounded-full transition-all duration-150"
                      />
                      {isNegCutoff && (
                        <div
                          style={{ left: `${tau * 100}%` }}
                          className="absolute inset-y-0 w-0.5 bg-ink/60"
                          title={`Batas negatif τ = ${tau.toFixed(2)}`}
                        />
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="pt-4 border-t border-line">
            <div className="text-xs font-medium text-ink-subtle mb-2">Kata Kunci Terdeteksi</div>
            {result.matchedTerms.length > 0 ? (
              <div className="flex flex-wrap gap-x-3 gap-y-1.5 text-xs">
                {result.matchedTerms.map((m) => (
                  <span key={`${m.type}-${m.term}`} className="font-mono">
                    <span
                      className={
                        m.type === 'pos'
                          ? 'text-mint-ink font-semibold'
                          : m.type === 'neg'
                            ? 'text-coral-ink font-semibold'
                            : m.type === 'others'
                              ? 'text-peach-ink font-semibold'
                              : 'text-lavender-ink font-medium'
                      }
                    >
                      {m.term}
                    </span>
                    <span className="text-ink-subtle ml-1">
                      {m.type === 'pos'
                        ? `+${m.score}`
                        : m.type === 'neg'
                          ? `${m.score}`
                          : m.type === 'domain'
                            ? '(produk)'
                            : '(luar)'}
                    </span>
                  </span>
                ))}
              </div>
            ) : (
              <p className="text-xs text-ink-subtle">Tidak ada kata kunci khusus yang cocok.</p>
            )}
          </div>
        </div>
      </section>

      {/* Token Occlusion XAI Chart */}
      <section className="eduplex-card p-6">
        <div className="mb-4">
          <h2 className="text-base font-semibold text-ink">
            Kata yang Paling Berpengaruh
          </h2>
          <p className="text-xs text-ink-muted mt-0.5">
            Lime = mendukung hasil <span className="font-semibold text-ink">{LABEL_DISPLAY[result.prediction]}</span> · Coral = mengurangi keyakinan prediksi.
          </p>
        </div>

        {occlusionChartData.length > 0 ? (
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={occlusionChartData}
                layout="vertical"
                margin={{ top: 4, right: 24, left: 24, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#eceef2" horizontal={false} />
                <XAxis
                  type="number"
                  tick={{ fontSize: 11, fill: '#9ca3af' }}
                  axisLine={{ stroke: '#eceef2' }}
                />
                <YAxis
                  type="category"
                  dataKey="token"
                  width={110}
                  tick={{ fontSize: 12, fill: '#161722', fontFamily: 'IBM Plex Mono' }}
                  axisLine={false}
                  tickLine={false}
                />
                <ReferenceLine x={0} stroke="#6b7280" />
                <Tooltip
                  formatter={(value: unknown) => [Number(value).toFixed(4), 'Pengaruh']}
                  cursor={{ fill: '#f3f4f8' }}
                  contentStyle={{ borderRadius: '14px', border: '1px solid #28293b', backgroundColor: '#161722', color: '#ffffff', fontSize: '12px' }}
                />
                <Bar dataKey="impact" radius={[0, 8, 8, 0]} maxBarSize={22}>
                  {occlusionChartData.map((entry) => (
                    <Cell key={entry.token} fill={entry.fill} stroke={entry.stroke} strokeWidth={1} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <div className="py-10 text-center text-sm text-ink-muted">
            Ketik minimal dua kata untuk melihat pengaruh tiap kata.
          </div>
        )}
      </section>
    </div>
  );
};
