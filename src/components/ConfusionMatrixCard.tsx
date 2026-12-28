import React from 'react';
import { ConfusionMatrixData, LABEL_DISPLAY, SentimentLabel } from '../types';

interface ConfusionMatrixCardProps {
  title: string;
  subtitle: string;
  data: ConfusionMatrixData;
  accent: 'gru' | 'bert';
  missingNotice?: string;
  onCellClick?: (trueLabel: SentimentLabel, predLabel: SentimentLabel) => void;
}

export const ConfusionMatrixCard: React.FC<ConfusionMatrixCardProps> = ({
  title,
  subtitle,
  data,
  accent,
  missingNotice,
  onCellClick,
}) => {
  const maxVal = Math.max(
    1,
    ...data.matrix.flatMap((row) => row.map((v) => v))
  );

  const cellBg = (val: number, isDiag: boolean): string => {
    if (val === 0) return '#f6f7fa';
    const ratio = Math.min(1, val / maxVal);
    if (isDiag) {
      if (accent === 'bert') {
        const alpha = 0.22 + ratio * 0.78;
        return `rgba(200, 241, 89, ${alpha.toFixed(2)})`;
      }
      const alpha = 0.12 + ratio * 0.82;
      return `rgba(22, 23, 34, ${alpha.toFixed(2)})`;
    }
    const alpha = 0.1 + ratio * 0.55;
    return `rgba(231, 111, 81, ${alpha.toFixed(2)})`;
  };

  const cellText = (val: number, isDiag: boolean): string => {
    if (val === 0) return 'text-ink-subtle';
    const ratio = val / maxVal;
    if (isDiag && accent === 'gru' && ratio >= 0.45) return 'text-white font-semibold';
    if (!isDiag && ratio >= 0.65) return 'text-white font-semibold';
    return 'text-ink font-semibold';
  };

  return (
    <div className="eduplex-card p-6">
      <div className="mb-4">
        <h3 className="text-base font-semibold text-ink">{title}</h3>
        <p className="text-xs text-ink-muted mt-0.5">{subtitle}</p>
      </div>

      {missingNotice ? (
        <div className="rounded-2xl bg-canvas border border-line px-5 py-10 text-center">
          <p className="text-xs text-ink-muted leading-relaxed max-w-sm mx-auto">
            {missingNotice}
          </p>
        </div>
      ) : (
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-xs">
          <thead>
            <tr>
              <th className="py-2 pr-2 text-left font-medium text-ink-subtle">
                Aktual \ Pred
              </th>
              {data.labels.map((lbl) => (
                <th
                  key={lbl}
                  className="py-2 px-1.5 text-center font-medium text-ink-muted whitespace-nowrap"
                >
                  {LABEL_DISPLAY[lbl]}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.labels.map((rowLbl, rIdx) => {
              const rowTotal = data.matrix[rIdx].reduce((a, b) => a + b, 0);
              return (
                <tr key={rowLbl}>
                  <th className="py-2 pr-2 text-left font-medium text-ink whitespace-nowrap">
                    {LABEL_DISPLAY[rowLbl]}
                  </th>
                  {data.labels.map((colLbl, cIdx) => {
                    const val = data.matrix[rIdx][cIdx];
                    const isDiag = rIdx === cIdx;
                    const pct = rowTotal > 0 ? Math.round((val / rowTotal) * 100) : 0;
                    const isDarkCell =
                      val > 0 &&
                      ((isDiag && accent === 'gru' && val / maxVal >= 0.45) ||
                        (!isDiag && val / maxVal >= 0.65));
                    return (
                      <td key={colLbl} className="p-1">
                        <button
                          type="button"
                          onClick={() => onCellClick?.(rowLbl, colLbl)}
                          disabled={!onCellClick || val === 0}
                          style={{ backgroundColor: cellBg(val, isDiag) }}
                          className={`w-full min-h-[50px] rounded-xl flex flex-col items-center justify-center tabular-nums transition-transform duration-150 ${cellText(
                            val,
                            isDiag
                          )} ${
                            onCellClick && val > 0
                              ? 'cursor-pointer hover:scale-[1.03]'
                              : 'cursor-default'
                          }`}
                          title={`Aktual: ${LABEL_DISPLAY[rowLbl]} · Prediksi: ${LABEL_DISPLAY[colLbl]} (${val} sampel, ${pct}%)`}
                        >
                          <span className="font-mono text-sm leading-tight">
                            {val}
                          </span>
                          <span
                            className={`text-[10px] leading-tight mt-0.5 ${
                              isDarkCell ? 'text-white/80' : 'text-ink-muted'
                            }`}
                          >
                            {pct}%
                          </span>
                        </button>
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      )}
    </div>
  );
};
