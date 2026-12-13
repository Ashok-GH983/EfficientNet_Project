import React from 'react';
import { BarChart3, CheckCircle2, AlertTriangle, Loader2 } from 'lucide-react';

const CLASS_DESCRIPTIONS = {
  epidural: 'Arterial extra-axial collection between the dura mater and inner skull table.',
  intraparenchymal: 'Acute bleeding situated within brain parenchymal tissue.',
  intraventricular: 'Blood accumulation inside the cerebral ventricular chambers.',
  normal: 'No acute intracranial hemorrhage or midline shift detected.',
  subarachnoid: 'Blood distributed along cortical sulci and basal cisterns.',
  subdural: 'Venous extra-axial collection between the dura and arachnoid layers.',
};

export default function PredictionResult({ result, isAnalyzing }) {
  if (isAnalyzing) {
    return (
      <div className="bg-white rounded-lg border border-[#d0d7de] p-8 flex flex-col items-center justify-center min-h-[420px] gap-3 shadow-sm">
        <Loader2 className="w-6 h-6 text-[#2563eb] animate-spin" />
        <div className="text-center">
          <p className="text-sm font-medium text-[#1f2328]">Running classification</p>
          <p className="text-xs text-[#656d76] mt-0.5">
            Evaluating slice with EfficientNet-B3 + CBAM and generating Grad-CAM
          </p>
        </div>
      </div>
    );
  }

  if (!result) {
    return (
      <div className="bg-white rounded-lg border border-[#d0d7de] p-8 flex flex-col items-center justify-center min-h-[420px] text-center shadow-sm">
        <div className="w-10 h-10 rounded-full bg-[#eff6ff] border border-[#bfdbfe] flex items-center justify-center text-[#2563eb] mb-3">
          <BarChart3 className="w-4 h-4" />
        </div>
        <h3 className="text-sm font-medium text-[#1f2328]">No scan analyzed yet</h3>
        <p className="text-xs text-[#656d76] max-w-xs mt-1">
          Upload an axial CT image or pick one of the six sample scans on the left to view class probabilities.
        </p>
      </div>
    );
  }

  const { predicted_class, confidence, class_probabilities, execution_time_ms, model_type } = result;
  const isHemorrhage = predicted_class.toLowerCase() !== 'normal';
  const confidencePct = (confidence * 100).toFixed(1);

  let certaintyLabel = 'High certainty';
  let certaintyStyle = 'bg-[#dafbe1] text-[#1a7f37]';
  if (confidence < 0.50) {
    certaintyLabel = 'Borderline / low certainty';
    certaintyStyle = 'bg-[#fff8c5] text-[#9a6700]';
  } else if (confidence < 0.75) {
    certaintyLabel = 'Moderate certainty';
    certaintyStyle = 'bg-[#ddf4ff] text-[#0969da]';
  }

  const sortedProbabilities = Object.entries(class_probabilities || {}).sort((a, b) => b[1] - a[1]);

  return (
    <div className="bg-white rounded-lg border border-[#d0d7de] p-5 flex flex-col gap-5 shadow-sm">
      {/* Summary Result Box */}
      <div
        className={`p-4 rounded-md border flex flex-col sm:flex-row sm:items-center justify-between gap-4 ${
          isHemorrhage
            ? 'bg-[#fef2f2]/60 border-[#fecaca]'
            : 'bg-[#f0fdf4]/70 border-[#bbf7d0]'
        }`}
      >
        <div className="flex items-start gap-3">
          <div
            className={`w-9 h-9 rounded-md flex items-center justify-center flex-shrink-0 ${
              isHemorrhage ? 'bg-[#ffebe9] text-[#cf222e]' : 'bg-[#dafbe1] text-[#1a7f37]'
            }`}
          >
            {isHemorrhage ? <AlertTriangle className="w-4 h-4" /> : <CheckCircle2 className="w-4 h-4" />}
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <span
                className={`text-[11px] font-semibold px-2 py-0.5 rounded-full ${
                  isHemorrhage ? 'bg-[#ffebe9] text-[#cf222e]' : 'bg-[#dafbe1] text-[#1a7f37]'
                }`}
              >
                {isHemorrhage ? 'Hemorrhage detected' : 'Normal'}
              </span>
              <span className={`text-[11px] font-medium px-2 py-0.5 rounded-full ${certaintyStyle}`}>
                {certaintyLabel}
              </span>
            </div>
            <h3 className="text-lg font-semibold text-[#1f2328] capitalize mt-1.5">
              {predicted_class} {isHemorrhage ? 'Hemorrhage' : 'Scan'}
            </h3>
            <p className="text-xs text-[#57606a] mt-0.5 max-w-md">
              {CLASS_DESCRIPTIONS[predicted_class] || 'Classification result.'}
            </p>
          </div>
        </div>

        <div className="sm:text-right border-t sm:border-t-0 sm:border-l border-[#d0d7de] pt-3 sm:pt-0 sm:pl-5 flex-shrink-0">
          <span className="block text-[11px] text-[#656d76] font-medium">Confidence</span>
          <span className="text-2xl font-semibold text-[#1f2328] tabular-nums">
            {confidencePct}%
          </span>
        </div>
      </div>

      {/* Probability Bars */}
      <div>
        <div className="flex items-center justify-between mb-3">
          <h4 className="text-xs font-semibold text-[#1f2328]">Class probabilities</h4>
          <span className="text-[11px] text-[#656d76]">Softmax output</span>
        </div>

        <div className="space-y-2.5">
          {sortedProbabilities.map(([cName, prob]) => {
            const pct = (prob * 100).toFixed(1);
            const isTop = cName === predicted_class;
            const isNorm = cName.toLowerCase() === 'normal';

            return (
              <div key={cName} className="flex flex-col gap-1 text-xs">
                <div className="flex justify-between items-center">
                  <span className={`capitalize ${isTop ? 'font-semibold text-[#1f2328]' : 'text-[#57606a]'}`}>
                    {cName} {cName !== 'normal' ? 'Hemorrhage' : ''}
                  </span>
                  <span className={`font-mono tabular-nums ${isTop ? 'font-semibold text-[#1f2328]' : 'text-[#656d76]'}`}>
                    {pct}%
                  </span>
                </div>
                <div className="w-full h-2 rounded-full bg-[#f1f5f9] overflow-hidden">
                  <div
                    style={{ width: `${Math.max(1, parseFloat(pct))}%` }}
                    className={`h-full rounded-full transition-all duration-300 ${
                      isTop
                        ? isNorm
                          ? 'bg-[#16a34a]'
                          : 'bg-[#dc2626]'
                        : 'bg-[#93c5fd]'
                    }`}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Quiet Metadata Footer */}
      <div className="pt-3 border-t border-[#e5e7eb] flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#656d76]">
        <span>Inference time: <strong className="text-[#1f2328] font-medium tabular-nums">{execution_time_ms} ms</strong></span>
        <span>Model: <strong className="text-[#1f2328] font-medium">{model_type}</strong> · TTA enabled</span>
      </div>
    </div>
  );
}
