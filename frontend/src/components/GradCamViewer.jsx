import React, { useState } from 'react';
import { Loader2 } from 'lucide-react';

export default function GradCamViewer({ originalPreview, gradcamUrl }) {
  const [viewMode, setViewMode] = useState('side-by-side');

  if (!gradcamUrl && !originalPreview) return null;

  return (
    <div className="bg-white rounded-lg border border-[#d0d7de] p-5 flex flex-col gap-4 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-[#1f2328]">Grad-CAM Localization</h2>
          <p className="text-xs text-[#656d76] mt-0.5">
            Highlights cranial regions with the strongest gradient influence on the prediction
          </p>
        </div>

        {/* Clean Segmented Control */}
        <div className="inline-flex bg-[#f6f8fa] p-0.5 rounded-md border border-[#d0d7de] text-xs">
          <button
            onClick={() => setViewMode('side-by-side')}
            className={`px-3 py-1 rounded text-xs font-medium transition-colors ${
              viewMode === 'side-by-side'
                ? 'bg-white text-[#1f2328] shadow-sm border border-[#d0d7de]/60'
                : 'text-[#656d76] hover:text-[#1f2328]'
            }`}
          >
            Side-by-side
          </button>
          <button
            onClick={() => setViewMode('overlay')}
            className={`px-3 py-1 rounded text-xs font-medium transition-colors ${
              viewMode === 'overlay'
                ? 'bg-white text-[#1f2328] shadow-sm border border-[#d0d7de]/60'
                : 'text-[#656d76] hover:text-[#1f2328]'
            }`}
          >
            Overlay only
          </button>
        </div>
      </div>

      {viewMode === 'side-by-side' ? (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="flex flex-col gap-1.5">
            <span className="text-xs font-medium text-[#57606a]">Input CT slice</span>
            <div className="rounded-md overflow-hidden border border-[#d0d7de] bg-[#0d1117] p-2 flex items-center justify-center min-h-[260px]">
              <img src={originalPreview} alt="Input CT" className="max-h-64 object-contain" />
            </div>
          </div>

          <div className="flex flex-col gap-1.5">
            <span className="text-xs font-medium text-[#57606a]">Grad-CAM attention map</span>
            <div className="rounded-md overflow-hidden border border-[#d0d7de] bg-[#0d1117] p-2 flex items-center justify-center min-h-[260px]">
              {gradcamUrl ? (
                <img src={gradcamUrl} alt="Grad-CAM heatmap" className="max-h-64 object-contain" />
              ) : (
                <div className="flex items-center gap-2 text-xs text-[#8b949e]">
                  <Loader2 className="w-4 h-4 animate-spin" />
                  <span>Generating heatmap...</span>
                </div>
              )}
            </div>
          </div>
        </div>
      ) : (
        <div className="flex flex-col items-center gap-1.5">
          <div className="w-full max-w-md rounded-md overflow-hidden border border-[#d0d7de] bg-[#0d1117] p-2 flex items-center justify-center min-h-[280px]">
            {gradcamUrl ? (
              <img src={gradcamUrl} alt="Grad-CAM overlay" className="max-h-72 object-contain" />
            ) : (
              <div className="flex items-center gap-2 text-xs text-[#8b949e]">
                <Loader2 className="w-4 h-4 animate-spin" />
                <span>Generating heatmap...</span>
              </div>
            )}
          </div>
        </div>
      )}

      <p className="text-xs text-[#656d76] border-t border-[#e5e7eb] pt-3">
        Warm regions (red/yellow) mark pixels that contributed most strongly to the predicted class; cool blue regions carry minimal weight.
      </p>
    </div>
  );
}
