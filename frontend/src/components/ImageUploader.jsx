import React, { useState, useRef } from 'react';
import { Upload, CheckCircle2, AlertCircle } from 'lucide-react';

const SAMPLE_PRESETS = [
  { name: 'Normal Brain CT', path: '/samples/sample_normal.png', filename: 'sample_normal.png', label: 'Normal', code: 'Baseline' },
  { name: 'Epidural', path: '/samples/sample_epidural.png', filename: 'sample_epidural.png', label: 'Epidural', code: 'EDH' },
  { name: 'Subdural', path: '/samples/sample_subdural.png', filename: 'sample_subdural.png', label: 'Subdural', code: 'SDH' },
  { name: 'Intraparenchymal', path: '/samples/sample_intraparenchymal.png', filename: 'sample_intraparenchymal.png', label: 'Intraparenchymal', code: 'IPH' },
  { name: 'Subarachnoid', path: '/samples/sample_subarachnoid.png', filename: 'sample_subarachnoid.png', label: 'Subarachnoid', code: 'SAH' },
  { name: 'Intraventricular', path: '/samples/sample_intraventricular.png', filename: 'sample_intraventricular.png', label: 'Intraventricular', code: 'IVH' },
];

export default function ImageUploader({ onImageSelected, isAnalyzing, selectedFile, previewUrl }) {
  const [isDragging, setIsDragging] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');
  const [loadingSample, setLoadingSample] = useState(false);
  const fileInputRef = useRef(null);

  const validateAndSelect = (file) => {
    setErrorMsg('');
    if (!file) return;
    const allowed = ['image/png', 'image/jpeg', 'image/jpg'];
    if (!allowed.includes(file.type)) {
      setErrorMsg('Please select a PNG or JPG brain CT slice.');
      return;
    }
    if (file.size > 15 * 1024 * 1024) {
      setErrorMsg('File exceeds the 15 MB limit.');
      return;
    }
    onImageSelected(file);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files?.[0]) validateAndSelect(e.dataTransfer.files[0]);
  };

  const handleFileChange = (e) => {
    if (e.target.files?.[0]) validateAndSelect(e.target.files[0]);
  };

  const handleLoadSample = async (preset) => {
    if (isAnalyzing || loadingSample) return;
    setErrorMsg('');
    setLoadingSample(true);
    try {
      const res = await fetch(preset.path);
      if (!res.ok) throw new Error('Sample file not found');
      const blob = await res.blob();
      onImageSelected(new File([blob], preset.filename, { type: 'image/png' }));
    } catch {
      setErrorMsg('Could not load preset sample.');
    } finally {
      setLoadingSample(false);
    }
  };

  return (
    <div className="bg-white rounded-lg border border-[#d0d7de] p-5 flex flex-col gap-4 shadow-sm">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-sm font-semibold text-[#1f2328]">Input Scan</h2>
          <p className="text-xs text-[#656d76] mt-0.5">Axial non-contrast head CT (PNG or JPG)</p>
        </div>
        {previewUrl && (
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="text-xs font-medium text-[#0969da] hover:underline"
          >
            Replace
          </button>
        )}
      </div>

      {/* Upload / Preview Frame */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        onClick={() => fileInputRef.current?.click()}
        className={`rounded-lg border border-dashed p-4 flex flex-col items-center justify-center text-center cursor-pointer transition-colors ${
          isDragging
            ? 'border-[#0969da] bg-[#ddf4ff]/40'
            : 'border-[#d0d7de] bg-[#f6f8fa] hover:border-[#8c959f]'
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".png,.jpg,.jpeg"
          className="hidden"
          onChange={handleFileChange}
        />

        {previewUrl ? (
          <div className="flex flex-col items-center gap-2.5 w-full">
            <div className="rounded-md overflow-hidden border border-[#d0d7de] bg-[#0d1117] w-full max-w-[260px] aspect-square flex items-center justify-center">
              <img
                src={previewUrl}
                alt="Brain CT slice"
                className="w-full h-full object-contain"
              />
            </div>
            <div className="flex items-center gap-1.5 text-xs text-[#1f2328]">
              <CheckCircle2 className="w-3.5 h-3.5 text-[#1a7f37] flex-shrink-0" />
              <span className="truncate max-w-[200px] font-medium">
                {selectedFile?.name || 'CT Slice'}
              </span>
              {selectedFile?.size && (
                <span className="text-[#656d76] tabular-nums">
                  ({(selectedFile.size / 1024).toFixed(1)} KB)
                </span>
              )}
            </div>
          </div>
        ) : (
          <div className="py-8 flex flex-col items-center gap-2.5">
            <div className="w-10 h-10 rounded-full bg-[#eff6ff] border border-[#bfdbfe] flex items-center justify-center text-[#2563eb]">
              <Upload className="w-4 h-4" />
            </div>
            <div>
              <p className="text-xs font-medium text-[#1f2328]">
                Drop a CT slice here, or <span className="text-[#2563eb]">browse</span>
              </p>
              <p className="text-[11px] text-[#656d76] mt-0.5">Supports PNG and JPG up to 15 MB</p>
            </div>
          </div>
        )}
      </div>

      {/* 6 Sample Presets */}
      <div className="pt-3 border-t border-[#e5e7eb]">
        <div className="flex items-center justify-between mb-2.5">
          <span className="text-xs font-medium text-[#1f2328]">Sample scans (TBI-6000)</span>
          <span className="text-[11px] text-[#656d76]">6 classes</span>
        </div>

        <div className="grid grid-cols-2 gap-2">
          {SAMPLE_PRESETS.map((p) => {
            const isSelected = selectedFile?.name === p.filename;
            return (
              <button
                key={p.label}
                type="button"
                disabled={isAnalyzing || loadingSample}
                onClick={(e) => {
                  e.stopPropagation();
                  handleLoadSample(p);
                }}
                className={`px-3 py-2 rounded-md border text-left transition-colors flex items-center justify-between gap-2 disabled:opacity-50 ${
                  isSelected
                    ? 'bg-[#eff6ff] border-[#2563eb] text-[#1d4ed8]'
                    : 'bg-white border-[#d0d7de] hover:bg-[#f8fafc] hover:border-[#93c5fd] text-[#1f2328]'
                }`}
              >
                <span className="text-xs font-medium truncate">{p.label}</span>
                <span className="text-[11px] font-mono text-[#656d76] flex-shrink-0">
                  {p.code}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {errorMsg && (
        <div className="p-2.5 rounded-md bg-[#ffebe9] border border-[#ff8182]/40 flex items-center gap-2 text-xs text-[#cf222e]">
          <AlertCircle className="w-4 h-4 flex-shrink-0" />
          <span>{errorMsg}</span>
        </div>
      )}
    </div>
  );
}
