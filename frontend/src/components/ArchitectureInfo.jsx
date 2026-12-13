import React from 'react';
import { ArrowUpRight } from 'lucide-react';

export default function ArchitectureInfo() {
  const classes = [
    { code: 'EDH', name: 'Epidural', desc: 'Arterial blood between the dura mater and inner skull table.' },
    { code: 'IPH', name: 'Intraparenchymal', desc: 'Hemorrhage inside brain parenchymal tissue.' },
    { code: 'IVH', name: 'Intraventricular', desc: 'Bleeding inside the ventricular chambers.' },
    { code: 'NORM', name: 'Normal', desc: 'No acute intracranial hemorrhage detected.' },
    { code: 'SAH', name: 'Subarachnoid', desc: 'Blood within cortical sulci and basal cisterns.' },
    { code: 'SDH', name: 'Subdural', desc: 'Venous collection between dura and arachnoid layers.' },
  ];

  return (
    <div className="bg-white rounded-lg border border-[#d0d7de] p-6 flex flex-col gap-6 shadow-sm">
      <div className="border-b border-[#e5e7eb] pb-4">
        <h2 className="text-base font-semibold text-[#1f2328]">Model Architecture</h2>
        <p className="text-xs text-[#656d76] mt-0.5">
          EfficientNet-B3 backbone with CBAM attention trained on TBI-6000 (384×384, Focal Loss)
        </p>
      </div>

      {/* Three Clean Specification Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="p-4 rounded-md bg-[#f6f8fa] border border-[#d0d7de]">
          <h3 className="text-xs font-semibold text-[#1f2328]">Backbone Extractor</h3>
          <p className="text-xs text-[#57606a] mt-1.5 leading-relaxed">
            Pretrained EfficientNet-B3 with MBConv blocks produces a 1,536-channel feature map from 384×384 axial CT slices.
          </p>
        </div>

        <div className="p-4 rounded-md bg-[#f6f8fa] border border-[#d0d7de]">
          <h3 className="text-xs font-semibold text-[#1f2328]">CBAM Attention</h3>
          <p className="text-xs text-[#57606a] mt-1.5 leading-relaxed">
            Sequential Channel Attention (reduction r = 16) and Spatial Attention (7×7 conv) suppress skull edges and emphasize acute blood.
          </p>
        </div>

        <div className="p-4 rounded-md bg-[#f6f8fa] border border-[#d0d7de]">
          <h3 className="text-xs font-semibold text-[#1f2328]">Training & Explainability</h3>
          <p className="text-xs text-[#57606a] mt-1.5 leading-relaxed">
            Trained with Focal Loss (γ = 2.0) and base-ID grouped splits. Inference uses mirror TTA and Grad-CAM overlays.
          </p>
        </div>
      </div>

      {/* 6 Target Classes */}
      <div>
        <h3 className="text-xs font-semibold text-[#1f2328] mb-3">Target Classification Categories</h3>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
          {classes.map((item) => (
            <div key={item.code} className="p-3 rounded-md border border-[#d0d7de] bg-white">
              <div className="flex items-center justify-between mb-1">
                <span className="text-xs font-semibold text-[#1f2328]">{item.name}</span>
                <span className="text-[11px] font-mono text-[#57606a] bg-[#f6f8fa] px-1.5 py-0.5 rounded border border-[#d0d7de]">
                  {item.code}
                </span>
              </div>
              <p className="text-xs text-[#656d76] leading-snug">{item.desc}</p>
            </div>
          ))}
        </div>
      </div>

      {/* System Diagrams Link */}
      <div className="p-4 rounded-md bg-[#f6f8fa] border border-[#d0d7de] flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h3 className="text-xs font-semibold text-[#1f2328]">System Design Diagrams</h3>
          <p className="text-xs text-[#656d76] mt-0.5">
            Inspect the flowchart, logical architecture, sequence, ER model, and level-1 DFD.
          </p>
        </div>
        <a
          href="/system-design/interactive/index.html"
          target="_blank"
          rel="noreferrer"
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-white border border-[#d0d7de] hover:border-[#0969da] text-xs font-medium text-[#1f2328] hover:text-[#0969da] transition-colors self-start sm:self-auto"
        >
          <span>Open diagrams</span>
          <ArrowUpRight className="w-3.5 h-3.5" />
        </a>
      </div>
    </div>
  );
}
