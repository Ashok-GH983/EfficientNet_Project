import React from 'react';
import { Activity, Layers, History, Sparkles } from 'lucide-react';

export default function Header({ activeTab, setActiveTab, systemStatus }) {
  const isHealthy = systemStatus?.status === 'healthy' && systemStatus?.model_loaded;

  const tabs = [
    { id: 'diagnose', label: 'Analyze', icon: Sparkles },
    { id: 'history', label: 'History', icon: History },
    { id: 'architecture', label: 'Architecture', icon: Layers },
  ];

  return (
    <header className="bg-white border-b border-[#d0d7de] sticky top-0 z-50">
      <div className="max-w-6xl mx-auto px-4 sm:px-6">
        {/* Top Row: Brand & Status */}
        <div className="h-14 flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <div className="w-7 h-7 rounded-md bg-[#2563eb] flex items-center justify-center shadow-xs">
              <Activity className="w-4 h-4 text-white" />
            </div>
            <div className="flex items-baseline gap-2">
              <span className="text-sm font-semibold text-[#1f2328] tracking-tight">
                Intracranial CT Classifier
              </span>
              <span className="hidden sm:inline text-xs font-medium text-[#2563eb] bg-[#eff6ff] px-2 py-0.5 rounded-full">
                EfficientNet-B3 · CBAM
              </span>
            </div>
          </div>

          <div className="flex items-center gap-3 text-xs">
            <span className="hidden md:inline text-[#656d76]">
              Research prototype · Not for clinical diagnosis
            </span>
            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border font-medium ${
                isHealthy
                  ? 'bg-[#f0fdf4] border-[#bbf7d0] text-[#166534]'
                  : 'bg-[#fef2f2] border-[#fecaca] text-[#991b1b]'
              }`}
            >
              <span
                className={`w-2 h-2 rounded-full ${
                  isHealthy ? 'bg-[#16a34a]' : 'bg-[#dc2626]'
                }`}
              />
              {isHealthy ? 'Model Ready' : 'Connecting'}
            </span>
          </div>
        </div>

        {/* GitHub-style Underline Tabs */}
        <nav className="flex items-center gap-6 -mb-px" aria-label="Tabs">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`inline-flex items-center gap-1.5 py-2.5 text-xs border-b-2 transition-colors ${
                  active
                    ? 'border-[#2563eb] text-[#2563eb] font-semibold'
                    : 'border-transparent text-[#656d76] hover:text-[#1f2328] hover:border-[#d0d7de] font-medium'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </nav>
      </div>
    </header>
  );
}
