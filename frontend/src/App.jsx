import React, { useState, useEffect } from 'react';
import Lenis from 'lenis';
import Header from './components/Header';
import ImageUploader from './components/ImageUploader';
import PredictionResult from './components/PredictionResult';
import GradCamViewer from './components/GradCamViewer';
import HistoryPanel from './components/HistoryPanel';
import ArchitectureInfo from './components/ArchitectureInfo';
import { checkSystemHealth, predictScan } from './services/api';
import { AlertCircle } from 'lucide-react';

export default function App() {
  const [activeTab, setActiveTab] = useState('diagnose');
  const [systemStatus, setSystemStatus] = useState(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState('');
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [predictionResult, setPredictionResult] = useState(null);
  const [error, setError] = useState('');

  useEffect(() => {
    const lenis = new Lenis({
      duration: 1.0,
      easing: (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
      smoothWheel: true,
    });
    let id;
    function raf(time) {
      lenis.raf(time);
      id = requestAnimationFrame(raf);
    }
    id = requestAnimationFrame(raf);
    return () => {
      cancelAnimationFrame(id);
      lenis.destroy();
    };
  }, []);

  useEffect(() => {
    checkSystemHealth().then((status) => setSystemStatus(status));
  }, []);

  const handleImageSelected = async (file) => {
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setPredictionResult(null);
    setError('');
    setIsAnalyzing(true);
    try {
      const data = await predictScan(file);
      setPredictionResult(data);
    } catch (err) {
      setError(err.message || 'Prediction failed. Check backend connection.');
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleSelectHistoryRecord = (record) => {
    setPredictionResult({
      prediction_id: record.id,
      predicted_class: record.predicted_class,
      confidence: record.confidence,
      class_probabilities: record.class_probabilities,
      model_type: record.model_type,
      execution_time_ms: record.execution_time_ms,
      gradcam_url: record.gradcam_image_url,
      created_at: record.created_at,
    });
    setPreviewUrl(record.stored_image_path || record.gradcam_image_url || '');
    setActiveTab('diagnose');
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#f6f8fa] text-[#1f2328]">
      <Header
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        systemStatus={systemStatus}
      />

      <main className="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-6 py-6">
        {error && (
          <div className="mb-5 p-3 rounded-md bg-[#ffebe9] border border-[#ff8182]/50 flex items-center justify-between text-xs text-[#cf222e]">
            <div className="flex items-center gap-2">
              <AlertCircle className="w-4 h-4 flex-shrink-0" />
              <span>{error}</span>
            </div>
            <button
              onClick={() => setError('')}
              className="font-medium hover:underline ml-4"
            >
              Dismiss
            </button>
          </div>
        )}

        {activeTab === 'diagnose' && (
          <div className="flex flex-col gap-5">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
              <div className="lg:col-span-5">
                <ImageUploader
                  onImageSelected={handleImageSelected}
                  isAnalyzing={isAnalyzing}
                  selectedFile={selectedFile}
                  previewUrl={previewUrl}
                />
              </div>
              <div className="lg:col-span-7">
                <PredictionResult
                  result={predictionResult}
                  isAnalyzing={isAnalyzing}
                />
              </div>
            </div>

            {predictionResult && (
              <GradCamViewer
                originalPreview={previewUrl}
                gradcamUrl={predictionResult.gradcam_url}
              />
            )}
          </div>
        )}

        {activeTab === 'history' && (
          <HistoryPanel onSelectRecord={handleSelectHistoryRecord} />
        )}

        {activeTab === 'architecture' && <ArchitectureInfo />}
      </main>

      <footer className="border-t border-[#d0d7de] bg-white py-4 text-xs text-[#656d76]">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 flex flex-col sm:flex-row items-center justify-between gap-2">
          <span>Intracranial Hemorrhage Classification · EfficientNet-B3 + CBAM</span>
          <span>PyTorch · FastAPI · PostgreSQL</span>
        </div>
      </footer>
    </div>
  );
}
