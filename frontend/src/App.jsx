import React, { useState } from 'react';
import Navbar from './components/Navbar';
import Workflow from './components/Workflow';
import InputPanel from './components/InputPanel';
import ResultsPanel from './components/ResultsPanel';
import { predictImage } from './api';

function App() {
  const [module, setModule] = useState('Bone Fracture Detection');
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  // Determine current step based on state
  // Initial: 0 (Calibration - user selects module)
  // Has File: 1 (Data Ingestion)
  // Loading: 2 (Neural Compute)
  // Result: 3 (Clinical Review)

  const currentStep = loading ? 2 : result ? 3 : file ? 1 : 0;

  const handleAnalyze = async () => {
    if (!file) return;
    setLoading(true);
    try {
      const data = await predictImage(file, module);
      setResult(data);
    } catch (error) {
      console.error("API Error Details:", error.response || error);
      const targetUrl = (import.meta.env.VITE_API_URL || 'RELATIVE_PATH');
      alert(`Analysis failed: ${error.message}. \n\nTarget URL: ${targetUrl}/api/predict \n\nCheck if this URL matches your backend and is active.`);
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setFile(null);
    setResult(null);
  };

  return (
    <div className="min-h-screen bg-slate-50 p-6 font-sans text-slate-900 selection:bg-teal-100 selection:text-teal-900">
      <div className="max-w-[1600px] mx-auto">
        <Navbar />

        <div className="grid grid-cols-1 lg:grid-cols-[0.8fr_1.2fr_1.5fr] gap-8 items-start">

          {/* Column 1: Workflow */}
          <div className="h-auto lg:h-[calc(100vh-140px)] sticky top-6">
            <Workflow step={currentStep} />
          </div>

          {/* Column 2: Inputs */}
          <div className="bg-white rounded-3xl p-8 shadow-[0_4px_20px_rgba(0,0,0,0.02)] h-auto min-h-[500px] lg:min-h-[600px]">
            <InputPanel
              module={module}
              setModule={setModule}
              file={file}
              setFile={setFile}
              onAnalyze={handleAnalyze}
              loading={loading}
            />
          </div>

          {/* Column 3: Results */}
          <div className="h-full">
            {result ? (
              <ResultsPanel result={result} module={module} onReset={handleReset} />
            ) : (
              <div className="h-auto min-h-[500px] lg:min-h-[600px] flex flex-col justify-center items-center opacity-30 border-2 border-dashed border-slate-200 rounded-3xl bg-slate-50">
                <div className="text-8xl mb-6 text-slate-300">⊕</div>
                <div className="font-bold text-slate-400 tracking-[0.2em] uppercase text-sm">Awaiting Clinical Data</div>
              </div>
            )}
          </div>

        </div>
      </div>
    </div>
  );
}

export default App;
