import React, { useCallback, useEffect, useState } from 'react';
import {
  Sparkles,
  Brain,
  Cpu,
  Sliders,
  Play,
  RefreshCw,
  CheckCircle2,
  AlertTriangle,
  Download,
} from 'lucide-react';
import { api } from '../services/api';
import type {
  GeneratedCohortPreviewResponse,
  GeneratedCohortResponse,
  ModelResponse,
} from '../types/api';
import { EmptyState } from '../components/EmptyState';

export const SyntheticGenerationPage: React.FC = () => {
  const [models, setModels] = useState<ModelResponse[]>([]);
  const [selectedModelId, setSelectedModelId] = useState<string>('');
  const [sampleCount, setSampleCount] = useState<number>(200);
  const [cohortName, setCohortName] = useState<string>('');
  const [conditionLabel, setConditionLabel] = useState<string>('');
  const [isGenerating, setIsGenerating] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [latestCohort, setLatestCohort] = useState<GeneratedCohortResponse | null>(null);
  const [preview, setPreview] = useState<GeneratedCohortPreviewResponse | null>(null);

  const loadModels = useCallback(async () => {
    const res = await api.listModels();
    if (res.data) {
      const ready = res.data.filter((m) => m.status === 'ready');
      setModels(ready);
      if (ready.length > 0 && !selectedModelId) {
        setSelectedModelId(ready[0].id);
        setSampleCount(ready[0].modality === 'imaging' ? 12 : 200);
      }
    }
  }, [selectedModelId]);

  useEffect(() => {
    loadModels();
  }, [loadModels]);

  const selectedModel = models.find((m) => m.id === selectedModelId) || null;

  const handleGenerate = async () => {
    if (!selectedModelId) {
      setError('Train a model in Model Training first before generating synthetic records.');
      return;
    }
    setError(null);
    setIsGenerating(true);
    const res = await api.generateCohort({
      model_id: selectedModelId,
      name: cohortName.trim() || undefined,
      sample_count: sampleCount,
      condition_label:
        selectedModel?.modality === 'imaging' && conditionLabel ? conditionLabel : null,
    });
    setIsGenerating(false);
    if (res.error) {
      setError(res.error);
      return;
    }
    if (res.data) {
      setLatestCohort(res.data);
      setCohortName('');
      const prev = await api.previewGeneratedCohort(res.data.id, 12);
      if (prev.data) setPreview(prev.data);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-3">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-lg bg-teal-50 border border-teal-200 text-teal-700 flex items-center justify-center">
              <Sparkles className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-lg font-bold text-slate-900">Synthetic Generation Engine</h2>
                <span className="text-[11px] font-semibold uppercase px-2 py-0.5 rounded-full bg-teal-50 text-teal-700 border border-teal-200">
                  Phase 2: Synthesis Active
                </span>
              </div>
              <p className="text-xs text-slate-500">
                Sample privacy-preserving digital twins from trained MedGAN & X-Ray DCGAN checkpoints
              </p>
            </div>
          </div>
          <button
            onClick={loadModels}
            className="px-3 py-1.5 text-xs font-medium text-slate-600 bg-slate-50 hover:bg-slate-100 rounded-lg border border-slate-200 flex items-center gap-1.5"
          >
            <RefreshCw className="w-3.5 h-3.5" /> Refresh Models
          </button>
        </div>

        {/* Architecture Cards */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-4">
          <div className="p-4 rounded-xl bg-slate-50 border border-slate-200">
            <div className="flex items-center justify-between mb-1.5">
              <div className="flex items-center gap-2">
                <Brain className="w-4 h-4 text-teal-600" />
                <h3 className="text-xs font-bold text-slate-900">MedGAN (Tabular EHR)</h3>
              </div>
              <span className="text-[10px] font-semibold uppercase px-2 py-0.5 rounded bg-teal-50 text-teal-700 border border-teal-200">
                Autoencoder + GAN
              </span>
            </div>
            <p className="text-[11px] text-slate-600 leading-relaxed">
              Synthesizes discrete diagnoses, vitals, and lab values via residual generator + pretrained decoder with minibatch averaging.
            </p>
          </div>

          <div className="p-4 rounded-xl bg-slate-50 border border-slate-200">
            <div className="flex items-center justify-between mb-1.5">
              <div className="flex items-center gap-2">
                <Cpu className="w-4 h-4 text-teal-600" />
                <h3 className="text-xs font-bold text-slate-900">Conditional X-Ray DCGAN</h3>
              </div>
              <span className="text-[10px] font-semibold uppercase px-2 py-0.5 rounded bg-teal-50 text-teal-700 border border-teal-200">
                Class-Conditioned
              </span>
            </div>
            <p className="text-[11px] text-slate-600 leading-relaxed">
              Synthesizes 64x64 chest radiographs conditioned on pathology labels (Normal, Pneumonia, Effusion) for class balancing.
            </p>
          </div>
        </div>
      </div>

      {/* Generation Controls */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs space-y-4">
          <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
            <Sliders className="w-4 h-4 text-teal-600" /> Synthesis Configuration
          </h3>

          {error && (
            <div className="p-3 rounded-lg bg-rose-50 border border-rose-200 text-rose-700 text-xs flex items-start gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}

          <div className="space-y-3 text-xs">
            <div>
              <label className="block font-semibold text-slate-700 mb-1">Trained Generative Model</label>
              <select
                value={selectedModelId}
                onChange={(e) => {
                  const id = e.target.value;
                  setSelectedModelId(id);
                  const m = models.find((x) => x.id === id);
                  if (m) setSampleCount(m.modality === 'imaging' ? 12 : 200);
                }}
                className="w-full px-3 py-2 rounded-lg border border-slate-200 bg-white text-slate-800"
              >
                {models.length === 0 && <option value="">No trained models ready</option>}
                {models.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name} ({m.model_type}
                    {m.metrics?.achieved_epsilon ? `, ε=${m.metrics.achieved_epsilon}` : ''})
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block font-semibold text-slate-700 mb-1">Cohort Name (Optional)</label>
              <input
                type="text"
                value={cohortName}
                onChange={(e) => setCohortName(e.target.value)}
                placeholder="e.g. Synthetic Diabetes Cohort 500"
                className="w-full px-3 py-2 rounded-lg border border-slate-200"
              />
            </div>

            <div>
              <label className="block font-semibold text-slate-700 mb-1">
                Number of Synthetic Samples
              </label>
              <input
                type="number"
                min={1}
                max={10000}
                value={sampleCount}
                onChange={(e) => setSampleCount(Number(e.target.value))}
                className="w-full px-3 py-2 rounded-lg border border-slate-200 font-mono"
              />
            </div>

            {selectedModel?.modality === 'imaging' && (
              <div>
                <label className="block font-semibold text-slate-700 mb-1">
                  Condition Pathology Label
                </label>
                <select
                  value={conditionLabel}
                  onChange={(e) => setConditionLabel(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg border border-slate-200 bg-white"
                >
                  <option value="">Balanced (All Pathologies)</option>
                  <option value="Normal">Normal</option>
                  <option value="Pneumonia">Pneumonia</option>
                  <option value="Effusion">Effusion</option>
                </select>
              </div>
            )}

            <button
              onClick={handleGenerate}
              disabled={isGenerating || models.length === 0}
              className="w-full py-2.5 rounded-lg bg-teal-700 hover:bg-teal-800 disabled:opacity-50 text-white text-xs font-semibold flex items-center justify-center gap-2 transition-colors"
            >
              {isGenerating ? (
                <RefreshCw className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Play className="w-3.5 h-3.5" />
              )}
              {isGenerating ? 'Synthesizing Digital Twins...' : 'Generate Synthetic Cohort'}
            </button>
          </div>
        </div>

        {/* Live Output Preview */}
        <div className="lg:col-span-2 bg-white rounded-xl border border-slate-200 p-5 shadow-xs">
          {latestCohort && preview ? (
            <div className="space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-3 border-b border-slate-100">
                <div className="flex items-center gap-2">
                  <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                  <div>
                    <h3 className="text-sm font-bold text-slate-900">{latestCohort.name}</h3>
                    <p className="text-[11px] text-slate-500 font-mono">
                      ID: {latestCohort.id} • {latestCohort.sample_count} samples •{' '}
                      {(latestCohort.file_size_bytes / 1024).toFixed(1)} KB
                    </p>
                  </div>
                </div>
                <a
                  href={api.getCohortDownloadUrl(latestCohort.id)}
                  className="px-3 py-1.5 rounded-lg bg-teal-50 hover:bg-teal-100 text-teal-800 border border-teal-200 text-xs font-semibold inline-flex items-center gap-1.5"
                >
                  <Download className="w-3.5 h-3.5" /> Download{' '}
                  {latestCohort.modality === 'tabular' ? 'CSV' : 'ZIP'}
                </a>
              </div>

              {preview.modality === 'tabular' ? (
                <div className="overflow-x-auto border border-slate-200 rounded-lg">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                      <tr>
                        {preview.columns.map((col) => (
                          <th key={col} className="px-3 py-2 font-semibold whitespace-nowrap">
                            {col}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono text-[11px]">
                      {preview.rows.map((row, idx) => (
                        <tr key={idx} className="hover:bg-slate-50">
                          {preview.columns.map((col) => (
                            <td key={col} className="px-3 py-1.5 whitespace-nowrap text-slate-700">
                              {String(row[col] ?? '')}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="space-y-2">
                  <div className="text-[11px] bg-amber-50 border border-amber-200 text-amber-900 rounded-lg px-3 py-2">
                    <strong>Simulated Phantom Benchmark Disclosure:</strong> Radiographs below are conditioned synthetic 64&times;64 scans from the procedural phantom benchmark (ICNR PixelShuffle DCGAN + spectral projection). Upload real Kaggle/NIH X-rays via Dataset Lab `.zip` import for clinical distribution transfer.
                  </div>
                  <div className="grid grid-cols-3 sm:grid-cols-4 gap-3">
                    {preview.images.map((img) => (
                      <div
                        key={img.filename}
                        className="rounded-lg border border-slate-200 p-2 bg-slate-950 text-center"
                      >
                        <img
                          src={`${api.getBaseUrl()}${img.url}`}
                          alt={img.label}
                          className="w-full aspect-square object-contain rounded"
                        />
                        <div className="text-[10px] font-semibold text-teal-300 mt-1">
                          {img.label}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <EmptyState
              icon={Sparkles}
              badge="Generator Ready"
              title="Ready to Synthesize Digital Twins"
              description="Select a trained model on the left and click Generate Synthetic Cohort. Synthetic tabular rows or generated radiographs will appear here immediately."
            />
          )}
        </div>
      </div>
    </div>
  );
};
