import React, { useCallback, useEffect, useState } from 'react';
import {
  Cpu,
  Activity,
  Gauge,
  Terminal,
  Play,
  Square,
  RefreshCw,
  ShieldCheck,
  AlertTriangle,
  CheckCircle2,
} from 'lucide-react';
import { api } from '../services/api';
import type {
  DatasetSummary,
  ModelResponse,
  RuntimeInfoResponse,
  TrainingJobResponse,
} from '../types/api';
import { EmptyState } from '../components/EmptyState';

export const ModelTrainingPage: React.FC = () => {
  const [runtime, setRuntime] = useState<RuntimeInfoResponse | null>(null);
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [jobs, setJobs] = useState<TrainingJobResponse[]>([]);
  const [models, setModels] = useState<ModelResponse[]>([]);
  const [selectedJob, setSelectedJob] = useState<TrainingJobResponse | null>(null);

  // Form state
  const [datasetId, setDatasetId] = useState<string>('');
  const [modelType, setModelType] = useState<'medgan' | 'ctgan' | 'tvae' | 'xray_dcgan'>('medgan');
  const [modelName, setModelName] = useState<string>('');
  const [targetColumn, setTargetColumn] = useState<string>('');
  const [epochs, setEpochs] = useState<number>(60);
  const [batchSize, setBatchSize] = useState<number>(32);
  const [latentDim, setLatentDim] = useState<number>(64);
  const [learningRate, setLearningRate] = useState<number>(0.0003);
  const [dpEnabled, setDpEnabled] = useState<boolean>(true);
  const [targetEpsilon, setTargetEpsilon] = useState<number>(3.0);
  const [maxGradNorm, setMaxGradNorm] = useState<number>(1.0);

  const [isStarting, setIsStarting] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    const [rtRes, dsRes, jobRes, mdlRes] = await Promise.all([
      api.getRuntimeInfo(),
      api.listDatasets(1, 50),
      api.listTrainingJobs(),
      api.listModels(),
    ]);
    if (rtRes.data) setRuntime(rtRes.data);
    if (dsRes.data) {
      setDatasets(dsRes.data.items);
      if (!datasetId && dsRes.data.items.length > 0) {
        const first = dsRes.data.items[0];
        setDatasetId(first.id);
        setModelType(first.modality === 'imaging' ? 'xray_dcgan' : 'medgan');
      }
    }
    if (jobRes.data) {
      setJobs(jobRes.data);
      setSelectedJob((prev) => {
        if (prev) {
          return jobRes.data?.find((j) => j.id === prev.id) ?? jobRes.data?.[0] ?? null;
        }
        return jobRes.data?.[0] ?? null;
      });
    }
    if (mdlRes.data) setModels(mdlRes.data);
  }, [datasetId]);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  // Poll while any job is active
  useEffect(() => {
    const hasActive = jobs.some((j) => j.status === 'running' || j.status === 'pending');
    if (!hasActive) return;
    const timer = setInterval(() => {
      loadAll();
    }, 1500);
    return () => clearInterval(timer);
  }, [jobs, loadAll]);

  const handleDatasetChange = (id: string) => {
    setDatasetId(id);
    const ds = datasets.find((d) => d.id === id);
    if (ds) {
      setModelType(ds.modality === 'imaging' ? 'xray_dcgan' : 'medgan');
    }
  };

  const handleStartTraining = async () => {
    if (!datasetId) {
      setError('Select a dataset in Dataset Laboratory first.');
      return;
    }
    setError(null);
    setIsStarting(true);
    const res = await api.startTraining({
      dataset_id: datasetId,
      model_name: modelName.trim() || undefined,
      model_type: modelType,
      target_column: modelType !== 'xray_dcgan' ? (targetColumn.trim() || undefined) : undefined,
      epochs,
      batch_size: batchSize,
      latent_dim: latentDim,
      learning_rate: learningRate,
      dp_enabled: dpEnabled,
      target_epsilon: targetEpsilon,
      delta: 1e-5,
      max_grad_norm: maxGradNorm,
    });
    setIsStarting(false);
    if (res.error) {
      setError(res.error);
      return;
    }
    if (res.data) {
      setSelectedJob(res.data);
      setModelName('');
      await loadAll();
    }
  };

  const handleStopJob = async (jobId: string) => {
    await api.stopTrainingJob(jobId);
    await loadAll();
  };

  const activeJobsCount = jobs.filter(
    (j) => j.status === 'running' || j.status === 'pending'
  ).length;

  // Build inline SVG loss chart paths
  const renderLossChart = (job: TrainingJobResponse) => {
    const pts = job.loss_history;
    if (!pts || pts.length === 0) {
      return (
        <div className="h-44 flex items-center justify-center text-xs text-slate-400 bg-slate-50 rounded-lg border border-slate-200">
          Waiting for epoch telemetry...
        </div>
      );
    }

    const width = 560;
    const height = 170;
    const pad = 24;
    const allVals = pts.flatMap((p) =>
      [p.g_loss, p.d_loss, p.ae_loss, p.val_loss].filter((v): v is number => v !== null && v !== undefined)
    );
    const maxV = Math.max(...allVals, 1.0);
    const minV = Math.min(...allVals, 0.0);
    const span = Math.max(maxV - minV, 0.1);

    const toPath = (selector: (p: (typeof pts)[0]) => number | null | undefined) => {
      const coords = pts
        .map((p, idx) => {
          const val = selector(p);
          if (val === null || val === undefined) return null;
          const x =
            pts.length === 1
              ? width / 2
              : pad + (idx / (pts.length - 1)) * (width - pad * 2);
          const y = height - pad - ((val - minV) / span) * (height - pad * 2);
          return `${x.toFixed(1)},${y.toFixed(1)}`;
        })
        .filter((c): c is string => c !== null);
      return coords.length > 0 ? `M ${coords.join(' L ')}` : '';
    };

    return (
      <div className="bg-slate-50 rounded-lg border border-slate-200 p-3">
        <div className="flex items-center justify-between text-[11px] mb-2">
          <span className="font-semibold text-slate-700">Adversarial Convergence Curve</span>
          <div className="flex items-center gap-3 text-[10px] font-medium">
            <span className="flex items-center gap-1 text-teal-700">
              <span className="w-2.5 h-0.5 bg-teal-600 inline-block" /> Generator Loss
            </span>
            <span className="flex items-center gap-1 text-amber-700">
              <span className="w-2.5 h-0.5 bg-amber-500 inline-block" /> Discriminator Loss
            </span>
            {pts.some((p) => p.ae_loss !== null) && (
              <span className="flex items-center gap-1 text-indigo-700">
                <span className="w-2.5 h-0.5 bg-indigo-500 inline-block" /> Autoencoder
              </span>
            )}
            {pts.some((p) => p.val_loss !== null && p.val_loss !== undefined) && (
              <span className="flex items-center gap-1 text-emerald-700">
                <span className="w-2.5 h-0.5 bg-emerald-600 inline-block" /> Val Loss
              </span>
            )}
          </div>
        </div>
        <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-40 overflow-visible">
          <line x1={pad} y1={height - pad} x2={width - pad} y2={height - pad} stroke="#cbd5e1" strokeWidth="1" />
          <line x1={pad} y1={pad} x2={pad} y2={height - pad} stroke="#cbd5e1" strokeWidth="1" />
          <path d={toPath((p) => p.g_loss)} fill="none" stroke="#0d9488" strokeWidth="2.2" />
          <path d={toPath((p) => p.d_loss)} fill="none" stroke="#f59e0b" strokeWidth="2" />
          {pts.some((p) => p.ae_loss !== null) && (
            <path d={toPath((p) => p.ae_loss)} fill="none" stroke="#6366f1" strokeWidth="1.8" strokeDasharray="4 2" />
          )}
          {pts.some((p) => p.val_loss !== null && p.val_loss !== undefined) && (
            <path d={toPath((p) => p.val_loss)} fill="none" stroke="#059669" strokeWidth="2" strokeDasharray="3 2" />
          )}
        </svg>
      </div>
    );
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-3">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-lg bg-teal-50 border border-teal-200 text-teal-700 flex items-center justify-center">
              <Cpu className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-lg font-bold text-slate-900">Model Training & Compute Engine</h2>
                <span className="text-[11px] font-semibold uppercase px-2 py-0.5 rounded-full bg-teal-50 text-teal-700 border border-teal-200">
                  Phase 3: DP-SGD Active
                </span>
              </div>
              <p className="text-xs text-slate-500">
                Train MedGAN (tabular EHR) and Conditional DCGAN (chest radiographs) with Differential Privacy
              </p>
            </div>
          </div>
          <button
            onClick={loadAll}
            className="px-3 py-1.5 text-xs font-medium text-slate-600 bg-slate-50 hover:bg-slate-100 rounded-lg border border-slate-200 flex items-center gap-1.5"
          >
            <RefreshCw className="w-3.5 h-3.5" /> Refresh
          </button>
        </div>

        {/* Runtime Diagnostics */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mt-4">
          <div className="rounded-xl border border-slate-200 p-4 bg-slate-50/70">
            <div className="flex items-center justify-between mb-1">
              <span className="text-[11px] font-semibold text-slate-500 uppercase">Compute Runtime</span>
              <Gauge className="w-4 h-4 text-teal-600" />
            </div>
            <div className="text-sm font-bold text-slate-800">
              {runtime ? runtime.device_name : 'Detecting...'}
            </div>
            <p className="text-[11px] text-slate-500 mt-0.5 font-mono">
              {runtime ? `PyTorch ${runtime.torch_version} • ${runtime.cpu_count} CPU threads` : ''}
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 p-4 bg-slate-50/70">
            <div className="flex items-center justify-between mb-1">
              <span className="text-[11px] font-semibold text-slate-500 uppercase">Training Queue</span>
              <Activity className="w-4 h-4 text-teal-600" />
            </div>
            <div className="text-sm font-bold text-slate-800 font-mono">
              {activeJobsCount} Active / {models.filter((m) => m.status === 'ready').length} Ready Models
            </div>
            <p className="text-[11px] text-slate-500 mt-0.5">
              Checkpoints saved to `backend/storage/models/`
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 p-4 bg-slate-50/70">
            <div className="flex items-center justify-between mb-1">
              <span className="text-[11px] font-semibold text-slate-500 uppercase">Optimizer & DP</span>
              <Terminal className="w-4 h-4 text-teal-600" />
            </div>
            <div className="text-sm font-bold text-slate-800">
              AdamW (lr={learningRate})
            </div>
            <p className="text-[11px] text-slate-500 mt-0.5">
              {dpEnabled ? `60/20/20 Split • DP-SGD ε ≤ ${targetEpsilon}` : '60/20/20 Split • DP Disabled'}
            </p>
          </div>
        </div>
      </div>

      {/* Training Configuration Form + Live Monitor */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs space-y-4">
          <h3 className="text-sm font-bold text-slate-900">Launch New Training Run</h3>

          {error && (
            <div className="p-3 rounded-lg bg-rose-50 border border-rose-200 text-rose-700 text-xs flex items-start gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}

          <div className="space-y-3 text-xs">
            <div>
              <label className="block font-semibold text-slate-700 mb-1">Source Dataset</label>
              <select
                value={datasetId}
                onChange={(e) => handleDatasetChange(e.target.value)}
                className="w-full px-3 py-2 rounded-lg border border-slate-200 bg-white text-slate-800"
              >
                {datasets.length === 0 && <option value="">No datasets uploaded yet</option>}
                {datasets.map((ds) => (
                  <option key={ds.id} value={ds.id}>
                    [{ds.modality === 'imaging' ? 'X-Ray' : 'Tabular'}] {ds.name} ({ds.row_count})
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block font-semibold text-slate-700 mb-1">Architecture</label>
              <select
                value={modelType}
                onChange={(e) => setModelType(e.target.value as 'medgan' | 'ctgan' | 'tvae' | 'xray_dcgan')}
                className="w-full px-3 py-2 rounded-lg border border-slate-200 bg-white text-slate-800"
              >
                <option value="medgan">MedGAN (Autoencoder + GAN for EHR)</option>
                <option value="ctgan">CTGAN Baseline (Non-DP Tabular)</option>
                <option value="tvae">TVAE Baseline (Non-DP Tabular)</option>
                <option value="xray_dcgan">Conditional X-Ray DCGAN (64x64)</option>
              </select>
            </div>

            <div>
              <label className="block font-semibold text-slate-700 mb-1">Model Name (Optional)</label>
              <input
                type="text"
                value={modelName}
                onChange={(e) => setModelName(e.target.value)}
                placeholder="e.g. Diabetes MedGAN v1"
                className="w-full px-3 py-2 rounded-lg border border-slate-200 text-slate-800"
              />
            </div>

            {modelType !== 'xray_dcgan' && (
              <div>
                <label className="block font-semibold text-slate-700 mb-1">
                  Target Column (For Conditional Class Training)
                </label>
                <input
                  type="text"
                  value={targetColumn}
                  onChange={(e) => setTargetColumn(e.target.value)}
                  placeholder="Auto-detect (e.g. diabetes, target)"
                  className="w-full px-3 py-2 rounded-lg border border-slate-200 text-slate-800"
                />
              </div>
            )}

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block font-semibold text-slate-700 mb-1">Epochs</label>
                <input
                  type="number"
                  min={5}
                  max={200}
                  value={epochs}
                  onChange={(e) => setEpochs(Number(e.target.value))}
                  className="w-full px-3 py-1.5 rounded-lg border border-slate-200 font-mono"
                />
              </div>
              <div>
                <label className="block font-semibold text-slate-700 mb-1">Batch Size</label>
                <input
                  type="number"
                  min={4}
                  max={128}
                  value={batchSize}
                  onChange={(e) => setBatchSize(Number(e.target.value))}
                  className="w-full px-3 py-1.5 rounded-lg border border-slate-200 font-mono"
                />
              </div>
              <div>
                <label className="block font-semibold text-slate-700 mb-1">Latent Dim (z)</label>
                <input
                  type="number"
                  min={8}
                  max={256}
                  value={latentDim}
                  onChange={(e) => setLatentDim(Number(e.target.value))}
                  className="w-full px-3 py-1.5 rounded-lg border border-slate-200 font-mono"
                />
              </div>
              <div>
                <label className="block font-semibold text-slate-700 mb-1">Learning Rate</label>
                <input
                  type="number"
                  step="0.0001"
                  value={learningRate}
                  onChange={(e) => setLearningRate(Number(e.target.value))}
                  className="w-full px-3 py-1.5 rounded-lg border border-slate-200 font-mono"
                />
              </div>
            </div>

            <div className="p-3 rounded-lg bg-slate-50 border border-slate-200 space-y-2.5">
              <label className="flex items-center justify-between cursor-pointer">
                <span className="font-semibold text-slate-800 flex items-center gap-1.5">
                  <ShieldCheck className="w-4 h-4 text-teal-600" />
                  Enable DP-SGD Privacy
                </span>
                <input
                  type="checkbox"
                  checked={dpEnabled}
                  onChange={(e) => setDpEnabled(e.target.checked)}
                  className="accent-teal-600"
                />
              </label>
              {dpEnabled && (
                <div className="grid grid-cols-2 gap-2 pt-1">
                  <div>
                    <label className="block text-[11px] text-slate-500 mb-0.5">Target ε (Epsilon)</label>
                    <input
                      type="number"
                      step="0.1"
                      min={0.2}
                      max={20}
                      value={targetEpsilon}
                      onChange={(e) => setTargetEpsilon(Number(e.target.value))}
                      className="w-full px-2 py-1 rounded border border-slate-200 bg-white font-mono"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] text-slate-500 mb-0.5">Clip Norm (C)</label>
                    <input
                      type="number"
                      step="0.1"
                      min={0.1}
                      max={10}
                      value={maxGradNorm}
                      onChange={(e) => setMaxGradNorm(Number(e.target.value))}
                      className="w-full px-2 py-1 rounded border border-slate-200 bg-white font-mono"
                    />
                  </div>
                </div>
              )}
            </div>

            <button
              onClick={handleStartTraining}
              disabled={isStarting || datasets.length === 0}
              className="w-full py-2.5 rounded-lg bg-teal-700 hover:bg-teal-800 disabled:opacity-50 text-white text-xs font-semibold flex items-center justify-center gap-2 transition-colors"
            >
              {isStarting ? (
                <RefreshCw className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Play className="w-3.5 h-3.5" />
              )}
              {isStarting ? 'Starting Pipeline...' : 'Start Generative Training'}
            </button>
          </div>
        </div>

        {/* Live Telemetry & Job History */}
        <div className="lg:col-span-2 space-y-5">
          {selectedJob ? (
            <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs space-y-4">
              <div className="flex items-center justify-between">
                <div>
                  <h3 className="text-sm font-bold text-slate-900">{selectedJob.title}</h3>
                  <p className="text-[11px] text-slate-500 font-mono">
                    Job: {selectedJob.id} • Epoch {selectedJob.current_epoch}/{selectedJob.total_epochs} • Device: {selectedJob.device}
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <span
                    className={`text-[10px] font-bold uppercase px-2.5 py-0.5 rounded-full border ${
                      selectedJob.status === 'completed'
                        ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                        : selectedJob.status === 'running'
                        ? 'bg-amber-50 text-amber-700 border-amber-200'
                        : 'bg-rose-50 text-rose-700 border-rose-200'
                    }`}
                  >
                    {selectedJob.status}
                  </span>
                  {selectedJob.status === 'running' && (
                    <button
                      onClick={() => handleStopJob(selectedJob.id)}
                      className="px-2.5 py-1 rounded-lg bg-rose-50 text-rose-700 border border-rose-200 text-xs font-semibold flex items-center gap-1 hover:bg-rose-100"
                    >
                      <Square className="w-3 h-3" /> Stop
                    </button>
                  )}
                </div>
              </div>

              {/* Progress Bar */}
              <div>
                <div className="flex justify-between text-[11px] text-slate-600 mb-1 font-mono">
                  <span>Convergence Progress</span>
                  <span>{selectedJob.progress}%</span>
                </div>
                <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-teal-600 transition-all duration-300"
                    style={{ width: `${selectedJob.progress}%` }}
                  />
                </div>
              </div>

              {selectedJob.error_message && (
                <div className="p-3 rounded-lg bg-rose-50 border border-rose-200 text-xs text-rose-700">
                  {selectedJob.error_message}
                </div>
              )}

              {renderLossChart(selectedJob)}

              {selectedJob.loss_history.length > 0 && (
                <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-xs">
                  {(() => {
                    const last = selectedJob.loss_history[selectedJob.loss_history.length - 1];
                    const linkedModel = models.find((m) => m.id === selectedJob.model_id);
                    const bestVal = linkedModel?.metrics?.best_val_loss;
                    const bestEp = linkedModel?.metrics?.best_epoch;
                    return (
                      <>
                        <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-200">
                          <div className="text-[10px] text-slate-500">Generator Loss</div>
                          <div className="font-bold font-mono text-teal-700">{last.g_loss}</div>
                        </div>
                        <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-200">
                          <div className="text-[10px] text-slate-500">Discriminator Loss</div>
                          <div className="font-bold font-mono text-amber-700">{last.d_loss}</div>
                        </div>
                        <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-200">
                          <div className="text-[10px] text-slate-500">AE / Cond Loss</div>
                          <div className="font-bold font-mono text-indigo-700">
                            {last.ae_loss ?? 'N/A'}
                          </div>
                        </div>
                        <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-200">
                          <div className="text-[10px] text-slate-500">Validation Loss</div>
                          <div className="font-bold font-mono text-emerald-700">
                            {bestVal !== undefined
                              ? `${bestVal}${bestEp ? ` (ep ${bestEp})` : ''}`
                              : last.val_loss ?? 'N/A'}
                          </div>
                        </div>
                        <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-200">
                          <div className="text-[10px] text-slate-500">Privacy (Achieved / Target)</div>
                          {(() => {
                            const tgtEps =
                              linkedModel?.privacy_config?.target_epsilon ??
                              linkedModel?.metrics?.target_epsilon;
                            const achEps = last.epsilon;
                            const dpOn =
                              linkedModel?.privacy_config?.dp_enabled ?? achEps !== null;
                            const ok =
                              !dpOn ||
                              (achEps !== null &&
                                tgtEps !== undefined &&
                                tgtEps !== null &&
                                achEps <= tgtEps);
                            return (
                              <div
                                className={`font-bold font-mono ${
                                  ok ? 'text-emerald-700' : 'text-rose-700'
                                }`}
                              >
                                {dpOn && achEps !== null
                                  ? `ε=${achEps}${tgtEps ? ` / ≤${tgtEps}` : ''}`
                                  : 'DP Off'}
                              </div>
                            );
                          })()}
                        </div>
                        {(last.grad_norm_d !== undefined && last.grad_norm_d !== null) && (
                          <div className="col-span-2 sm:col-span-5 px-3 py-2 rounded-lg bg-slate-50 border border-slate-200 text-[11px] font-mono text-slate-600 flex flex-wrap gap-4">
                            <span>||∇D||: {last.grad_norm_d}</span>
                            <span>||∇G||: {last.grad_norm_g ?? '—'}</span>
                            <span>σ_DP: {last.noise_multiplier ?? 0}</span>
                            <span>Clip C: {last.clip_norm ?? '—'}</span>
                            <span>LR: {last.lr ?? learningRate}</span>
                          </div>
                        )}
                      </>
                    );
                  })()}
                </div>
              )}
            </div>
          ) : (
            <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs">
              <EmptyState
                icon={Cpu}
                badge="Compute Idle"
                title="No Model Training Runs Yet"
                description="Select a dataset on the left and start a MedGAN or X-Ray DCGAN training run to monitor live adversarial losses and differential privacy budgets."
              />
            </div>
          )}

          {/* Jobs History */}
          {jobs.length > 0 && (
            <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs">
              <h3 className="text-sm font-bold text-slate-900 mb-3">Training History & Checkpoints</h3>
              <div className="divide-y divide-slate-100 text-xs">
                {jobs.map((job) => (
                  <div
                    key={job.id}
                    onClick={() => setSelectedJob(job)}
                    className={`py-2.5 px-2 rounded-lg flex items-center justify-between cursor-pointer hover:bg-slate-50 ${
                      selectedJob?.id === job.id ? 'bg-teal-50/50' : ''
                    }`}
                  >
                    <div className="flex items-center gap-2.5">
                      <CheckCircle2
                        className={`w-4 h-4 ${
                          job.status === 'completed'
                            ? 'text-emerald-600'
                            : job.status === 'running'
                            ? 'text-amber-500'
                            : 'text-slate-400'
                        }`}
                      />
                      <div>
                        <div className="font-semibold text-slate-800">{job.title}</div>
                        <div className="text-[11px] text-slate-500 font-mono">
                          {job.model_type} • {job.current_epoch}/{job.total_epochs} epochs
                        </div>
                      </div>
                    </div>
                    <span className="font-mono text-slate-600">{job.progress}%</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
