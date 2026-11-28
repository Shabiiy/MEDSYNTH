import React, { useCallback, useEffect, useState } from 'react';
import {
  BarChart3,
  Target,
  Play,
  RefreshCw,
  CheckCircle2,
  AlertTriangle,
  ShieldCheck,
} from 'lucide-react';
import { api } from '../services/api';
import type {
  ClassifierSplitMetrics,
  EvaluationResponse,
  GeneratedCohortResponse,
  KSColumnResult,
  ModelEvaluationSplits,
} from '../types/api';
import { EmptyState } from '../components/EmptyState';

type RegimeKey = 'trtr' | 'tstr' | 'augmented';

interface EvaluationValidationPageProps {
  sharedEvalId?: string;
  onSelectSharedEvalId?: (id: string) => void;
}

export const EvaluationValidationPage: React.FC<EvaluationValidationPageProps> = ({
  sharedEvalId,
  onSelectSharedEvalId,
}) => {
  const [cohorts, setCohorts] = useState<GeneratedCohortResponse[]>([]);
  const [evaluations, setEvaluations] = useState<EvaluationResponse[]>([]);
  const [selectedCohortId, setSelectedCohortId] = useState<string>('');
  const [targetColumn, setTargetColumn] = useState<string>('');
  const [activeEval, setActiveEval] = useState<EvaluationResponse | null>(null);
  const [activeRegime, setActiveRegime] = useState<RegimeKey>('tstr');
  const [baselines, setBaselines] = useState<Record<string, string>[]>([]);
  const [imgMultiseed, setImgMultiseed] = useState<Record<string, string>[]>([]);
  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    const [cRes, eRes, bRes, iRes] = await Promise.all([
      api.listGeneratedCohorts(),
      api.listEvaluations(),
      api.getTabularBaselines(),
      api.getImagingMultiseed(),
    ]);
    if (cRes.data) {
      setCohorts(cRes.data);
      if (cRes.data.length > 0 && !selectedCohortId) {
        setSelectedCohortId(cRes.data[0].id);
      }
    }
    if (eRes.data) {
      setEvaluations(eRes.data);
      if (eRes.data.length > 0) {
        const preferred =
          (sharedEvalId && eRes.data.find((e) => e.id === sharedEvalId)) ||
          activeEval ||
          eRes.data[0];
        if (!activeEval || (sharedEvalId && activeEval.id !== preferred.id)) {
          setActiveEval(preferred);
        }
        if (!sharedEvalId && preferred) {
          onSelectSharedEvalId?.(preferred.id);
        }
      }
    }
    if (bRes.data?.available) {
      setBaselines(bRes.data.rows);
    }
    if (iRes.data?.available) {
      setImgMultiseed(iRes.data.rows);
    }
  }, [selectedCohortId, activeEval, sharedEvalId, onSelectSharedEvalId]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const handleRunValidation = async () => {
    if (!selectedCohortId) {
      setError('Generate a synthetic cohort first.');
      return;
    }
    setError(null);
    setIsRunning(true);
    const res = await api.runEvaluation(selectedCohortId, targetColumn.trim() || undefined);
    setIsRunning(false);
    if (res.error) {
      setError(res.error);
      return;
    }
    if (res.data) {
      setActiveEval(res.data);
      onSelectSharedEvalId?.(res.data.id);
      await loadData();
    }
  };

  const stat = activeEval?.statistical_metrics;
  const util = activeEval?.utility_metrics;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-4">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-lg bg-teal-50 border border-teal-200 text-teal-700 flex items-center justify-center">
              <BarChart3 className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-lg font-bold text-slate-900">Evaluation & Statistical Validation</h2>
                <span className="text-[11px] font-semibold uppercase px-2 py-0.5 rounded-full bg-teal-50 text-teal-700 border border-teal-200">
                  Phase 4: Clinical Utility
                </span>
              </div>
              <p className="text-xs text-slate-500">
                Two-sample KS tests, correlation fidelity, TSTR downstream clinical utility, and SSIM/FID
              </p>
            </div>
          </div>
          <button
            onClick={loadData}
            className="px-3 py-1.5 text-xs font-medium text-slate-600 bg-slate-50 hover:bg-slate-100 rounded-lg border border-slate-200 flex items-center gap-1.5"
          >
            <RefreshCw className="w-3.5 h-3.5" /> Refresh
          </button>
        </div>

        {/* Runner Bar */}
        <div className="grid grid-cols-1 sm:grid-cols-4 gap-3 items-end pt-3 border-t border-slate-100 text-xs">
          <div className="sm:col-span-2">
            <label className="block font-semibold text-slate-700 mb-1">Synthetic Cohort</label>
            <select
              value={selectedCohortId}
              onChange={(e) => setSelectedCohortId(e.target.value)}
              className="w-full px-3 py-2 rounded-lg border border-slate-200 bg-white"
            >
              {cohorts.length === 0 && <option value="">No synthetic cohorts available</option>}
              {cohorts.map((c) => (
                <option key={c.id} value={c.id}>
                  [{c.modality}] {c.name} ({c.sample_count} samples)
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block font-semibold text-slate-700 mb-1">
              Target Column (Optional, Tabular)
            </label>
            <input
              type="text"
              value={targetColumn}
              onChange={(e) => setTargetColumn(e.target.value)}
              placeholder="Auto-detect (e.g. diabetes)"
              className="w-full px-3 py-2 rounded-lg border border-slate-200"
            />
          </div>
          <button
            onClick={handleRunValidation}
            disabled={isRunning || cohorts.length === 0}
            className="px-4 py-2 rounded-lg bg-teal-700 hover:bg-teal-800 disabled:opacity-50 text-white font-semibold flex items-center justify-center gap-1.5"
          >
            {isRunning ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
            {isRunning ? 'Evaluating...' : 'Run Validation Suite'}
          </button>
        </div>

        {error && (
          <div className="mt-3 p-3 rounded-lg bg-rose-50 border border-rose-200 text-rose-700 text-xs flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </div>

      {/* Results View */}
      {activeEval ? (
        <div className="space-y-6">
          {/* Summary KPI Row */}
          <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
            <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-xs">
              <div className="text-[11px] font-semibold uppercase text-slate-500">Composite Score</div>
              <div className="text-2xl font-bold font-mono text-teal-700 mt-1">
                {activeEval.overall_score} / 100
              </div>
              <div className="text-[11px] text-slate-500 mt-0.5">Modality: {activeEval.modality}</div>
            </div>

            {activeEval.modality === 'tabular' ? (
              <>
                <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-xs">
                  <div className="text-[11px] font-semibold uppercase text-slate-500">KS Pass (Raw / BH FDR)</div>
                  <div className="text-2xl font-bold font-mono text-slate-900 mt-1">
                    {stat?.ks_pass_rate_pct ?? 0}% / {stat?.ks_pass_rate_bh_pct ?? stat?.ks_pass_rate_pct ?? 0}%
                  </div>
                  <div className="text-[11px] text-slate-500 mt-0.5">
                    Mean p: {stat?.mean_ks_p_value ?? 0} • Wasserstein: {stat?.mean_wasserstein_distance ?? 'N/A'}
                  </div>
                </div>
                <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-xs">
                  <div className="text-[11px] font-semibold uppercase text-slate-500">Corr MAE / C2ST</div>
                  <div className="text-2xl font-bold font-mono text-slate-900 mt-1">
                    {stat?.correlation_mae ?? 0} / {stat?.c2st?.available ? `${(stat.c2st.accuracy * 100).toFixed(1)}%` : 'N/A'}
                  </div>
                  <div className="text-[11px] text-slate-500 mt-0.5">
                    {stat?.c2st?.available ? stat.c2st.interpretation : 'Lower Corr MAE; C2ST ~50% ideal'}
                  </div>
                </div>
                <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-xs">
                  <div className="text-[11px] font-semibold uppercase text-slate-500">Clinical Utility (TSTR)</div>
                  <div className="text-2xl font-bold font-mono text-emerald-700 mt-1">
                    {util?.available ? `${util.utility_retention_pct}%` : 'N/A'}
                  </div>
                  <div className="text-[11px] text-slate-500 mt-0.5">
                    Cat JSD: {stat?.mean_categorical_jsd !== null && stat?.mean_categorical_jsd !== undefined ? stat.mean_categorical_jsd : 'N/A'} • {util?.target_column ?? ''}
                  </div>
                </div>
              </>
            ) : (
              <>
                <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-xs">
                  <div className="text-[11px] font-semibold uppercase text-slate-500">NN-SSIM Index</div>
                  <div className="text-2xl font-bold font-mono text-slate-900 mt-1">
                    {stat?.ssim_mean ?? 0}
                  </div>
                  <div className="text-[11px] text-slate-500 mt-0.5">
                    ± {stat?.ssim_std ?? 0} • {stat?.images_evaluated ?? 0} imgs (Nearest-Real Neighbor)
                  </div>
                </div>
                <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-xs">
                  <div className="text-[11px] font-semibold uppercase text-slate-500">FID Proxy Score</div>
                  <div className="text-2xl font-bold font-mono text-slate-900 mt-1">
                    {stat?.fid_score ?? 0}
                  </div>
                  <div className="text-[11px] text-slate-500 mt-0.5">
                    Diversity MS-SSIM: {stat?.intraclass_ms_ssim ?? 'N/A'} ({stat?.diversity_status ?? 'Checked'})
                  </div>
                </div>
                <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-xs">
                  <div className="text-[11px] font-semibold uppercase text-slate-500">Imaging TSTR &amp; C2ST</div>
                  <div className="text-2xl font-bold font-mono text-emerald-700 mt-1">
                    {util?.available && util?.tstr ? `${(util.tstr.accuracy * 100).toFixed(1)}%` : 'N/A'}
                  </div>
                  <div className="text-[11px] text-slate-500 mt-0.5">
                    C2ST: {stat?.c2st?.available ? `${(stat.c2st.accuracy * 100).toFixed(1)}%` : '—'} • P/R: {stat?.generative_precision ?? '—'}/{stat?.generative_recall ?? '—'}
                  </div>
                </div>
              </>
            )}
          </div>

          {/* Composite Score Formula & Weights Documentation */}
          <div className="bg-slate-50 border border-slate-200 rounded-xl px-4 py-3 text-xs text-slate-700 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <span className="font-bold text-slate-900">Composite Score Formula: </span>
              <span className="font-mono text-[11px]">
                {stat?.composite_formula ??
                  (activeEval.modality === 'tabular'
                    ? '0.35 * Statistical Fidelity + 0.40 * Utility Retention + 0.25 * Privacy Compliance'
                    : '0.50 * Visual Structure (70*NN-SSIM + max(0, 30-FID)) + 0.50 * Imaging TSTR Accuracy (%)')}
              </span>
            </div>
            {stat?.c2st?.available && (
              <div className="text-[11px] font-mono px-2.5 py-1 rounded bg-white border border-slate-200 shrink-0">
                C2ST Real vs Syn: <strong>{(stat.c2st.accuracy * 100).toFixed(1)}%</strong> (AUC {stat.c2st.roc_auc})
              </div>
            )}
          </div>

          {activeEval.modality === 'imaging' && (
            <div className="bg-amber-50/80 border border-amber-200 rounded-xl px-4 py-3 text-xs text-amber-950 space-y-1">
              <div className="font-semibold">
                Benchmark Source: {stat?.source_label ?? 'Simulated Phantom Benchmark'}
                {stat?.is_simulated_phantom !== false && ' — Public Kaggle/NIH chest X-ray archives are not bundled offline'}
              </div>
              <div className="text-[11px] text-amber-900">
                <strong>NN-SSIM:</strong> {stat?.ssim_definition ?? 'Mean SSIM between each synthetic radiograph and its nearest real training neighbor.'}
              </div>
              <div className="text-[11px] text-amber-900">
                <strong>FID Caveat:</strong> {stat?.fid_note ?? 'Proxy 128-dim spatial+gradient Fréchet distance; small samples (N < 500) carry covariance estimation bias.'}
              </div>
            </div>
          )}

          {/* Data Leakage & Split Integrity Card */}
          {util?.available && util.leakage_check && (
            <div className="bg-emerald-50/70 rounded-xl border border-emerald-200 px-5 py-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs">
              <div className="flex items-center gap-2 text-emerald-900 font-semibold">
                <ShieldCheck className="w-4 h-4 text-emerald-700 shrink-0" />
                <span>
                  Zero-Leakage Evaluation Verified — Test Set Unseen During Training &amp; Validation Selection
                </span>
              </div>
              <div className="font-mono text-[11px] text-emerald-800 flex flex-wrap gap-3">
                <span>
                  Train: {util.leakage_check.train_rows ?? util.leakage_check.train_images ?? 0}
                </span>
                <span>
                  Val: {util.leakage_check.val_rows ?? util.leakage_check.val_images ?? 0}
                </span>
                <span>
                  Test: {util.leakage_check.test_rows ?? util.leakage_check.test_images ?? 0}
                </span>
                <span>
                  Overlap: {util.leakage_check.train_test_overlap}
                </span>
              </div>
            </div>
          )}

          {/* Clinical Utility Summary Table (Both Tabular & Imaging) */}
          {util?.available && util.trtr && util.tstr && util.augmented && (
            <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs space-y-5">
              <div>
                <h3 className="text-sm font-bold text-slate-900 mb-1">
                  Clinical Utility Benchmark: Held-Out Test Performance ({util.classifier_name} on &lsquo;{util.target_column}&rsquo;)
                </h3>
                <p className="text-xs text-slate-500">
                  Evaluates whether models trained on real, synthetic, or augmented data generalize to held-out unseen test patients.
                </p>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                    <tr>
                      <th className="px-3 py-2 font-semibold">Training Regime</th>
                      <th className="px-3 py-2 font-semibold">Selected Model</th>
                      <th className="px-3 py-2 font-semibold">Val Acc</th>
                      <th className="px-3 py-2 font-semibold">Test Acc</th>
                      <th className="px-3 py-2 font-semibold">Precision</th>
                      <th className="px-3 py-2 font-semibold">Recall</th>
                      <th className="px-3 py-2 font-semibold">F1 Score</th>
                      <th className="px-3 py-2 font-semibold">ROC-AUC</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono">
                    {(
                      [
                        { key: 'trtr', label: 'TRTR (Train Real Baseline)', fallback: util.trtr },
                        { key: 'tstr', label: 'TSTR (Train Synthetic, Test Real)', fallback: util.tstr },
                        { key: 'augmented', label: 'Augmented (Real + Synthetic)', fallback: util.augmented },
                      ] as const
                    ).map(({ key, label, fallback }) => {
                      const reg = util.regimes?.[key];
                      const testM: ClassifierSplitMetrics = reg?.test ?? fallback;
                      const valAcc = reg?.validation?.accuracy;
                      return (
                        <tr key={key} className={key === 'tstr' ? 'bg-teal-50/40' : ''}>
                          <td className={`px-3 py-2 font-sans font-semibold ${key === 'tstr' ? 'text-teal-800' : 'text-slate-800'}`}>
                            {label}
                          </td>
                          <td className="px-3 py-2 font-sans text-slate-600">
                            {reg?.selected_model ?? util.classifier_name}
                          </td>
                          <td className="px-3 py-2">
                            {valAcc !== undefined ? `${(valAcc * 100).toFixed(2)}%` : 'N/A'}
                          </td>
                          <td className={`px-3 py-2 font-bold ${key === 'tstr' ? 'text-teal-800' : 'text-slate-900'}`}>
                            {(testM.accuracy * 100).toFixed(2)}%
                          </td>
                          <td className="px-3 py-2">{(testM.precision * 100).toFixed(2)}%</td>
                          <td className="px-3 py-2">{(testM.recall * 100).toFixed(2)}%</td>
                          <td className="px-3 py-2">{(testM.f1_score * 100).toFixed(2)}%</td>
                          <td className="px-3 py-2">{testM.roc_auc ?? 'N/A'}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {/* Per-Regime Train / Val / Test Split Breakdown, Confusion Matrix & Candidate Models */}
              {util.regimes && util.regimes[activeRegime] && (() => {
                const regimeData = util.regimes[activeRegime];
                const cm = regimeData.test?.confusion_matrix ?? [];
                const labels =
                  util.class_labels && util.class_labels.length === cm.length
                    ? util.class_labels
                    : cm.map((_, idx) => `Class ${idx}`);
                const modelEntries = Object.entries(regimeData.models ?? {}) as [string, ModelEvaluationSplits][];

                return (
                  <div className="pt-4 border-t border-slate-100 space-y-5">
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                      <div>
                        <h4 className="text-xs font-bold text-slate-900 uppercase tracking-wide">
                          Train vs. Validation vs. Test Breakdown &amp; Candidate Models
                        </h4>
                        <p className="text-[11px] text-slate-500">
                          Models are selected strictly on Validation accuracy; Test metrics come from a single unseen evaluation pass.
                        </p>
                      </div>
                      <div className="flex items-center gap-1.5 bg-slate-100 p-1 rounded-lg text-xs">
                        {(['trtr', 'tstr', 'augmented'] as const).map((rk) => (
                          <button
                            key={rk}
                            onClick={() => setActiveRegime(rk)}
                            className={`px-2.5 py-1 rounded-md font-semibold uppercase transition-colors ${
                              activeRegime === rk
                                ? 'bg-white text-teal-800 shadow-xs'
                                : 'text-slate-600 hover:text-slate-900'
                            }`}
                          >
                            {rk}
                          </button>
                        ))}
                      </div>
                    </div>

                    {/* Train / Val / Test Comparison for Best Model + Confusion Matrix */}
                    <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
                      <div className="lg:col-span-2 grid grid-cols-1 sm:grid-cols-3 gap-3">
                        {(['train', 'validation', 'test'] as const).map((splitName) => {
                          const sm = regimeData[splitName];
                          return (
                            <div
                              key={splitName}
                              className={`rounded-lg border p-3.5 text-xs ${
                                splitName === 'test'
                                  ? 'bg-teal-50/40 border-teal-200'
                                  : 'bg-slate-50/70 border-slate-200'
                              }`}
                            >
                              <div className="flex items-center justify-between mb-2">
                                <span className="font-bold uppercase text-[10px] text-slate-600">
                                  {splitName} Split
                                </span>
                                <span className="font-mono text-[10px] text-slate-500">
                                  {regimeData.selected_model}
                                </span>
                              </div>
                              <div className="text-xl font-bold font-mono text-slate-900">
                                {(sm.accuracy * 100).toFixed(2)}%
                              </div>
                              <div className="mt-2 space-y-0.5 text-[11px] font-mono text-slate-600">
                                <div className="flex justify-between">
                                  <span>Precision:</span>
                                  <span>{(sm.precision * 100).toFixed(2)}%</span>
                                </div>
                                <div className="flex justify-between">
                                  <span>Recall:</span>
                                  <span>{(sm.recall * 100).toFixed(2)}%</span>
                                </div>
                                <div className="flex justify-between">
                                  <span>F1 Score:</span>
                                  <span>{(sm.f1_score * 100).toFixed(2)}%</span>
                                </div>
                                <div className="flex justify-between">
                                  <span>ROC-AUC:</span>
                                  <span>{sm.roc_auc ?? 'N/A'}</span>
                                </div>
                              </div>
                            </div>
                          );
                        })}
                      </div>

                      {/* Held-Out Test Confusion Matrix */}
                      {cm.length > 0 && (
                        <div className="rounded-lg border border-slate-200 p-3.5 bg-white">
                          <div className="text-[10px] font-bold uppercase text-slate-600 mb-2">
                            Test Confusion Matrix ({activeRegime.toUpperCase()})
                          </div>
                          <div className="overflow-x-auto">
                            <table className="w-full text-center text-[11px] font-mono border-collapse">
                              <thead>
                                <tr className="text-slate-500">
                                  <th className="p-1 text-left font-sans text-[10px]">True \ Pred</th>
                                  {labels.map((lbl) => (
                                    <th key={lbl} className="p-1 font-sans truncate max-w-[64px]">
                                      {lbl}
                                    </th>
                                  ))}
                                </tr>
                              </thead>
                              <tbody>
                                {cm.map((rowVals, rIdx) => (
                                  <tr key={labels[rIdx] ?? rIdx} className="border-t border-slate-100">
                                    <td className="p-1 text-left font-sans font-semibold text-slate-700 truncate max-w-[64px]">
                                      {labels[rIdx] ?? rIdx}
                                    </td>
                                    {rowVals.map((cell, cIdx) => (
                                      <td
                                        key={cIdx}
                                        className={`p-1.5 rounded ${
                                          rIdx === cIdx
                                            ? 'bg-emerald-50 text-emerald-800 font-bold'
                                            : 'text-slate-500'
                                        }`}
                                      >
                                        {cell}
                                      </td>
                                    ))}
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        </div>
                      )}
                    </div>

                    {/* All Candidate Models Comparison Table */}
                    {modelEntries.length > 0 && (
                      <div>
                        <div className="text-[11px] font-bold text-slate-700 mb-2">
                          Per-Model Evaluation ({activeRegime.toUpperCase()}) — Unfiltered Candidate Architectures
                        </div>
                        <div className="overflow-x-auto">
                          <table className="w-full text-left text-xs">
                            <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                              <tr>
                                <th className="px-3 py-2 font-semibold">Model Architecture</th>
                                <th className="px-3 py-2 font-semibold">Train Acc</th>
                                <th className="px-3 py-2 font-semibold">Val Acc</th>
                                <th className="px-3 py-2 font-semibold">Test Acc</th>
                                <th className="px-3 py-2 font-semibold">Test Precision</th>
                                <th className="px-3 py-2 font-semibold">Test Recall</th>
                                <th className="px-3 py-2 font-semibold">Test F1</th>
                                <th className="px-3 py-2 font-semibold">Test ROC-AUC</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-100 font-mono text-[11px]">
                              {modelEntries.map(([mName, splits]) => {
                                const isWinner = mName === regimeData.selected_model;
                                return (
                                  <tr key={mName} className={isWinner ? 'bg-teal-50/50' : ''}>
                                    <td className="px-3 py-2 font-sans font-semibold text-slate-800 flex items-center gap-1.5">
                                      <span>{mName}</span>
                                      {isWinner && (
                                        <span className="px-1.5 py-0.5 rounded bg-teal-100 text-teal-800 text-[9px] uppercase font-bold">
                                          Val Best
                                        </span>
                                      )}
                                    </td>
                                    <td className="px-3 py-2">{(splits.train.accuracy * 100).toFixed(2)}%</td>
                                    <td className="px-3 py-2 font-semibold">{(splits.validation.accuracy * 100).toFixed(2)}%</td>
                                    <td className={`px-3 py-2 font-bold ${isWinner ? 'text-teal-800' : 'text-slate-900'}`}>
                                      {(splits.test.accuracy * 100).toFixed(2)}%
                                    </td>
                                    <td className="px-3 py-2">{(splits.test.precision * 100).toFixed(2)}%</td>
                                    <td className="px-3 py-2">{(splits.test.recall * 100).toFixed(2)}%</td>
                                    <td className="px-3 py-2">{(splits.test.f1_score * 100).toFixed(2)}%</td>
                                    <td className="px-3 py-2">{splits.test.roc_auc ?? 'N/A'}</td>
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })()}
            </div>
          )}

          {/* KS + Benjamini-Hochberg + Wasserstein Per-Column Table */}
          {activeEval.modality === 'tabular' && stat?.ks_tests && (
            <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs space-y-4">
              <div>
                <h3 className="text-sm font-bold text-slate-900">
                  Two-Sample KS Distribution Tests (Raw &amp; Benjamini–Hochberg FDR) + Wasserstein Distance
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  Includes multiple-testing adjustment (BH FDR) alongside empirical 1-Wasserstein distance per feature.
                </p>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                    <tr>
                      <th className="px-3 py-2 font-semibold">Feature</th>
                      <th className="px-3 py-2 font-semibold">KS Stat</th>
                      <th className="px-3 py-2 font-semibold">Raw p-val</th>
                      <th className="px-3 py-2 font-semibold">BH Adj p-val</th>
                      <th className="px-3 py-2 font-semibold">Wasserstein</th>
                      <th className="px-3 py-2 font-semibold">Real Mean ± Std</th>
                      <th className="px-3 py-2 font-semibold">Synthetic Mean ± Std</th>
                      <th className="px-3 py-2 font-semibold">Status (BH)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono text-[11px]">
                    {(stat.ks_tests as KSColumnResult[]).map((row) => {
                      const passedBh = row.passed_bh ?? row.passed;
                      return (
                        <tr key={row.column}>
                          <td className="px-3 py-2 font-sans font-semibold text-slate-800">{row.column}</td>
                          <td className="px-3 py-2">{row.ks_statistic}</td>
                          <td className="px-3 py-2">{row.p_value}</td>
                          <td className="px-3 py-2 font-semibold">{row.p_value_bh ?? row.p_value}</td>
                          <td className="px-3 py-2">{row.wasserstein_distance ?? 'N/A'}</td>
                          <td className="px-3 py-2">{row.real_mean} ± {row.real_std}</td>
                          <td className="px-3 py-2">{row.synthetic_mean} ± {row.synthetic_std}</td>
                          <td className="px-3 py-2 font-sans">
                            {passedBh ? (
                              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200 text-[10px] font-semibold">
                                <CheckCircle2 className="w-3 h-3" /> Aligned
                              </span>
                            ) : (
                              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-amber-50 text-amber-700 border border-amber-200 text-[10px] font-semibold">
                                Drift
                              </span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {Array.isArray(stat.categorical_jsd) && stat.categorical_jsd.length > 0 && (
                <div className="pt-3 border-t border-slate-100">
                  <div className="text-[11px] font-bold text-slate-700 mb-2">
                    Categorical &amp; Discrete Jensen–Shannon Divergence (0 = identical, 1 = disjoint)
                  </div>
                  <div className="flex flex-wrap gap-2">
                    {stat.categorical_jsd.map((j: { column: string; js_divergence: number; categories: number }) => (
                      <div key={j.column} className="px-3 py-1.5 rounded-lg bg-slate-50 border border-slate-200 text-[11px] font-mono">
                        <span className="font-sans font-semibold text-slate-800">{j.column}</span> ({j.categories} bins):{' '}
                        <strong className="text-teal-700">{j.js_divergence}</strong>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Tabular Generative Baselines Comparison (MedGAN vs CTGAN vs TVAE) */}
          {activeEval.modality === 'tabular' && baselines.length > 0 && (
            <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs">
              <h3 className="text-sm font-bold text-slate-900 mb-1">
                Generative Synthesizer Baselines (PIMA Diabetes Benchmark, Seed 42)
              </h3>
              <p className="text-xs text-slate-500 mb-3">
                Direct comparison of Non-DP MedGAN, DP-MedGAN (ε ≤ 3.0), CTGAN, and TVAE from{' '}
                <code className="font-mono">/results/tabular_baselines.csv</code>
              </p>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                    <tr>
                      <th className="px-3 py-2 font-semibold">Synthesizer</th>
                      <th className="px-3 py-2 font-semibold">Privacy (ε)</th>
                      <th className="px-3 py-2 font-semibold">TSTR Acc</th>
                      <th className="px-3 py-2 font-semibold">TSTR AUC</th>
                      <th className="px-3 py-2 font-semibold">KS Pass Rate</th>
                      <th className="px-3 py-2 font-semibold">Corr MAE</th>
                      <th className="px-3 py-2 font-semibold">D-Loss Std</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono text-[11px]">
                    {baselines.map((row) => (
                      <tr key={row.model}>
                        <td className="px-3 py-2 font-sans font-semibold text-slate-800">{row.model}</td>
                        <td className="px-3 py-2 text-teal-700">{row.epsilon_achieved}</td>
                        <td className="px-3 py-2 font-bold">{(parseFloat(row.tstr_accuracy || '0') * 100).toFixed(2)}%</td>
                        <td className="px-3 py-2">{row.tstr_auc}</td>
                        <td className="px-3 py-2">{row.ks_pass_rate_pct}%</td>
                        <td className="px-3 py-2">{row.correlation_mae}</td>
                        <td className="px-3 py-2">{row.d_loss_std}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* 5-Seed Imaging Evaluation & Bootstrap 95% CI Table */}
          {activeEval.modality === 'imaging' && imgMultiseed.length > 0 && (
            <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs">
              <h3 className="text-sm font-bold text-slate-900 mb-1">
                5-Seed Imaging Stability &amp; Bootstrap 95% CI (Simulated Phantom Benchmark, N_test=300)
              </h3>
              <p className="text-xs text-slate-500 mb-3">
                Mean ± std accuracy and ROC-AUC across 5 seeds ([42, 7, 13, 21, 99]) on 300 stratified test images (100/class) from{' '}
                <code className="font-mono">/results/imaging_multiseed.csv</code>.
              </p>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                    <tr>
                      <th className="px-3 py-2 font-semibold">Configuration</th>
                      <th className="px-3 py-2 font-semibold">Regime</th>
                      <th className="px-3 py-2 font-semibold">ε Achieved</th>
                      <th className="px-3 py-2 font-semibold">Accuracy (Mean ± Std)</th>
                      <th className="px-3 py-2 font-semibold">95% Bootstrap CI</th>
                      <th className="px-3 py-2 font-semibold">AUC (Mean ± Std)</th>
                      <th className="px-3 py-2 font-semibold">NN-SSIM / MS-SSIM</th>
                      <th className="px-3 py-2 font-semibold">P / R</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono text-[11px]">
                    {imgMultiseed.map((row, idx) => (
                      <tr key={`${row.config}-${row.regime}-${idx}`}>
                        <td className="px-3 py-2 font-sans font-semibold text-slate-800">{row.config}</td>
                        <td className="px-3 py-2 text-slate-700">{row.regime}</td>
                        <td className="px-3 py-2 text-teal-700">{row.achieved_epsilon}</td>
                        <td className="px-3 py-2 font-bold">
                          {(parseFloat(row.acc_mean || '0') * 100).toFixed(2)}% ± {(parseFloat(row.acc_std || '0') * 100).toFixed(2)}%
                        </td>
                        <td className="px-3 py-2">
                          [{(parseFloat(row.acc_ci95_low || '0') * 100).toFixed(1)}%, {(parseFloat(row.acc_ci95_high || '0') * 100).toFixed(1)}%]
                        </td>
                        <td className="px-3 py-2">
                          {row.auc_mean} ± {row.auc_std}
                        </td>
                        <td className="px-3 py-2">
                          {row.nn_ssim} / {row.intraclass_ms_ssim}
                        </td>
                        <td className="px-3 py-2">
                          {row.gen_precision} / {row.gen_recall}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Evaluation History Selector */}
          {evaluations.length > 1 && (
            <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-xs text-xs">
              <div className="font-bold text-slate-800 mb-2">Previous Evaluations</div>
              <div className="flex flex-wrap gap-2">
                {evaluations.map((ev) => (
                  <button
                    key={ev.id}
                    onClick={() => {
                      setActiveEval(ev);
                      onSelectSharedEvalId?.(ev.id);
                    }}
                    className={`px-3 py-1.5 rounded-lg border font-mono ${
                      activeEval.id === ev.id
                        ? 'bg-teal-50 border-teal-300 text-teal-800 font-semibold'
                        : 'bg-slate-50 border-slate-200 text-slate-600'
                    }`}
                  >
                    {ev.id} ({ev.overall_score}/100)
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      ) : (
        <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs">
          <EmptyState
            icon={Target}
            badge="Validation Ready"
            title="No Synthetic Cohorts Evaluated Yet"
            description="Select a generated synthetic cohort above and click Run Validation Suite to compute KS-tests, TSTR clinical utility, or SSIM/FID imaging metrics."
          />
        </div>
      )}
    </div>
  );
};
