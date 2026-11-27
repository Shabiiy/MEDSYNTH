import React, { useCallback, useEffect, useState } from 'react';
import {
  BarChart3,
  Target,
  Play,
  RefreshCw,
  CheckCircle2,
  AlertTriangle,
} from 'lucide-react';
import { api } from '../services/api';
import type {
  EvaluationResponse,
  GeneratedCohortResponse,
  KSColumnResult,
} from '../types/api';
import { EmptyState } from '../components/EmptyState';

export const EvaluationValidationPage: React.FC = () => {
  const [cohorts, setCohorts] = useState<GeneratedCohortResponse[]>([]);
  const [evaluations, setEvaluations] = useState<EvaluationResponse[]>([]);
  const [selectedCohortId, setSelectedCohortId] = useState<string>('');
  const [targetColumn, setTargetColumn] = useState<string>('');
  const [activeEval, setActiveEval] = useState<EvaluationResponse | null>(null);
  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    const [cRes, eRes] = await Promise.all([
      api.listGeneratedCohorts(),
      api.listEvaluations(),
    ]);
    if (cRes.data) {
      setCohorts(cRes.data);
      if (cRes.data.length > 0 && !selectedCohortId) {
        setSelectedCohortId(cRes.data[0].id);
      }
    }
    if (eRes.data) {
      setEvaluations(eRes.data);
      if (eRes.data.length > 0 && !activeEval) {
        setActiveEval(eRes.data[0]);
      }
    }
  }, [selectedCohortId, activeEval]);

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
                  <div className="text-[11px] font-semibold uppercase text-slate-500">Mean KS p-value</div>
                  <div className="text-2xl font-bold font-mono text-slate-900 mt-1">
                    {stat?.mean_ks_p_value ?? 0}
                  </div>
                  <div className="text-[11px] text-slate-500 mt-0.5">
                    Pass Rate: {stat?.ks_pass_rate_pct ?? 0}% (target p &gt; 0.05)
                  </div>
                </div>
                <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-xs">
                  <div className="text-[11px] font-semibold uppercase text-slate-500">Correlation MAE</div>
                  <div className="text-2xl font-bold font-mono text-slate-900 mt-1">
                    {stat?.correlation_mae ?? 0}
                  </div>
                  <div className="text-[11px] text-slate-500 mt-0.5">Lower indicates tighter feature coupling</div>
                </div>
                <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-xs">
                  <div className="text-[11px] font-semibold uppercase text-slate-500">Clinical Utility (TSTR)</div>
                  <div className="text-2xl font-bold font-mono text-emerald-700 mt-1">
                    {util?.available ? `${util.utility_retention_pct}%` : 'N/A'}
                  </div>
                  <div className="text-[11px] text-slate-500 mt-0.5">
                    {util?.available ? `Target: ${util.target_column}` : util?.reason}
                  </div>
                </div>
              </>
            ) : (
              <>
                <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-xs">
                  <div className="text-[11px] font-semibold uppercase text-slate-500">SSIM Index</div>
                  <div className="text-2xl font-bold font-mono text-slate-900 mt-1">
                    {stat?.ssim_mean ?? 0}
                  </div>
                  <div className="text-[11px] text-slate-500 mt-0.5">± {stat?.ssim_std ?? 0} (Target &gt; 0.82)</div>
                </div>
                <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-xs">
                  <div className="text-[11px] font-semibold uppercase text-slate-500">FID Score</div>
                  <div className="text-2xl font-bold font-mono text-slate-900 mt-1">
                    {stat?.fid_score ?? 0}
                  </div>
                  <div className="text-[11px] text-slate-500 mt-0.5">Lower is closer to real radiographs</div>
                </div>
                <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-xs">
                  <div className="text-[11px] font-semibold uppercase text-slate-500">Images Evaluated</div>
                  <div className="text-2xl font-bold font-mono text-slate-900 mt-1">
                    {stat?.images_evaluated ?? 0}
                  </div>
                  <div className="text-[11px] text-slate-500 mt-0.5">64x64 Grayscale Chest X-Rays</div>
                </div>
              </>
            )}
          </div>

          {/* TSTR Benchmark Table */}
          {activeEval.modality === 'tabular' && util?.available && (
            <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs">
              <h3 className="text-sm font-bold text-slate-900 mb-1">
                Clinical Utility Benchmark: TSTR vs. TRTR ({util.classifier_name} on &lsquo;{util.target_column}&rsquo;)
              </h3>
              <p className="text-xs text-slate-500 mb-3">
                Directly evaluates whether diagnostic AI trained solely on synthetic records generalizes to held-out real patients.
              </p>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                    <tr>
                      <th className="px-3 py-2 font-semibold">Training Regime</th>
                      <th className="px-3 py-2 font-semibold">Accuracy</th>
                      <th className="px-3 py-2 font-semibold">F1 Score</th>
                      <th className="px-3 py-2 font-semibold">ROC-AUC</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono">
                    <tr>
                      <td className="px-3 py-2 font-sans font-semibold text-slate-800">TRTR (Train Real, Test Real Baseline)</td>
                      <td className="px-3 py-2">{util.trtr.accuracy}</td>
                      <td className="px-3 py-2">{util.trtr.f1_score}</td>
                      <td className="px-3 py-2">{util.trtr.roc_auc ?? 'N/A'}</td>
                    </tr>
                    <tr className="bg-teal-50/40">
                      <td className="px-3 py-2 font-sans font-semibold text-teal-800">TSTR (Train Synthetic, Test Real)</td>
                      <td className="px-3 py-2 font-bold text-teal-800">{util.tstr.accuracy}</td>
                      <td className="px-3 py-2 font-bold text-teal-800">{util.tstr.f1_score}</td>
                      <td className="px-3 py-2 font-bold text-teal-800">{util.tstr.roc_auc ?? 'N/A'}</td>
                    </tr>
                    <tr>
                      <td className="px-3 py-2 font-sans font-semibold text-slate-800">Augmented (Real + Synthetic, Test Real)</td>
                      <td className="px-3 py-2">{util.augmented.accuracy}</td>
                      <td className="px-3 py-2">{util.augmented.f1_score}</td>
                      <td className="px-3 py-2">{util.augmented.roc_auc ?? 'N/A'}</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* KS Per-Column Table */}
          {activeEval.modality === 'tabular' && stat?.ks_tests && (
            <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs">
              <h3 className="text-sm font-bold text-slate-900 mb-3">
                Two-Sample Kolmogorov-Smirnov (KS) Distribution Tests
              </h3>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                    <tr>
                      <th className="px-3 py-2 font-semibold">Feature</th>
                      <th className="px-3 py-2 font-semibold">KS Stat</th>
                      <th className="px-3 py-2 font-semibold">p-value</th>
                      <th className="px-3 py-2 font-semibold">Real Mean ± Std</th>
                      <th className="px-3 py-2 font-semibold">Synthetic Mean ± Std</th>
                      <th className="px-3 py-2 font-semibold">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono text-[11px]">
                    {(stat.ks_tests as KSColumnResult[]).map((row) => (
                      <tr key={row.column}>
                        <td className="px-3 py-2 font-sans font-semibold text-slate-800">{row.column}</td>
                        <td className="px-3 py-2">{row.ks_statistic}</td>
                        <td className="px-3 py-2">{row.p_value}</td>
                        <td className="px-3 py-2">{row.real_mean} ± {row.real_std}</td>
                        <td className="px-3 py-2">{row.synthetic_mean} ± {row.synthetic_std}</td>
                        <td className="px-3 py-2 font-sans">
                          {row.passed ? (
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
                    onClick={() => setActiveEval(ev)}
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
