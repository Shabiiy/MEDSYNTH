import React, { useCallback, useEffect, useState } from 'react';
import {
  ShieldCheck,
  Lock,
  Fingerprint,
  FileCheck,
  CheckCircle2,
  AlertTriangle,
  RefreshCw,
  TrendingUp,
} from 'lucide-react';
import { api } from '../services/api';
import type { EpsilonSweepRow, EvaluationResponse } from '../types/api';
import { EmptyState } from '../components/EmptyState';

interface PrivacyAnalysisPageProps {
  sharedEvalId?: string;
  onSelectSharedEvalId?: (id: string) => void;
}

export const PrivacyAnalysisPage: React.FC<PrivacyAnalysisPageProps> = ({
  sharedEvalId,
  onSelectSharedEvalId,
}) => {
  const [evaluations, setEvaluations] = useState<EvaluationResponse[]>([]);
  const [selectedEval, setSelectedEval] = useState<EvaluationResponse | null>(null);
  const [sweepRows, setSweepRows] = useState<EpsilonSweepRow[]>([]);

  const loadEvaluations = useCallback(async () => {
    const [res, sweepRes] = await Promise.all([
      api.listEvaluations(),
      api.getEpsilonSweep(),
    ]);
    if (res.data) {
      setEvaluations(res.data);
      setSelectedEval((prev) => {
        const chosen =
          (sharedEvalId && res.data?.find((e) => e.id === sharedEvalId)) ||
          (prev && res.data?.find((e) => e.id === prev.id)) ||
          res.data?.[0] ||
          null;
        if (chosen && !sharedEvalId) {
          onSelectSharedEvalId?.(chosen.id);
        }
        return chosen;
      });
    }
    if (sweepRes.data?.available) {
      setSweepRows(sweepRes.data.rows);
    }
  }, [sharedEvalId, onSelectSharedEvalId]);

  useEffect(() => {
    loadEvaluations();
  }, [loadEvaluations]);

  const priv = selectedEval?.privacy_metrics;
  const budgetOk =
    priv == null
      ? true
      : priv.budget_satisfied !== undefined
      ? priv.budget_satisfied
      : !priv.dp_enabled ||
        (priv.achieved_epsilon != null &&
          priv.target_epsilon != null &&
          priv.achieved_epsilon <= priv.target_epsilon);

  const tabSweep = sweepRows.filter((r) => r.modality === 'tabular');
  const imgSweep = sweepRows.filter((r) => r.modality === 'imaging');

  const renderTradeoffChart = (rows: EpsilonSweepRow[], title: string) => {
    if (rows.length === 0) return null;
    const width = 520;
    const height = 180;
    const padX = 44;
    const padY = 26;
    const plotW = width - padX * 2;
    const plotH = height - padY * 2;

    const toCoord = (idx: number, valStr: string, scalePct = false) => {
      const vNum = parseFloat(valStr || '0');
      const norm = Math.max(0, Math.min(1, scalePct ? vNum / 100.0 : vNum));
      const x = rows.length === 1 ? width / 2 : padX + (idx / (rows.length - 1)) * plotW;
      const y = height - padY - norm * plotH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    };

    const tstrPath = `M ${rows.map((r, i) => toCoord(i, r.tstr_accuracy, false)).join(' L ')}`;
    const ksPath = rows[0].ks_pass_rate_pct
      ? `M ${rows.map((r, i) => toCoord(i, r.ks_pass_rate_pct, true)).join(' L ')}`
      : null;
    const maePath = rows[0].correlation_mae
      ? `M ${rows.map((r, i) => toCoord(i, r.correlation_mae, false)).join(' L ')}`
      : null;
    const ssimPath = rows[0].ssim_mean
      ? `M ${rows.map((r, i) => toCoord(i, r.ssim_mean, false)).join(' L ')}`
      : null;

    return (
      <div className="p-4 rounded-xl bg-slate-50 border border-slate-200 space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="font-bold text-slate-800">{title}</span>
          <div className="flex items-center gap-3 text-[10px] font-medium">
            <span className="flex items-center gap-1 text-teal-700">
              <span className="w-2.5 h-0.5 bg-teal-600 inline-block" /> TSTR Acc
            </span>
            {ksPath && (
              <span className="flex items-center gap-1 text-indigo-700">
                <span className="w-2.5 h-0.5 bg-indigo-500 inline-block" /> KS Pass Rate
              </span>
            )}
            {maePath && (
              <span className="flex items-center gap-1 text-amber-700">
                <span className="w-2.5 h-0.5 bg-amber-500 inline-block" /> Corr MAE
              </span>
            )}
            {ssimPath && (
              <span className="flex items-center gap-1 text-emerald-700">
                <span className="w-2.5 h-0.5 bg-emerald-600 inline-block" /> SSIM
              </span>
            )}
          </div>
        </div>
        <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-44 overflow-visible">
          <line x1={padX} y1={height - padY} x2={width - padX} y2={height - padY} stroke="#cbd5e1" strokeWidth="1" />
          <line x1={padX} y1={padY} x2={padX} y2={height - padY} stroke="#cbd5e1" strokeWidth="1" />
          <path d={tstrPath} fill="none" stroke="#0d9488" strokeWidth="2.3" />
          {ksPath && <path d={ksPath} fill="none" stroke="#6366f1" strokeWidth="2" />}
          {maePath && <path d={maePath} fill="none" stroke="#f59e0b" strokeWidth="2" strokeDasharray="4 2" />}
          {ssimPath && <path d={ssimPath} fill="none" stroke="#059669" strokeWidth="2" />}
          {rows.map((r, i) => {
            const x = rows.length === 1 ? width / 2 : padX + (i / (rows.length - 1)) * plotW;
            return (
              <text key={r.epsilon_setting} x={x} y={height - 6} textAnchor="middle" fontSize="10" fill="#475569">
                {r.epsilon_setting}
              </text>
            );
          })}
        </svg>
      </div>
    );
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-2">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-lg bg-teal-50 border border-teal-200 text-teal-700 flex items-center justify-center">
              <ShieldCheck className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-lg font-bold text-slate-900">
                  Privacy &amp; Differential Privacy Auditing
                </h2>
                <span className="text-[11px] font-semibold uppercase px-2 py-0.5 rounded-full bg-teal-50 text-teal-700 border border-teal-200">
                  Run: {selectedEval?.id ?? 'None'}
                </span>
              </div>
              <p className="text-xs text-slate-500">
                Strict DP-SGD (ε, δ) budget enforcement, Membership Inference Attack (MIA) AUC, and DCR/NNDR audit
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {evaluations.length > 0 && (
              <select
                value={selectedEval?.id ?? ''}
                onChange={(e) => {
                  const found = evaluations.find((ev) => ev.id === e.target.value) ?? null;
                  setSelectedEval(found);
                  if (found) onSelectSharedEvalId?.(found.id);
                }}
                className="px-3 py-1.5 rounded-lg border border-slate-200 text-xs bg-white"
              >
                {evaluations.map((ev) => (
                  <option key={ev.id} value={ev.id}>
                    {ev.id} ({ev.modality})
                  </option>
                ))}
              </select>
            )}
            <button
              onClick={loadEvaluations}
              className="px-3 py-1.5 text-xs font-medium text-slate-600 bg-slate-50 hover:bg-slate-100 rounded-lg border border-slate-200 flex items-center gap-1.5"
            >
              <RefreshCw className="w-3.5 h-3.5" /> Refresh
            </button>
          </div>
        </div>
      </div>

      {/* Differential Privacy & MIA Metric Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs">
          <div className="flex items-center gap-2 mb-2">
            <Lock className="w-4 h-4 text-teal-600" />
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-900">
              Epsilon (ε) Privacy Budget
            </h3>
          </div>
          <p className="text-xs text-slate-500 mb-3 leading-relaxed">
            Rényi Differential Privacy (RDP) accounting across all training steps touching real patient records.
          </p>
          <div className="p-3 bg-slate-50 rounded-lg border border-slate-200 text-xs text-slate-700 space-y-1">
            <div className="flex justify-between">
              <span className="text-slate-500">Achieved ε:</span>
              <span className={`font-bold font-mono ${budgetOk ? 'text-teal-700' : 'text-rose-700'}`}>
                {priv ? (priv.dp_enabled ? `ε = ${priv.achieved_epsilon}` : 'DP Disabled') : 'Pending'}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">Target Cap / δ:</span>
              <span className="font-mono text-slate-600">
                {priv ? (priv.dp_enabled ? `≤ ${priv.target_epsilon ?? '—'} (δ=${priv.delta ?? '1e-5'})` : 'Unbounded') : '—'}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">Budget Check:</span>
              <span className={`font-semibold ${budgetOk ? 'text-emerald-700' : 'text-rose-700'}`}>
                {priv ? (priv.dp_enabled ? (budgetOk ? 'Achieved ≤ Target' : 'Exceeded Target') : 'Non-DP Run') : '—'}
              </span>
            </div>
          </div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs">
          <div className="flex items-center gap-2 mb-2">
            <Fingerprint className="w-4 h-4 text-teal-600" />
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-900">
              DCR, NNDR &amp; MIA Defense
            </h3>
          </div>
          <p className="text-xs text-slate-500 mb-3 leading-relaxed">
            Nearest-neighbor distance ratios and Membership Inference Attack AUC (≈ 0.50 indicates random guessing).
          </p>
          <div className="p-3 bg-slate-50 rounded-lg border border-slate-200 text-xs text-slate-700 space-y-1">
            <div className="flex justify-between">
              <span className="text-slate-500">Mean DCR / NNDR:</span>
              <span className="font-bold text-teal-700 font-mono">
                {priv ? `${priv.mean_dcr} / ${priv.nndr_mean}` : 'Pending'}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">MIA (DCR / Disc AUC):</span>
              <span className="font-mono font-semibold text-slate-800">
                {priv
                  ? `${priv.mia_dcr_auc ?? 'N/A'} / ${priv.mia_disc_auc ?? 'N/A'}`
                  : '—'}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">Exact Matches:</span>
              <span className="font-mono text-slate-700">
                {priv ? `${priv.exact_match_count} (within threshold)` : '—'}
              </span>
            </div>
          </div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs">
          <div className="flex items-center gap-2 mb-2">
            <FileCheck className="w-4 h-4 text-teal-600" />
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-900">
              Strict Audit Verdict
            </h3>
          </div>
          <p className="text-xs text-slate-500 mb-3 leading-relaxed">
            {priv?.privacy_summary ||
              'Evaluated strictly against target ε budget, exact-match copy count, and DCR/NNDR distance thresholds.'}
          </p>
          <div className="p-3 bg-slate-50 rounded-lg border border-slate-200 text-xs text-slate-700 space-y-1">
            <div className="flex justify-between">
              <span className="text-slate-500">Min DCR / MIA Verdict:</span>
              <span className="font-mono font-bold text-slate-800">
                {priv ? `${priv.min_dcr} • ${priv.mia_status ?? 'N/A'}` : '—'}
              </span>
            </div>
            <div className="flex justify-between items-center">
              <span className="text-slate-500">Compliance Verdict:</span>
              <span
                className={`font-semibold flex items-center gap-1 ${
                  priv?.compliance_status === 'DP-Verified & Safe'
                    ? 'text-emerald-700'
                    : priv?.compliance_status?.includes('Exceeded') || priv?.compliance_status?.includes('Risk')
                    ? 'text-rose-700'
                    : 'text-amber-700'
                }`}
              >
                {priv?.compliance_status === 'DP-Verified & Safe' ? (
                  <CheckCircle2 className="w-3.5 h-3.5" />
                ) : (
                  <AlertTriangle className="w-3.5 h-3.5" />
                )}
                {priv ? priv.compliance_status : 'Engine Ready'}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Privacy–Utility Trade-off Panel (ε-Sweep) */}
      <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs space-y-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <TrendingUp className="w-4 h-4 text-teal-600" />
            <div>
              <h3 className="text-sm font-bold text-slate-900">Privacy–Utility Trade-off (ε-Sweep Experiment)</h3>
              <p className="text-xs text-slate-500">
                Evaluated across No-DP baseline and ε ∈ &#123;8.0, 3.0, 1.5, 1.0&#125; from{' '}
                <code className="font-mono">/results/epsilon_sweep.csv</code>
              </p>
            </div>
          </div>
        </div>

        {sweepRows.length > 0 ? (
          <div className="space-y-4">
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              {renderTradeoffChart(tabSweep, 'Tabular (PIMA Diabetes): ε vs TSTR, KS Pass & Corr MAE')}
              {renderTradeoffChart(imgSweep, 'Imaging (Chest X-Ray): ε vs TSTR & SSIM')}
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                  <tr>
                    <th className="px-3 py-2 font-semibold">Modality</th>
                    <th className="px-3 py-2 font-semibold">Setting</th>
                    <th className="px-3 py-2 font-semibold">Achieved / Target ε</th>
                    <th className="px-3 py-2 font-semibold">TSTR Acc</th>
                    <th className="px-3 py-2 font-semibold">KS Pass / SSIM</th>
                    <th className="px-3 py-2 font-semibold">Corr MAE / FID</th>
                    <th className="px-3 py-2 font-semibold">MIA DCR AUC</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono text-[11px]">
                  {sweepRows.map((r, idx) => (
                    <tr key={`${r.modality}-${r.epsilon_setting}-${idx}`}>
                      <td className="px-3 py-2 font-sans font-semibold text-slate-800">{r.modality}</td>
                      <td className="px-3 py-2">{r.epsilon_setting}</td>
                      <td className="px-3 py-2 text-teal-700">
                        {r.epsilon_achieved || '∞'} / {r.epsilon_target || '∞'}
                      </td>
                      <td className="px-3 py-2 font-bold">{r.tstr_accuracy}</td>
                      <td className="px-3 py-2">
                        {r.modality === 'tabular' ? `${r.ks_pass_rate_pct}%` : r.ssim_mean}
                      </td>
                      <td className="px-3 py-2">
                        {r.modality === 'tabular' ? r.correlation_mae : r.fid_score}
                      </td>
                      <td className="px-3 py-2">{r.mia_dcr_auc || 'N/A'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : (
          <div className="p-4 rounded-lg bg-slate-50 border border-slate-200 text-xs text-slate-500">
            Run <code className="font-mono">python scripts/run_epsilon_sweep.py</code> to populate{' '}
            <code className="font-mono">/results/epsilon_sweep.csv</code> and render trade-off curves.
          </div>
        )}
      </div>

      {/* Audit Trail */}
      <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs">
        <h3 className="text-sm font-bold text-slate-900 mb-3">Privacy Audit Trail</h3>
        {evaluations.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                <tr>
                  <th className="px-3 py-2 font-semibold">Evaluation ID</th>
                  <th className="px-3 py-2 font-semibold">Modality</th>
                  <th className="px-3 py-2 font-semibold">Achieved / Target ε</th>
                  <th className="px-3 py-2 font-semibold">Mean DCR</th>
                  <th className="px-3 py-2 font-semibold">NNDR</th>
                  <th className="px-3 py-2 font-semibold">MIA DCR AUC</th>
                  <th className="px-3 py-2 font-semibold">Exact Matches</th>
                  <th className="px-3 py-2 font-semibold">Verdict</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono text-[11px]">
                {evaluations.map((ev) => {
                  const pm = ev.privacy_metrics;
                  const strictOk =
                    pm.compliance_status === 'DP-Verified & Safe';
                  return (
                    <tr
                      key={ev.id}
                      onClick={() => setSelectedEval(ev)}
                      className={`cursor-pointer hover:bg-slate-50 ${
                        selectedEval?.id === ev.id ? 'bg-teal-50/40' : ''
                      }`}
                    >
                      <td className="px-3 py-2 text-slate-800">{ev.id}</td>
                      <td className="px-3 py-2 font-sans">{ev.modality}</td>
                      <td className="px-3 py-2 text-teal-700">
                        {pm.dp_enabled ? `${pm.achieved_epsilon} / ≤${pm.target_epsilon ?? '—'}` : 'Off'}
                      </td>
                      <td className="px-3 py-2">{pm.mean_dcr}</td>
                      <td className="px-3 py-2">{pm.nndr_mean}</td>
                      <td className="px-3 py-2">{pm.mia_dcr_auc ?? 'N/A'}</td>
                      <td className="px-3 py-2">{pm.exact_match_count}</td>
                      <td
                        className={`px-3 py-2 font-sans font-semibold ${
                          strictOk ? 'text-emerald-700' : 'text-amber-700'
                        }`}
                      >
                        {pm.compliance_status}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState
            icon={ShieldCheck}
            badge="Audit Engine Active"
            title="No Privacy Audits Recorded Yet"
            description="Run an evaluation on any generated synthetic cohort in Evaluation & Validation to populate mathematical DP-SGD, MIA AUC, and DCR/NNDR privacy metrics here."
          />
        )}
      </div>
    </div>
  );
};
