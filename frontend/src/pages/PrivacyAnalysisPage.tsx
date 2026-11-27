import React, { useCallback, useEffect, useState } from 'react';
import {
  ShieldCheck,
  Lock,
  Fingerprint,
  FileCheck,
  CheckCircle2,
  RefreshCw,
} from 'lucide-react';
import { api } from '../services/api';
import type { EvaluationResponse } from '../types/api';
import { EmptyState } from '../components/EmptyState';

export const PrivacyAnalysisPage: React.FC = () => {
  const [evaluations, setEvaluations] = useState<EvaluationResponse[]>([]);
  const [selectedEval, setSelectedEval] = useState<EvaluationResponse | null>(null);

  const loadEvaluations = useCallback(async () => {
    const res = await api.listEvaluations();
    if (res.data) {
      setEvaluations(res.data);
      if (res.data.length > 0 && !selectedEval) {
        setSelectedEval(res.data[0]);
      }
    }
  }, [selectedEval]);

  useEffect(() => {
    loadEvaluations();
  }, [loadEvaluations]);

  const priv = selectedEval?.privacy_metrics;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-3">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-lg bg-teal-50 border border-teal-200 text-teal-700 flex items-center justify-center">
              <ShieldCheck className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-lg font-bold text-slate-900">
                  Privacy & Differential Privacy Auditing
                </h2>
                <span className="text-[11px] font-semibold uppercase px-2 py-0.5 rounded-full bg-teal-50 text-teal-700 border border-teal-200">
                  Mathematical Guarantees
                </span>
              </div>
              <p className="text-xs text-slate-500">
                DP-SGD (ε, δ) privacy budget verification, DCR/NNDR distance checks, and memorization defense
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {evaluations.length > 0 && (
              <select
                value={selectedEval?.id ?? ''}
                onChange={(e) =>
                  setSelectedEval(evaluations.find((ev) => ev.id === e.target.value) ?? null)
                }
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

      {/* Differential Privacy Metrics */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs">
          <div className="flex items-center gap-2 mb-2">
            <Lock className="w-4 h-4 text-teal-600" />
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-900">
              Epsilon (ε) Privacy Loss
            </h3>
          </div>
          <p className="text-xs text-slate-500 mb-3 leading-relaxed">
            Computed via Rényi Differential Privacy (RDP) moments accounting over DP-SGD discriminator updates.
          </p>
          <div className="p-3 bg-slate-50 rounded-lg border border-slate-200 text-xs text-slate-700 space-y-1">
            <div className="flex justify-between">
              <span className="text-slate-500">Achieved ε:</span>
              <span className="font-bold text-teal-700 font-mono">
                {priv ? (priv.dp_enabled ? `ε = ${priv.achieved_epsilon}` : 'DP Off') : 'Pending'}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">Target / δ:</span>
              <span className="font-mono text-slate-600">
                {priv ? `≤ ${priv.target_epsilon ?? '—'} (δ=${priv.delta ?? '1e-5'})` : 'ε ≤ 1.5'}
              </span>
            </div>
          </div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs">
          <div className="flex items-center gap-2 mb-2">
            <Fingerprint className="w-4 h-4 text-teal-600" />
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-900">
              Re-identification Defense
            </h3>
          </div>
          <p className="text-xs text-slate-500 mb-3 leading-relaxed">
            Distance to Closest Record (DCR) and Nearest-Neighbor Distance Ratio (NNDR) confirm non-memorization.
          </p>
          <div className="p-3 bg-slate-50 rounded-lg border border-slate-200 text-xs text-slate-700 space-y-1">
            <div className="flex justify-between">
              <span className="text-slate-500">Mean DCR / NNDR:</span>
              <span className="font-bold text-teal-700 font-mono">
                {priv ? `${priv.mean_dcr} / ${priv.nndr_mean}` : 'Pending'}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">Exact Matches / Risk:</span>
              <span className="font-mono text-slate-700">
                {priv ? `${priv.exact_match_count} (${priv.reidentification_risk_pct}%)` : '—'}
              </span>
            </div>
          </div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs">
          <div className="flex items-center gap-2 mb-2">
            <FileCheck className="w-4 h-4 text-teal-600" />
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-900">
              Compliance Verdict
            </h3>
          </div>
          <p className="text-xs text-slate-500 mb-3 leading-relaxed">
            Evaluated against HIPAA Expert Determination and GDPR synthetic non-identifiability guidelines.
          </p>
          <div className="p-3 bg-slate-50 rounded-lg border border-slate-200 text-xs text-slate-700 space-y-1">
            <div className="flex justify-between">
              <span className="text-slate-500">Min DCR Distance:</span>
              <span className="font-mono font-bold text-slate-800">
                {priv ? priv.min_dcr : '—'}
              </span>
            </div>
            <div className="flex justify-between items-center">
              <span className="text-slate-500">Audit Status:</span>
              <span className="text-emerald-700 font-semibold flex items-center gap-1">
                <CheckCircle2 className="w-3.5 h-3.5" />
                {priv ? priv.compliance_status : 'Engine Ready'}
              </span>
            </div>
          </div>
        </div>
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
                  <th className="px-3 py-2 font-semibold">DP ε</th>
                  <th className="px-3 py-2 font-semibold">Mean DCR</th>
                  <th className="px-3 py-2 font-semibold">NNDR</th>
                  <th className="px-3 py-2 font-semibold">Exact Copies</th>
                  <th className="px-3 py-2 font-semibold">Verdict</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono text-[11px]">
                {evaluations.map((ev) => (
                  <tr key={ev.id} className="hover:bg-slate-50">
                    <td className="px-3 py-2 text-slate-800">{ev.id}</td>
                    <td className="px-3 py-2 font-sans">{ev.modality}</td>
                    <td className="px-3 py-2 text-teal-700">
                      {ev.privacy_metrics.dp_enabled ? ev.privacy_metrics.achieved_epsilon : 'Off'}
                    </td>
                    <td className="px-3 py-2">{ev.privacy_metrics.mean_dcr}</td>
                    <td className="px-3 py-2">{ev.privacy_metrics.nndr_mean}</td>
                    <td className="px-3 py-2">{ev.privacy_metrics.exact_match_count}</td>
                    <td className="px-3 py-2 font-sans font-semibold text-emerald-700">
                      {ev.privacy_metrics.compliance_status}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState
            icon={ShieldCheck}
            badge="Audit Engine Active"
            title="No Privacy Audits Recorded Yet"
            description="Run an evaluation on any generated synthetic cohort in Evaluation & Validation to populate mathematical DP-SGD and DCR/NNDR privacy metrics here."
          />
        )}
      </div>
    </div>
  );
};
