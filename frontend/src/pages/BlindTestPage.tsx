import React, { useCallback, useEffect, useState } from 'react';
import { Eye, RefreshCw, CheckCircle2, XCircle, ShieldCheck, AlertTriangle } from 'lucide-react';
import { api } from '../services/api';
import type { BlindTestSampleResponse, BlindTestSubmitResponse } from '../types/api';
import { EmptyState } from '../components/EmptyState';

export const BlindTestPage: React.FC = () => {
  const [sample, setSample] = useState<BlindTestSampleResponse | null>(null);
  const [selectedCohortId, setSelectedCohortId] = useState<string>('');
  const [answers, setAnswers] = useState<Record<string, 'real' | 'synthetic'>>({});
  const [result, setResult] = useState<BlindTestSubmitResponse | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const loadSample = useCallback(async (cohortOverride?: string) => {
    setError(null);
    setResult(null);
    setAnswers({});
    setIsLoading(true);
    const res = await api.getBlindTestSample(cohortOverride || undefined, 12);
    setIsLoading(false);
    if (res.error) {
      setError(res.error);
      return;
    }
    if (res.data) {
      setSample(res.data);
      if (res.data.cohort_id && !cohortOverride) {
        setSelectedCohortId(res.data.cohort_id);
      }
    }
  }, []);

  useEffect(() => {
    loadSample();
  }, [loadSample]);

  const handleSelect = (itemId: string, choice: 'real' | 'synthetic') => {
    if (result) return;
    setAnswers((prev) => ({ ...prev, [itemId]: choice }));
  };

  const handleSubmit = async () => {
    if (!sample?.session_id) return;
    const payload = sample.items
      .filter((it) => answers[it.item_id])
      .map((it) => ({ item_id: it.item_id, guess: answers[it.item_id] }));
    if (payload.length < sample.items.length) {
      setError(`Please label all ${sample.items.length} radiographs before submitting (${payload.length}/${sample.items.length} completed).`);
      return;
    }
    setError(null);
    setIsSubmitting(true);
    const res = await api.submitBlindTest(sample.session_id, payload);
    setIsSubmitting(false);
    if (res.error) {
      setError(res.error);
      return;
    }
    if (res.data) {
      setResult(res.data);
    }
  };

  const answeredCount = sample?.items ? sample.items.filter((i) => answers[i.item_id]).length : 0;

  return (
    <div className="space-y-6">
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="flex items-start gap-3">
          <div className="p-2.5 rounded-lg bg-teal-50 border border-teal-200 text-teal-700">
            <Eye className="w-5 h-5" />
          </div>
          <div>
            <h2 className="text-base font-bold text-slate-900">
              Blind Real-vs-Synthetic Visual Indistinguishability Test
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Shuffled real &amp; synthetic 64&times;64 chest radiographs presented without identifying metadata. Reader accuracy near 50% supports perceptual indistinguishability.
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {sample?.cohorts && sample.cohorts.length > 0 && (
            <select
              value={selectedCohortId}
              onChange={(e) => {
                setSelectedCohortId(e.target.value);
                loadSample(e.target.value);
              }}
              className="px-3 py-2 rounded-lg border border-slate-200 bg-slate-50 text-xs font-medium text-slate-800"
            >
              {sample.cohorts.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name}
                </option>
              ))}
            </select>
          )}
          <button
            onClick={() => loadSample(selectedCohortId)}
            disabled={isLoading}
            className="px-4 py-2 rounded-lg bg-teal-700 hover:bg-teal-800 disabled:opacity-50 text-white text-xs font-semibold inline-flex items-center gap-2 transition-colors"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${isLoading ? 'animate-spin' : ''}`} />
            New Shuffled Panel
          </button>
        </div>
      </div>

      {error && (
        <div className="bg-rose-50 border border-rose-200 rounded-xl p-4 text-xs text-rose-800 flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {sample?.available ? (
        <>
          {sample.is_simulated_phantom && (
            <div className="bg-amber-50 border border-amber-200 rounded-xl px-4 py-3 text-xs text-amber-950">
              <strong>Simulated Phantom Benchmark Disclosure:</strong> Real scans in this blind panel come from the unseen split of the simulated phantom radiograph benchmark (or your uploaded X-ray `.zip` cohort if selected).
            </div>
          )}

          {result && (
            <div className="bg-white rounded-xl border-2 border-teal-200 p-5 shadow-xs space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <ShieldCheck className="w-5 h-5 text-teal-700" />
                  <div>
                    <h3 className="text-sm font-bold text-slate-900">
                      Reader Evaluation Complete: {result.verdict}
                    </h3>
                    <p className="text-xs text-slate-500">
                      Session <span className="font-mono">{result.session_id}</span> • {result.correct}/{result.total} classified correctly
                    </p>
                  </div>
                </div>
                <div className="flex items-center gap-4 text-xs font-mono">
                  <div className="px-3 py-1.5 rounded-lg bg-slate-100 text-slate-900">
                    Accuracy: <strong>{result.accuracy_pct}%</strong>
                  </div>
                  <div className="px-3 py-1.5 rounded-lg bg-teal-50 text-teal-800 border border-teal-200">
                    Synthetic Misclassified as Real: <strong>{result.synthetic_mistaken_as_real_pct}%</strong>
                  </div>
                </div>
              </div>
            </div>
          )}

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-4">
            {sample.items.map((item) => {
              const choice = answers[item.item_id];
              const rowResult = result?.breakdown.find((b) => b.item_id === item.item_id);
              return (
                <div
                  key={item.item_id}
                  className={`bg-white rounded-xl border p-3 shadow-xs space-y-2.5 ${
                    rowResult
                      ? rowResult.correct
                        ? 'border-emerald-300 bg-emerald-50/20'
                        : 'border-amber-300 bg-amber-50/20'
                      : 'border-slate-200'
                  }`}
                >
                  <div className="flex items-center justify-between text-[11px] font-mono text-slate-600">
                    <span>Scan #{item.index}</span>
                    <span className="px-1.5 py-0.5 rounded bg-slate-100 text-slate-700 font-sans font-semibold">
                      {item.pathology_label}
                    </span>
                  </div>

                  <div className="rounded-lg bg-slate-950 p-1.5 flex items-center justify-center">
                    <img
                      src={`${api.getBaseUrl()}${item.url}`}
                      alt={`Blind chest scan ${item.index}`}
                      className="w-full aspect-square object-contain rounded"
                    />
                  </div>

                  {rowResult ? (
                    <div className="text-[11px] flex items-center justify-between pt-1 border-t border-slate-100">
                      <span className="font-semibold text-slate-700">
                        Truth: <span className="uppercase text-slate-900">{rowResult.true_source}</span>
                      </span>
                      {rowResult.correct ? (
                        <span className="inline-flex items-center gap-1 text-emerald-700 font-semibold">
                          <CheckCircle2 className="w-3.5 h-3.5" /> Match
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 text-amber-700 font-semibold">
                          <XCircle className="w-3.5 h-3.5" /> Fooled
                        </span>
                      )}
                    </div>
                  ) : (
                    <div className="grid grid-cols-2 gap-1.5 pt-1">
                      <button
                        type="button"
                        onClick={() => handleSelect(item.item_id, 'real')}
                        className={`py-1.5 rounded-lg text-xs font-semibold border transition-colors ${
                          choice === 'real'
                            ? 'bg-slate-900 text-white border-slate-900'
                            : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                        }`}
                      >
                        Real
                      </button>
                      <button
                        type="button"
                        onClick={() => handleSelect(item.item_id, 'synthetic')}
                        className={`py-1.5 rounded-lg text-xs font-semibold border transition-colors ${
                          choice === 'synthetic'
                            ? 'bg-teal-700 text-white border-teal-700'
                            : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                        }`}
                      >
                        Synthetic
                      </button>
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          {!result && (
            <div className="flex items-center justify-between bg-white rounded-xl border border-slate-200 p-4 shadow-xs">
              <div className="text-xs text-slate-600">
                Labeled <span className="font-mono font-bold text-slate-900">{answeredCount}</span> of{' '}
                <span className="font-mono font-bold text-slate-900">{sample.items.length}</span> scans
              </div>
              <button
                type="button"
                onClick={handleSubmit}
                disabled={isSubmitting || answeredCount < sample.items.length}
                className="px-5 py-2 rounded-lg bg-teal-700 hover:bg-teal-800 disabled:opacity-50 text-white text-xs font-semibold transition-colors"
              >
                {isSubmitting ? 'Scoring Panel...' : 'Reveal Ground Truth & Score Reader'}
              </button>
            </div>
          )}

          {sample.history && sample.history.length > 0 && (
            <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs">
              <h3 className="text-sm font-bold text-slate-900 mb-3">Recorded Reader Sessions</h3>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                    <tr>
                      <th className="px-3 py-2 font-semibold">Session</th>
                      <th className="px-3 py-2 font-semibold">Cohort</th>
                      <th className="px-3 py-2 font-semibold">Accuracy</th>
                      <th className="px-3 py-2 font-semibold">Synthetic Misread as Real</th>
                      <th className="px-3 py-2 font-semibold">Verdict</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono text-[11px]">
                    {sample.history.map((h) => (
                      <tr key={h.session_id}>
                        <td className="px-3 py-2">{h.session_id}</td>
                        <td className="px-3 py-2 font-sans text-slate-800">{h.cohort_name}</td>
                        <td className="px-3 py-2 font-bold">{h.accuracy_pct}% ({h.correct}/{h.total})</td>
                        <td className="px-3 py-2 text-teal-700">{h.synthetic_mistaken_as_real_pct}%</td>
                        <td className="px-3 py-2 font-sans text-slate-700">{h.verdict}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      ) : (
        <EmptyState
          icon={Eye}
          badge="Blind Evaluation Panel"
          title="No Synthetic Imaging Cohort Available"
          description={sample?.reason || 'Train XRay-DCGAN and generate synthetic radiographs first to launch a blind real-vs-synthetic reader test.'}
        />
      )}
    </div>
  );
};
