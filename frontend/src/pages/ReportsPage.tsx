import React, { useCallback, useEffect, useState } from 'react';
import { FileText, FileDown, RefreshCw, Printer, Play } from 'lucide-react';
import { api } from '../services/api';
import type { EvaluationResponse, ReportResponse } from '../types/api';
import { EmptyState } from '../components/EmptyState';

export const ReportsPage: React.FC = () => {
  const [evaluations, setEvaluations] = useState<EvaluationResponse[]>([]);
  const [reports, setReports] = useState<ReportResponse[]>([]);
  const [selectedEvalId, setSelectedEvalId] = useState<string>('');
  const [activeReport, setActiveReport] = useState<ReportResponse | null>(null);
  const [isGenerating, setIsGenerating] = useState<boolean>(false);

  const loadData = useCallback(async () => {
    const [eRes, rRes] = await Promise.all([api.listEvaluations(), api.listReports()]);
    if (eRes.data) {
      setEvaluations(eRes.data);
      if (eRes.data.length > 0 && !selectedEvalId) {
        setSelectedEvalId(eRes.data[0].id);
      }
    }
    if (rRes.data) {
      setReports(rRes.data);
      if (rRes.data.length > 0 && !activeReport) {
        setActiveReport(rRes.data[0]);
      }
    }
  }, [selectedEvalId, activeReport]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const handleGenerate = async () => {
    if (!selectedEvalId) return;
    setIsGenerating(true);
    const res = await api.generateReport(selectedEvalId);
    setIsGenerating(false);
    if (res.data) {
      setActiveReport(res.data);
      await loadData();
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-4">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-lg bg-teal-50 border border-teal-200 text-teal-700 flex items-center justify-center">
              <FileText className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-lg font-bold text-slate-900">Clinical & Technical Audit Reports</h2>
                <span className="text-[11px] font-semibold uppercase px-2 py-0.5 rounded-full bg-teal-50 text-teal-700 border border-teal-200">
                  Audit & Compliance
                </span>
              </div>
              <p className="text-xs text-slate-500">
                Compile statistical validation certificates, TSTR utility results, and DP-SGD audit logs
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

        <div className="flex flex-col sm:flex-row gap-3 items-end pt-3 border-t border-slate-100 text-xs">
          <div className="flex-1 w-full">
            <label className="block font-semibold text-slate-700 mb-1">
              Select Evaluation Run
            </label>
            <select
              value={selectedEvalId}
              onChange={(e) => setSelectedEvalId(e.target.value)}
              className="w-full px-3 py-2 rounded-lg border border-slate-200 bg-white"
            >
              {evaluations.length === 0 && <option value="">No evaluations recorded yet</option>}
              {evaluations.map((ev) => (
                <option key={ev.id} value={ev.id}>
                  {ev.id} • {ev.modality} • Score {ev.overall_score}/100
                </option>
              ))}
            </select>
          </div>
          <button
            onClick={handleGenerate}
            disabled={isGenerating || evaluations.length === 0}
            className="px-4 py-2 rounded-lg bg-teal-700 hover:bg-teal-800 disabled:opacity-50 text-white font-semibold flex items-center gap-1.5"
          >
            {isGenerating ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
            Generate Audit Report
          </button>
        </div>
      </div>

      {/* Report Viewer */}
      {activeReport ? (
        <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-slate-100">
            <div>
              <h3 className="text-sm font-bold text-slate-900">{activeReport.title}</h3>
              <p className="text-[11px] font-mono text-slate-400">
                {activeReport.id} • {new Date(activeReport.created_at).toLocaleString()}
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                onClick={() => window.print()}
                className="px-3 py-1.5 rounded-lg border border-slate-200 text-slate-700 hover:bg-slate-50 text-xs font-medium inline-flex items-center gap-1.5"
              >
                <Printer className="w-3.5 h-3.5" /> Print / Save PDF
              </button>
              <a
                href={api.getReportDownloadUrl(activeReport.id)}
                className="px-3 py-1.5 rounded-lg bg-teal-50 hover:bg-teal-100 text-teal-800 border border-teal-200 text-xs font-semibold inline-flex items-center gap-1.5"
              >
                <FileDown className="w-3.5 h-3.5" /> Download Markdown
              </a>
            </div>
          </div>

          <pre className="p-4 rounded-xl bg-slate-50 border border-slate-200 text-xs font-mono text-slate-800 whitespace-pre-wrap overflow-x-auto leading-relaxed">
            {activeReport.markdown_content || 'Report content unavailable.'}
          </pre>

          {reports.length > 1 && (
            <div className="pt-3 border-t border-slate-100 flex flex-wrap gap-2 text-xs">
              {reports.map((r) => (
                <button
                  key={r.id}
                  onClick={() => setActiveReport(r)}
                  className={`px-3 py-1 rounded-lg border font-mono ${
                    activeReport.id === r.id
                      ? 'bg-teal-50 border-teal-300 text-teal-800 font-semibold'
                      : 'bg-slate-50 border-slate-200 text-slate-600'
                  }`}
                >
                  {r.id}
                </button>
              ))}
            </div>
          )}
        </div>
      ) : (
        <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs">
          <EmptyState
            icon={FileText}
            badge="Audit Suite Ready"
            title="No Reports Generated Yet"
            description="Run an evaluation in Evaluation & Validation first, then click Generate Audit Report to compile a downloadable validation & differential privacy certificate."
          />
        </div>
      )}
    </div>
  );
};
