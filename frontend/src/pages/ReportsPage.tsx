import React, { useCallback, useEffect, useState } from 'react';
import { FileText, FileDown, RefreshCw, Printer, Play, Table as TableIcon } from 'lucide-react';
import { api } from '../services/api';
import type { EvaluationResponse, ReportResponse } from '../types/api';
import { EmptyState } from '../components/EmptyState';

interface ReportsPageProps {
  sharedEvalId?: string;
  onSelectSharedEvalId?: (id: string) => void;
}

type MdBlock =
  | { kind: 'h1' | 'h2' | 'h3'; text: string }
  | { kind: 'hr' }
  | { kind: 'list'; items: string[] }
  | { kind: 'table'; tableIndex: number; headers: string[]; rows: string[][] }
  | { kind: 'paragraph'; text: string };

function parseMarkdownBlocks(md: string): MdBlock[] {
  const lines = md.replace(/\r\n/g, '\n').split('\n');
  const blocks: MdBlock[] = [];
  let tableCounter = 0;
  let i = 0;

  while (i < lines.length) {
    const raw = lines[i].trim();
    if (!raw) {
      i += 1;
      continue;
    }
    if (raw === '---' || raw === '***') {
      blocks.push({ kind: 'hr' });
      i += 1;
      continue;
    }
    if (raw.startsWith('# ')) {
      blocks.push({ kind: 'h1', text: raw.slice(2).trim() });
      i += 1;
      continue;
    }
    if (raw.startsWith('## ')) {
      blocks.push({ kind: 'h2', text: raw.slice(3).trim() });
      i += 1;
      continue;
    }
    if (raw.startsWith('### ')) {
      blocks.push({ kind: 'h3', text: raw.slice(4).trim() });
      i += 1;
      continue;
    }
    if (raw.startsWith('|')) {
      const tableLines: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith('|')) {
        tableLines.push(lines[i].trim());
        i += 1;
      }
      if (tableLines.length >= 2) {
        const splitRow = (line: string) =>
          line
            .replace(/^\|/, '')
            .replace(/\|$/, '')
            .split('|')
            .map((c) => c.trim());
        const headers = splitRow(tableLines[0]);
        const isSep = /^[\s|:-]+$/.test(tableLines[1]);
        const dataLines = isSep ? tableLines.slice(2) : tableLines.slice(1);
        const rows = dataLines.map(splitRow);
        tableCounter += 1;
        blocks.push({ kind: 'table', tableIndex: tableCounter, headers, rows });
        continue;
      }
    }
    if (raw.startsWith('- ') || raw.startsWith('* ')) {
      const items: string[] = [];
      while (
        i < lines.length &&
        (lines[i].trim().startsWith('- ') || lines[i].trim().startsWith('* '))
      ) {
        items.push(lines[i].trim().slice(2).trim());
        i += 1;
      }
      blocks.push({ kind: 'list', items });
      continue;
    }
    blocks.push({ kind: 'paragraph', text: raw });
    i += 1;
  }

  return blocks;
}

function renderInlineMarkdown(text: string): React.ReactNode[] {
  const tokens = text.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g);
  return tokens.map((tok, idx) => {
    if (tok.startsWith('**') && tok.endsWith('**')) {
      return (
        <strong key={idx} className="font-semibold text-slate-900">
          {tok.slice(2, -2)}
        </strong>
      );
    }
    if (tok.startsWith('`') && tok.endsWith('`')) {
      return (
        <code
          key={idx}
          className="px-1.5 py-0.5 rounded bg-slate-100 border border-slate-200 font-mono text-[11px] text-teal-800"
        >
          {tok.slice(1, -1)}
        </code>
      );
    }
    if (tok.startsWith('*') && tok.endsWith('*') && tok.length > 2) {
      return (
        <em key={idx} className="italic text-slate-600">
          {tok.slice(1, -1)}
        </em>
      );
    }
    return <React.Fragment key={idx}>{tok}</React.Fragment>;
  });
}

function downloadTableCsv(headers: string[], rows: string[][], filename: string) {
  const esc = (cell: string) => {
    const clean = cell.replace(/\*\*/g, '').replace(/`/g, '');
    if (clean.includes(',') || clean.includes('"') || clean.includes('\n')) {
      return `"${clean.replace(/"/g, '""')}"`;
    }
    return clean;
  };
  const csvContent = [
    headers.map(esc).join(','),
    ...rows.map((r) => r.map(esc).join(',')),
  ].join('\n');
  const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

export const ReportsPage: React.FC<ReportsPageProps> = ({
  sharedEvalId,
  onSelectSharedEvalId,
}) => {
  const [evaluations, setEvaluations] = useState<EvaluationResponse[]>([]);
  const [reports, setReports] = useState<ReportResponse[]>([]);
  const [selectedEvalId, setSelectedEvalId] = useState<string>(sharedEvalId || '');
  const [activeReport, setActiveReport] = useState<ReportResponse | null>(null);
  const [isGenerating, setIsGenerating] = useState<boolean>(false);

  const loadData = useCallback(async () => {
    const [eRes, rRes] = await Promise.all([api.listEvaluations(), api.listReports()]);
    if (eRes.data) {
      setEvaluations(eRes.data);
      const preferred =
        (sharedEvalId && eRes.data.find((e) => e.id === sharedEvalId)?.id) ||
        selectedEvalId ||
        eRes.data[0]?.id ||
        '';
      if (preferred && preferred !== selectedEvalId) {
        setSelectedEvalId(preferred);
      }
      if (preferred && !sharedEvalId) {
        onSelectSharedEvalId?.(preferred);
      }
    }
    if (rRes.data) {
      setReports(rRes.data);
      if (rRes.data.length > 0 && !activeReport) {
        const matchingReport = sharedEvalId
          ? rRes.data.find((r) => r.evaluation_id === sharedEvalId) ?? rRes.data[0]
          : rRes.data[0];
        setActiveReport(matchingReport);
      }
    }
  }, [selectedEvalId, activeReport, sharedEvalId, onSelectSharedEvalId]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const handleEvalChange = (id: string) => {
    setSelectedEvalId(id);
    onSelectSharedEvalId?.(id);
    const match = reports.find((r) => r.evaluation_id === id);
    if (match) setActiveReport(match);
  };

  const handleGenerate = async () => {
    if (!selectedEvalId) return;
    setIsGenerating(true);
    const res = await api.generateReport(selectedEvalId);
    setIsGenerating(false);
    if (res.data) {
      setActiveReport(res.data);
      onSelectSharedEvalId?.(selectedEvalId);
      await loadData();
    }
  };

  const blocks = activeReport?.markdown_content
    ? parseMarkdownBlocks(activeReport.markdown_content)
    : [];

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs no-print">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-4">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-lg bg-teal-50 border border-teal-200 text-teal-700 flex items-center justify-center">
              <FileText className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-lg font-bold text-slate-900">Clinical &amp; Technical Audit Reports</h2>
                <span className="text-[11px] font-semibold uppercase px-2 py-0.5 rounded-full bg-teal-50 text-teal-700 border border-teal-200">
                  Run: {selectedEvalId || 'None'}
                </span>
              </div>
              <p className="text-xs text-slate-500">
                Formatted statistical validation certificates, TSTR utility results, and DP-SGD audit logs with CSV &amp; PDF export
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
              onChange={(e) => handleEvalChange(e.target.value)}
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

      {/* Rendered Report Viewer */}
      {activeReport ? (
        <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs space-y-5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-slate-100">
            <div>
              <h3 className="text-sm font-bold text-slate-900">{activeReport.title}</h3>
              <p className="text-[11px] font-mono text-slate-500">
                {activeReport.id} • Run {activeReport.evaluation_id} •{' '}
                {new Date(activeReport.created_at).toLocaleString()}
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 no-print">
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

          <div className="space-y-4 text-xs sm:text-sm text-slate-700 leading-relaxed">
            {blocks.map((block, idx) => {
              if (block.kind === 'h1') {
                return (
                  <h1 key={idx} className="text-lg sm:text-xl font-bold text-slate-900 border-b border-slate-200 pb-2">
                    {block.text}
                  </h1>
                );
              }
              if (block.kind === 'h2') {
                return (
                  <h2 key={idx} className="text-sm sm:text-base font-bold text-teal-900 pt-2">
                    {block.text}
                  </h2>
                );
              }
              if (block.kind === 'h3') {
                return (
                  <h3 key={idx} className="text-xs sm:text-sm font-bold text-slate-800">
                    {block.text}
                  </h3>
                );
              }
              if (block.kind === 'hr') {
                return <hr key={idx} className="border-slate-200" />;
              }
              if (block.kind === 'list') {
                return (
                  <ul key={idx} className="space-y-1.5 pl-4 list-disc text-xs sm:text-[13px] text-slate-700">
                    {block.items.map((item, liIdx) => (
                      <li key={liIdx}>{renderInlineMarkdown(item)}</li>
                    ))}
                  </ul>
                );
              }
              if (block.kind === 'table') {
                const tIdx = block.tableIndex;
                return (
                  <div key={idx} className="rounded-xl border border-slate-200 overflow-hidden bg-white">
                    <div className="px-4 py-2 bg-slate-50 border-b border-slate-200 flex items-center justify-between">
                      <span className="text-[11px] font-semibold text-slate-600 inline-flex items-center gap-1.5">
                        <TableIcon className="w-3.5 h-3.5 text-teal-700" />
                        Audit Table #{tIdx} ({block.rows.length} rows)
                      </span>
                      <button
                        type="button"
                        onClick={() =>
                          downloadTableCsv(
                            block.headers,
                            block.rows,
                            `${activeReport.id}_table_${tIdx}.csv`
                          )
                        }
                        className="no-print px-2.5 py-1 rounded-md bg-white hover:bg-teal-50 text-teal-800 border border-slate-200 hover:border-teal-300 text-[11px] font-semibold inline-flex items-center gap-1 transition-colors"
                      >
                        <FileDown className="w-3 h-3" /> Export CSV
                      </button>
                    </div>
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="bg-slate-50/70 border-b border-slate-200 text-slate-600">
                          <tr>
                            {block.headers.map((h, hIdx) => (
                              <th key={hIdx} className="px-3 py-2 font-semibold whitespace-nowrap">
                                {h}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 font-mono text-[11px]">
                          {block.rows.map((r, rIdx) => (
                            <tr key={rIdx} className="hover:bg-slate-50/60">
                              {r.map((cell, cIdx) => (
                                <td
                                  key={cIdx}
                                  className={`px-3 py-2 whitespace-nowrap ${
                                    cIdx === 0 ? 'font-sans font-semibold text-slate-800' : 'text-slate-700'
                                  }`}
                                >
                                  {renderInlineMarkdown(cell)}
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                );
              }
              return (
                <p key={idx} className="text-xs sm:text-sm text-slate-700">
                  {renderInlineMarkdown(block.text)}
                </p>
              );
            })}
          </div>

          {reports.length > 1 && (
            <div className="pt-3 border-t border-slate-100 flex flex-wrap gap-2 text-xs no-print">
              {reports.map((r) => (
                <button
                  key={r.id}
                  onClick={() => {
                    setActiveReport(r);
                    setSelectedEvalId(r.evaluation_id);
                    onSelectSharedEvalId?.(r.evaluation_id);
                  }}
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
