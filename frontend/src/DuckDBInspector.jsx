import React, { useState } from 'react';
import { Database, Terminal, Table as TableIcon, Copy, Check, ChevronDown, ChevronUp } from 'lucide-react';

export default function DuckDBInspector({ sqlQuery, tabularResults = [], route = 'DuckDB SQL' }) {
  const [copied, setCopied] = useState(false);
  const [isExpanded, setIsExpanded] = useState(true);

  if (!sqlQuery && (!tabularResults || tabularResults.length === 0)) {
    return null;
  }

  const handleCopy = (text) => {
    navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  // Extract columns dynamically from rows
  const columns = tabularResults && tabularResults.length > 0
    ? Object.keys(tabularResults[0])
    : [];

  return (
    <div className="duckdb-inspector-container glass-panel">
      {/* Header bar */}
      <div className="duckdb-header" onClick={() => setIsExpanded(!isExpanded)}>
        <div className="duckdb-header-left">
          <div className="duckdb-badge">
            <Database size={14} className="icon-amber" />
            <span className="font-mono font-semibold">Route: DuckDB SQL</span>
          </div>
          <span className="duckdb-meta-text">
            Analytical Relational Engine &bull; {tabularResults.length} {tabularResults.length === 1 ? 'row' : 'rows'} returned
          </span>
        </div>
        <div className="duckdb-header-right">
          <button
            type="button"
            className="duckdb-collapse-btn"
            title={isExpanded ? 'Collapse Relational Inspector' : 'Expand Relational Inspector'}
            onClick={(e) => {
              e.stopPropagation();
              setIsExpanded(!isExpanded);
            }}
          >
            {isExpanded ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>
        </div>
      </div>

      {/* Expandable Content */}
      {isExpanded && (
        <div className="duckdb-body">
          {/* SQL Query Block */}
          {sqlQuery && (
            <div className="duckdb-sql-section">
              <div className="duckdb-section-header">
                <span className="section-title">
                  <Terminal size={13} className="icon-cyan" />
                  Executed Analytical SQL
                </span>
                <button
                  type="button"
                  className="btn-copy-code"
                  onClick={() => handleCopy(sqlQuery)}
                  title="Copy SQL Query"
                >
                  {copied ? <Check size={12} className="icon-emerald" /> : <Copy size={12} />}
                  <span>{copied ? 'Copied' : 'Copy SQL'}</span>
                </button>
              </div>
              <pre className="duckdb-sql-code font-mono">
                <code>{sqlQuery}</code>
              </pre>
            </div>
          )}

          {/* Formatted Interactive Data Table */}
          {columns.length > 0 && (
            <div className="duckdb-table-section">
              <div className="duckdb-section-header">
                <span className="section-title">
                  <TableIcon size={13} className="icon-accent" />
                  Structured Query Results
                </span>
                <span className="table-row-count font-mono">{tabularResults.length} entries</span>
              </div>
              <div className="table-responsive-wrapper">
                <table className="duckdb-data-table">
                  <thead>
                    <tr>
                      <th className="th-index">#</th>
                      {columns.map((col, idx) => (
                        <th key={idx} className="th-cell font-mono">{col}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {tabularResults.map((row, rowIdx) => (
                      <tr key={rowIdx} className="table-row">
                        <td className="td-index font-mono">{rowIdx + 1}</td>
                        {columns.map((col, cIdx) => {
                          const val = row[col];
                          const displayVal = val === null || val === undefined
                            ? '<null>'
                            : typeof val === 'object'
                            ? JSON.stringify(val)
                            : String(val);
                          const isNumeric = typeof val === 'number';

                          return (
                            <td
                              key={cIdx}
                              className={`td-cell ${isNumeric ? 'text-right font-mono' : ''}`}
                            >
                              {displayVal}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
