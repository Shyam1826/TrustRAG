import React from 'react';
import { X, MapPin, FileText, Table, Copy, Check } from 'lucide-react';

export default function ProvenanceModal({ docKey, coordinate, onClose }) {
  const [copied, setCopied] = React.useState(false);

  if (!coordinate) return null;

  const isPdf = coordinate.source_type === 'pdf';
  const isTabular = coordinate.source_type === 'tabular_csv' || coordinate.source_type === 'tabular_excel';

  const copyCoordinates = () => {
    const text = JSON.stringify(coordinate, null, 2);
    navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-content glass-panel" onClick={(e) => e.stopPropagation()}>
        {/* Header */}
        <div className="modal-header">
          <div className="modal-title-row">
            <span className="doc-handle-badge">{docKey}</span>
            <h3 className="modal-title">Physical Document Provenance</h3>
          </div>
          <button className="icon-btn-close" onClick={onClose} aria-label="Close">
            <X size={18} />
          </button>
        </div>

        {/* Body */}
        <div className="modal-body">
          {/* Document Identity Banner */}
          <div className="provenance-meta-card">
            <div className="meta-item">
              <span className="meta-label">Document ID</span>
              <span className="meta-value font-mono">{coordinate.doc_id || 'Unknown'}</span>
            </div>
            <div className="meta-item">
              <span className="meta-label">Source Format</span>
              <span className="format-badge">
                {isPdf ? <FileText size={13} /> : <Table size={13} />}
                {coordinate.source_type?.toUpperCase() || 'DOCUMENT'}
              </span>
            </div>
            {coordinate.section_name && (
              <div className="meta-item">
                <span className="meta-label">Section</span>
                <span className="meta-value">{coordinate.section_name}</span>
              </div>
            )}
          </div>

          {/* Coordinate Coordinates Grid */}
          <div className="coords-section">
            <h4 className="section-subtitle">
              <MapPin size={14} className="icon-accent" />
              Exact Coordinates Lineage
            </h4>

            {isPdf && (
              <div className="coords-grid">
                <div className="coord-box">
                  <span className="coord-label">Page</span>
                  <span className="coord-val font-mono">{coordinate.page || 1}</span>
                </div>
                <div className="coord-box full-width">
                  <span className="coord-label">Bounding Box [x0, top, x1, bottom] (pt)</span>
                  <span className="coord-val font-mono">
                    {coordinate.bbox ? `[${coordinate.bbox.join(', ')}]` : 'Page-level default'}
                  </span>
                </div>
              </div>
            )}

            {isTabular && (
              <div className="coords-grid">
                {coordinate.sheet_name && (
                  <div className="coord-box">
                    <span className="coord-label">Sheet Name</span>
                    <span className="coord-val font-mono">{coordinate.sheet_name}</span>
                  </div>
                )}
                <div className="coord-box">
                  <span className="coord-label">Row Index</span>
                  <span className="coord-val font-mono">Row #{coordinate.row_index || 1}</span>
                </div>
                {coordinate.matched_columns && coordinate.matched_columns.length > 0 && (
                  <div className="coord-box full-width">
                    <span className="coord-label">Projected Columns</span>
                    <div className="column-pills">
                      {coordinate.matched_columns.map((col, idx) => (
                        <span key={idx} className="col-pill">{col}</span>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Text Snippet / Premise Window */}
          {coordinate.snippet && (
            <div className="snippet-section">
              <h4 className="section-subtitle">Exact Extracted Grounding Text</h4>
              <div className="snippet-box font-mono">
                {coordinate.snippet}
              </div>
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="modal-footer">
          <button className="btn-secondary" onClick={copyCoordinates}>
            {copied ? <Check size={14} /> : <Copy size={14} />}
            {copied ? 'Coordinates Copied' : 'Copy JSON Metadata'}
          </button>
          <button className="btn-primary" onClick={onClose}>Done</button>
        </div>
      </div>
    </div>
  );
}
