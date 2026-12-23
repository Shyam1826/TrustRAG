import React, { useEffect, useRef } from 'react';
import {
  X,
  Layers,
  FileText,
  Table,
  MapPin,
  Bookmark,
  Sparkles,
  Compass,
  ShieldCheck,
  AlertTriangle,
} from 'lucide-react';

export default function EvidenceInspectorDrawer({
  isOpen,
  onClose,
  contexts = [],
  activeDocKey = null,
  onSelectDocKey,
  provenanceMap = {},
  audits = [],
  groundingMode = 'closed_world',
}) {
  const activeCardRef = useRef(null);

  useEffect(() => {
    if (activeCardRef.current) {
      activeCardRef.current.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }, [activeDocKey, isOpen]);

  useEffect(() => {
    if (!isOpen || !onClose) return;
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  let activeIndex = -1;
  if (activeDocKey) {
    const match = activeDocKey.match(/\d+/);
    if (match) {
      activeIndex = parseInt(match[0], 10) - 1;
    }
  }

  const getMatchTypeBadge = (matchType) => {
    const lower = (matchType || '').toLowerCase();
    if (lower.includes('tabular') || lower.includes('sql') || lower.includes('relational')) {
      return { class: 'badge-relational', label: 'Relational SQL', icon: <Table size={12} /> };
    }
    if (lower.includes('bm25') || lower.includes('sparse')) {
      return { class: 'badge-bm25', label: 'BM25 Lexical', icon: <FileText size={12} /> };
    }
    return { class: 'badge-dense', label: 'Dense Vector', icon: <Sparkles size={12} /> };
  };

  const getVerificationBadge = (docTag) => {
    if (groundingMode === 'open_world_fallback') {
      return { class: 'badge-verify-warn', label: 'Unverified (Open World)', icon: <AlertTriangle size={11} /> };
    }
    const matchingAudits = (audits || []).filter(
      (a) => a.cited_doc_id === docTag || (Array.isArray(a.citations) && a.citations.includes(docTag))
    );
    if (matchingAudits.length > 0) {
      const hasContra = matchingAudits.some((a) => (a.verdict || a.label) === 'CONTRADICTED');
      const entailedCount = matchingAudits.filter((a) => (a.verdict || a.label) === 'ENTAILED').length;
      if (hasContra) {
        return { class: 'badge-verify-warn', label: 'Contradiction Flagged', icon: <AlertTriangle size={11} /> };
      }
      if (entailedCount > 0) {
        return {
          class: 'badge-verify-pass',
          label: `Verified (${entailedCount} Entailed)`,
          icon: <ShieldCheck size={11} />,
        };
      }
    }
    return { class: 'badge-verify-pass', label: 'Grounded Candidate', icon: <ShieldCheck size={11} /> };
  };

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <div className="evidence-drawer-panel glass-panel" onClick={(e) => e.stopPropagation()}>
        {/* Header */}
        <div className="drawer-header">
          <div className="drawer-title-row">
            <Layers size={20} className="icon-cyan" />
            <div>
              <h3 className="drawer-title">Citation & Source Preview</h3>
              <p className="drawer-subtitle">
                Retrieved grounding chunks & structural breadcrumbs ({contexts.length} candidate{contexts.length === 1 ? '' : 's'})
              </p>
            </div>
          </div>
          <button
            type="button"
            className="icon-btn-close"
            onClick={onClose}
            aria-label="Close Citation Preview"
            title="Close (Esc)"
          >
            <X size={18} />
          </button>
        </div>

        {/* Quick Doc Selector Tabs */}
        {contexts.length > 0 && (
          <div className="evidence-tabs-bar">
            {contexts.map((ctx, idx) => {
              const docTag = `Doc-${idx + 1}`;
              const isSelected = activeDocKey === docTag || activeIndex === idx;
              return (
                <button
                  type="button"
                  key={idx}
                  className={`evidence-tab-btn ${isSelected ? 'active' : ''}`}
                  onClick={() => onSelectDocKey && onSelectDocKey(docTag)}
                >
                  <span className="font-mono">[{docTag}]</span>
                  <span className="tab-doc-id">{ctx.doc_id || `Doc ${idx + 1}`}</span>
                </button>
              );
            })}
          </div>
        )}

        {/* Body Chunks List */}
        <div className="evidence-drawer-body">
          {contexts.length === 0 ? (
            <div className="empty-evidence-state">
              <Compass size={36} className="icon-dim" />
              <h4>No Evidence Candidates</h4>
              <p>No document chunks were retrieved for this query (Knowledge Gap detected).</p>
            </div>
          ) : (
            <div className="evidence-cards-list">
              {contexts.map((ctx, idx) => {
                const docTag = `Doc-${idx + 1}`;
                const isSelected = activeDocKey === docTag || activeIndex === idx;
                const matchBadge = getMatchTypeBadge(ctx.match_type);
                const verifyBadge = getVerificationBadge(docTag);
                const prov = ctx.provenance || provenanceMap[docTag] || null;
                const scoreDisplay = typeof ctx.score === 'number' ? ctx.score.toFixed(3) : '1.000';
                const chunkLabel = ctx.chunk_index !== null && ctx.chunk_index !== undefined
                  ? `Chunk #${ctx.chunk_index}`
                  : `Rank #${idx + 1}`;

                return (
                  <div
                    key={idx}
                    ref={isSelected ? activeCardRef : null}
                    className={`evidence-chunk-card ${isSelected ? 'highlighted-card' : ''}`}
                    onClick={() => onSelectDocKey && onSelectDocKey(docTag)}
                  >
                    {/* Card Header */}
                    <div className="evidence-chunk-header">
                      <div className="chunk-id-group">
                        <span className="chunk-tag-pill font-mono">[{docTag}]</span>
                        <span className="chunk-doc-title font-semibold">{ctx.doc_id || 'Document Chunk'}</span>
                        <span className="chunk-page-tag font-mono">Page {ctx.page_number || 1}</span>
                        <span className="chunk-page-tag font-mono">{chunkLabel}</span>
                      </div>
                      <div className="chunk-meta-badges">
                        <span className={`match-type-pill ${verifyBadge.class}`}>
                          {verifyBadge.icon}
                          {verifyBadge.label}
                        </span>
                        <span className={`match-type-pill ${matchBadge.class}`}>
                          {matchBadge.icon}
                          {matchBadge.label}
                        </span>
                        <span className="retrieval-score-pill font-mono" title="Hybrid Retrieval Rerank Score">
                          Score: {scoreDisplay}
                        </span>
                      </div>
                    </div>

                    {/* Structural Breadcrumb */}
                    <div className="structural-breadcrumb-row">
                      <Bookmark size={13} className="icon-faint" />
                      <span className="breadcrumb-label">Section:</span>
                      <span className="breadcrumb-path font-mono">
                        [{ctx.breadcrumbs || ctx.section_name || 'General'}]
                      </span>
                    </div>

                    {/* Grounding Premise Text Snippet */}
                    <div className="chunk-text-box">
                      <p className="chunk-text">{ctx.text || ctx.snippet}</p>
                    </div>

                    {/* Physical Provenance Coordinates if available */}
                    {prov && (
                      <div className="chunk-provenance-footer">
                        <div className="prov-item">
                          <MapPin size={12} className="icon-cyan" />
                          <span className="prov-label font-mono">
                            {prov.source_type === 'pdf' ? (
                              prov.bbox ? `BBox: [${prov.bbox.map((v) => Math.round(v)).join(', ')}]` : `Page ${prov.page || 1}`
                            ) : (
                              prov.row_index !== undefined ? `Table Row #${prov.row_index}` : 'Structured Row'
                            )}
                          </span>
                        </div>
                        {prov.sheet_name && (
                          <span className="prov-sheet font-mono">Sheet: {prov.sheet_name}</span>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="drawer-footer">
          <button type="button" className="btn-secondary full-width" onClick={onClose}>
            Close Source Preview (Esc)
          </button>
        </div>
      </div>
    </div>
  );
}
