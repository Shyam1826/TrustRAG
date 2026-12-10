import React, { useState } from 'react';
import {
  User,
  Bot,
  ShieldCheck,
  AlertTriangle,
  AlertOctagon,
  FileSearch,
  Globe,
  Database,
  Layers,
  FileText,
  HelpCircle,
  ExternalLink,
} from 'lucide-react';
import DuckDBInspector from './DuckDBInspector';

export default function MessageItem({
  message,
  onCitationClick,
  onCitationHover,
  onInspectAudit,
  onInspectEvidence,
}) {
  const [hoveredDoc, setHoveredDoc] = useState(null);
  const isUser = message.role === 'user';

  // Grounding mode detection
  const groundingMode = message.grounding_mode || (message.trust_score === 0.0 ? 'open_world_fallback' : 'closed_world');
  const isOpenWorld = groundingMode === 'open_world_fallback';
  const isClosedWorld = !isOpenWorld;

  const trustScore = message.trust_score;
  const trustVerdict = message.verdict || message.trust_verdict || (isOpenWorld ? 'UNVERIFIED_OPEN_WORLD' : 'PASS');
  const gapReason = message.gap_reason;
  const provenanceMap = message.provenance_map || {};
  const contexts = message.contexts || message.citations || [];
  const audits = message.audits || message.claims || [];

  // Formatter for Top Status Badge
  const getDualModePills = () => {
    if (isUser) return null;

    if (isOpenWorld) {
      return (
        <div className="dual-mode-badges-row">
          {/* Top Amber Status Pill */}
          <div className="status-pill status-pill-amber" title={`Trigger: ${gapReason || 'Out of Vault'}`}>
            <AlertTriangle size={13} className="icon-amber" />
            <span className="font-semibold">Knowledge Gap Detected</span>
            {gapReason && <span className="gap-reason-badge font-mono">{gapReason}</span>}
          </div>

          {/* Attribution Pill */}
          <div className="attribution-pill attribution-pill-open">
            <Globe size={13} className="icon-cyan" />
            <span>Open-World Knowledge</span>
          </div>

          {/* Trust Score Badge */}
          <div className="trust-score-badge trust-score-amber font-mono">
            <span>0% Unverified (Open World)</span>
          </div>

          {/* Audit Button */}
          <button
            type="button"
            className="btn-inspect-audit"
            onClick={() => onInspectAudit && onInspectAudit(message)}
            title="Inspect audit breakdown and bypassed NLI claims"
          >
            <FileSearch size={13} />
            <span>Audit</span>
          </button>
        </div>
      );
    }

    // Closed-World State
    const pct = typeof trustScore === 'number'
      ? (trustScore <= 1.0 ? Math.round(trustScore * 100) : Math.round(trustScore))
      : 100;

    let verdictClass = 'verdict-pass';
    let verdictIcon = <ShieldCheck size={14} className="icon-emerald" />;

    if (trustVerdict === 'WARN' || pct < 85) {
      verdictClass = 'verdict-warn';
      verdictIcon = <AlertTriangle size={14} className="icon-amber" />;
    } else if (trustVerdict === 'TRIGGER_REWRITE' || trustVerdict === 'FAIL' || pct < 70) {
      verdictClass = 'verdict-fail';
      verdictIcon = <AlertOctagon size={14} className="icon-rose" />;
    }

    return (
      <div className="dual-mode-badges-row">
        {/* Emerald Status Pill */}
        <div className="status-pill status-pill-emerald">
          {verdictIcon}
          <span className="font-semibold">Grounded & Verified</span>
          <span className={`exact-score-tag ${verdictClass} font-mono`}>
            {pct}% {trustVerdict}
          </span>
        </div>

        {/* Document Attribution Pill */}
        <div className="attribution-pill attribution-pill-vault" title="Grounded in Enterprise Internal Document Vault">
          <FileText size={13} className="icon-emerald" />
          <span>Internal Document Vault</span>
          {contexts.length > 0 && (
            <span className="doc-count-badge font-mono">{contexts.length} docs</span>
          )}
        </div>

        {/* Evidence Button */}
        {contexts.length > 0 && (
          <button
            type="button"
            className="btn-inspect-evidence"
            onClick={() => onInspectEvidence && onInspectEvidence(message)}
            title="Inspect retrieved candidates, structural breadcrumbs, and scores"
          >
            <Layers size={13} />
            <span>Evidence ({contexts.length})</span>
          </button>
        )}

        {/* Audit Button */}
        {audits.length > 0 && (
          <button
            type="button"
            className="btn-inspect-audit"
            onClick={() => onInspectAudit && onInspectAudit(message)}
            title="Inspect claim-level DeBERTa NLI audits"
          >
            <FileSearch size={13} />
            <span>Audit ({audits.length} Claims)</span>
          </button>
        )}
      </div>
    );
  };

  // Convert raw text into markdown-like elements with interactive [Doc-X] citation chips
  const renderFormattedText = (rawContent) => {
    if (!rawContent) return null;

    let text = rawContent;
    // Strip redundant pre-appended notice if it starts with standard disclaimer
    const disclaimerPrefix = "⚠️ Notice: The provided documentation does not contain sufficient information";
    if (isOpenWorld && text.startsWith(disclaimerPrefix)) {
      const rest = text.slice(text.indexOf('\n\n') > -1 ? text.indexOf('\n\n') + 2 : disclaimerPrefix.length).trim();
      text = rest;
    }

    // Split on [Doc-X] citation tags
    const regex = /\[(Doc-\d+)\]/g;
    const parts = [];
    let lastIdx = 0;
    let match;

    while ((match = regex.exec(text)) !== null) {
      const matchStart = match.index;
      const matchEnd = regex.lastIndex;
      const docKey = match[1];

      // Text before citation
      if (matchStart > lastIdx) {
        parts.push(text.slice(lastIdx, matchStart));
      }

      // Check if context or coordinate exists for this citation
      const matchIndex = parseInt(docKey.replace(/\D/g, ''), 10) - 1;
      const targetCtx = contexts && contexts[matchIndex] ? contexts[matchIndex] : null;
      const coord = provenanceMap[docKey] || (targetCtx ? targetCtx.provenance : null);
      const breadcrumb = targetCtx ? (targetCtx.breadcrumbs || targetCtx.section_name) : null;

      parts.push(
        <button
          key={`cite-${matchStart}`}
          className="citation-pill font-mono"
          onClick={() => {
            if (onCitationClick) {
              onCitationClick(docKey, coord, targetCtx, message);
            }
          }}
          onMouseEnter={() => {
            setHoveredDoc(docKey);
            if (onCitationHover) onCitationHover(docKey);
          }}
          onMouseLeave={() => setHoveredDoc(null)}
          title={`Click to expand ${docKey} ${breadcrumb ? `(${breadcrumb})` : ''} in Evidence Inspector`}
        >
          <span className="cite-bracket">[</span>
          <span className="cite-key">{docKey}</span>
          <span className="cite-bracket">]</span>
        </button>
      );

      lastIdx = matchEnd;
    }

    if (lastIdx < text.length) {
      parts.push(text.slice(lastIdx));
    }

    return parts;
  };

  return (
    <div className={`message-item-wrapper ${isUser ? 'user-message' : 'assistant-message'}`}>
      <div className="message-avatar">
        {isUser ? <User size={16} /> : <Bot size={16} />}
      </div>

      <div className="message-bubble glass-panel">
        {!isUser && (
          <div className="message-header-row">
            <div className="assistant-title-group">
              <span className="assistant-name">TrustRAG Verified Assistant</span>
              {message.route && (
                <span className="route-indicator-pill font-mono">
                  {message.route.includes('DuckDB') ? <Database size={11} className="icon-amber" /> : null}
                  {message.route}
                </span>
              )}
            </div>
            {getDualModePills()}
          </div>
        )}

        <div className="message-body">
          {/* Knowledge Gap Distinct Warning Alert Box */}
          {isOpenWorld && (
            <div className="knowledge-gap-alert-box">
              <div className="alert-box-header">
                <AlertTriangle size={16} className="icon-amber" />
                <strong className="alert-title">Notice: Insufficient Vault Documentation</strong>
                {gapReason && (
                  <span className="gap-reason-tag font-mono">Reason: {gapReason}</span>
                )}
              </div>
              <p className="alert-message">
                The provided documentation does not contain sufficient information to answer this inquiry.
                The following response is generated using open-world general knowledge and is not verified
                against your document vault.
              </p>
            </div>
          )}

          {/* Assistant Text Draft */}
          <div className="message-content-text">
            {renderFormattedText(message.content)}
          </div>

          {/* Relational DuckDB Inspector - Strict Turn-Level Isolation */}
          {!isUser &&
            message.route === 'DuckDB SQL' &&
            Boolean(message.sql_query) &&
            message.grounding_mode !== 'open_world_fallback' && (
              <div className="message-duckdb-block">
                <DuckDBInspector
                  sqlQuery={message.sql_query}
                  tabularResults={message.tabular_results || []}
                  route={message.route}
                />
              </div>
          )}
        </div>
      </div>
    </div>
  );
}
