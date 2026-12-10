import React from 'react';
import {
  X,
  ShieldCheck,
  AlertTriangle,
  AlertOctagon,
  CheckCircle2,
  Award,
  Zap,
  Clock,
  Compass,
  FileSearch,
  ExternalLink,
} from 'lucide-react';

export default function TrustAuditDrawer({ isOpen, onClose, auditData }) {
  if (!isOpen || !auditData) return null;

  const {
    trust_score,
    trust_verdict,
    verdict,
    grounding_mode,
    gap_reason,
    source_attribution,
    claims = [],
    audits = [],
    latency_breakdown = {},
  } = auditData;

  const allClaims = audits.length > 0 ? audits : claims;
  const isFallback = grounding_mode === 'open_world_fallback' || (!grounding_mode && trust_score === 0.0);
  const scorePercent = isFallback ? 0 : Math.round((trust_score ?? 100));

  const getVerdictStyle = (v) => {
    switch (v?.toUpperCase()) {
      case 'ENTAILED':
      case 'PASS':
        return {
          badgeClass: 'badge-pass',
          icon: <CheckCircle2 size={13} />,
          label: 'ENTAILED',
        };
      case 'NEUTRAL':
      case 'WARN':
        return {
          badgeClass: 'badge-warn',
          icon: <AlertTriangle size={13} />,
          label: 'NEUTRAL',
        };
      case 'CONTRADICTION':
      case 'TRIGGER_REWRITE':
      case 'FAIL':
        return {
          badgeClass: 'badge-fail',
          icon: <AlertOctagon size={13} />,
          label: 'CONTRADICTION',
        };
      case 'UNVERIFIED_OPEN_WORLD':
        return {
          badgeClass: 'badge-fallback',
          icon: <Compass size={13} />,
          label: 'OPEN WORLD (UNVERIFIED)',
        };
      default:
        return {
          badgeClass: 'badge-pass',
          icon: <ShieldCheck size={13} />,
          label: v || 'VERIFIED',
        };
    }
  };

  const activeVerdict = verdict || trust_verdict || (isFallback ? 'UNVERIFIED_OPEN_WORLD' : 'PASS');
  const overallStyle = getVerdictStyle(activeVerdict);

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <div className="drawer-panel glass-panel" onClick={(e) => e.stopPropagation()}>
        {/* Header */}
        <div className="drawer-header">
          <div className="drawer-title-row">
            <ShieldCheck size={20} className={isFallback ? 'icon-amber' : 'icon-emerald'} />
            <div>
              <h3 className="drawer-title">DeBERTa-v3 Faithfulness Audit</h3>
              <p className="drawer-subtitle">
                {isFallback
                  ? 'Open-World Parametric Mode &bull; Claim Verification Gate'
                  : 'Closed-World Atomic Proposition Premise Adjudication'}
              </p>
            </div>
          </div>
          <button className="icon-btn-close" onClick={onClose} aria-label="Close Drawer">
            <X size={18} />
          </button>
        </div>

        {/* Aggregate Trust Score Card */}
        <div className={`drawer-summary-card ${isFallback ? 'fallback-mode-card' : ''}`}>
          <div className="summary-left">
            <span className="summary-label">
              {isFallback ? 'Knowledge Gap State' : 'Aggregated Trust Score'}
            </span>
            <div className="score-display">
              <span className={`score-number ${overallStyle.badgeClass}`}>
                {scorePercent}%
              </span>
              <span className={`verdict-pill ${overallStyle.badgeClass}`}>
                {overallStyle.icon}
                {isFallback ? 'UNVERIFIED OPEN WORLD' : activeVerdict}
              </span>
            </div>
            <div className="summary-attribution-pill">
              <span className="font-mono text-xs">
                Attribution: {source_attribution || (isFallback ? 'OPEN_WORLD_GENERAL_KNOWLEDGE' : 'INTERNAL_DOCUMENT_VAULT')}
              </span>
            </div>
          </div>
          <div className="summary-right">
            <Award size={36} className={isFallback ? 'icon-amber-dim' : 'icon-faint'} />
          </div>
        </div>

        {/* Execution Latency Tracer Breakdown */}
        {latency_breakdown && Object.keys(latency_breakdown).length > 0 && (
          <div className="latency-tracer-section">
            <div className="latency-tracer-header">
              <Clock size={13} className="icon-cyan" />
              <span className="font-semibold text-xs tracking-wider uppercase">Pipeline Latency Breakdown</span>
            </div>
            <div className="latency-chips-grid">
              {Object.entries(latency_breakdown).map(([stage, durMs]) => (
                <div key={stage} className="latency-chip">
                  <span className="stage-name">{stage}</span>
                  <span className="stage-duration font-mono">{durMs}ms</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Open-World Fallback Banner */}
        {isFallback && (
          <div className="open-world-audit-banner">
            <AlertTriangle size={18} className="icon-amber" />
            <div className="banner-text">
              <strong>Claim-level NLI verification bypassed for parametric generation.</strong>
              <p>
                Reason: {gap_reason || 'NO_CANDIDATES'}. The system identified that internal documents lack
                sufficient evidence for this inquiry and routed the query to open-world general knowledge.
              </p>
            </div>
          </div>
        )}

        {/* Atomic Claims List */}
        <div className="drawer-content">
          <div className="claims-header-row">
            <h4>Deconstructed Atomic Claims ({allClaims.length})</h4>
            <span className="claims-meta-tag font-mono">
              {isFallback ? 'Bypassed' : 'Faithfulness Threshold ≥ 85%'}
            </span>
          </div>

          {allClaims.length === 0 ? (
            <div className="empty-claims">
              {isFallback ? (
                <>
                  <Compass size={32} className="icon-amber-dim" />
                  <p>Claim-level NLI verification bypassed for parametric generation.</p>
                </>
              ) : (
                <>
                  <ShieldCheck size={32} className="icon-dim" />
                  <p>No atomic claims recorded for this draft synthesis.</p>
                </>
              )}
            </div>
          ) : (
            <div className="claims-list">
              {allClaims.map((claim, idx) => {
                const claimVerdict = claim.verdict || claim.label || 'ENTAILED';
                const claimStyle = getVerdictStyle(claimVerdict);
                const confidencePct = Math.round(
                  (claim.confidence && claim.confidence <= 1.0 ? claim.confidence * 100 : claim.confidence) ?? 95
                );

                return (
                  <div key={claim.claim_id || idx} className={`claim-card border-${claimStyle.badgeClass}`}>
                    <div className="claim-card-header">
                      <div className="claim-id-tag font-mono">
                        <span>Claim #{idx + 1}</span>
                        {claim.cited_doc_id && (
                          <span className="claim-cited-pill">[{claim.cited_doc_id}]</span>
                        )}
                      </div>
                      <div className="claim-badges">
                        <span className={`badge-verdict ${claimStyle.badgeClass}`}>
                          {claimStyle.icon}
                          {claimStyle.label}
                        </span>
                        <span className="badge-confidence font-mono">
                          {confidencePct}% Conf
                        </span>
                      </div>
                    </div>

                    <div className="claim-text">
                      "{claim.claim_text}"
                    </div>

                    {claim.cited_premise && (
                      <div className="cited-premise-box">
                        <span className="premise-label">Target Premise Grounding:</span>
                        <p className="premise-text font-mono">{claim.cited_premise}</p>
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
          <button className="btn-secondary full-width" onClick={onClose}>
            Close Audit Inspector
          </button>
        </div>
      </div>
    </div>
  );
}
