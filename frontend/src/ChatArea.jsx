import React, { useState, useRef, useEffect } from 'react';
import { Send, Sparkles, Loader2, Database, FolderOpen } from 'lucide-react';
import MessageItem from './MessageItem';

export default function ChatArea({
  messages = [],
  onSendMessage,
  loading,
  onCitationClick,
  onCitationHover,
  onInspectAudit,
  onInspectEvidence,
  activeThreadId = '',
  activeThreadTitle = '',
  hasDocuments = false,
  vaultRestoring = false,
  vaultStatusMessage = '',
}) {
  const [inputQuery, setInputQuery] = useState('');
  const messagesEndRef = useRef(null);
  const textareaRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, loading]);

  useEffect(() => {
    const el = textareaRef.current;
    if (el) {
      el.style.height = 'auto';
      el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
    }
  }, [inputQuery]);

  const handleSubmit = (e) => {
    e?.preventDefault();
    if (!inputQuery.trim() || loading) return;
    onSendMessage(inputQuery);
    setInputQuery('');
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  return (
    <main className="chat-container">
      {/* Top Header Bar */}
      <header className="chat-header">
        <div className="header-left">
          <div className="header-title-group">
            <h2 className="header-title">TrustRAG Enterprise Console</h2>
            <span className="header-badge">
              <span className="live-dot"></span>
              Dual-Mode Grounding & Faithfulness Engine Active
            </span>
          </div>
        </div>

        <div className="header-right">
          {vaultRestoring && (
            <div className="header-restoring-pill" title={vaultStatusMessage || 'Restoring memory & indexing vault...'}>
              <Loader2 size={13} className="spin icon-cyan" />
              <span>Restoring memory &amp; indexing vault...</span>
            </div>
          )}
          <div className="header-meta-pill" title="In-Memory DuckDB Analytical Engine Ready">
            <Database size={13} className="header-icon-accent" />
            <span>DuckDB SQL Engine</span>
          </div>
          <div className="header-tenant-pill" title={activeThreadTitle || activeThreadId}>
            <span className="tenant-dot"></span>
            <span className="tenant-text">
              {activeThreadTitle ? (activeThreadTitle.length > 22 ? activeThreadTitle.slice(0, 22) + '...' : activeThreadTitle) : (activeThreadId || 'default_thread')}
            </span>
          </div>
        </div>
      </header>

      {/* Messages Scroll Area */}
      <div className="messages-scroll-area">
        {messages.length === 0 ? (
          <div className="welcome-banner">
            <div className="welcome-glow-icon">
              {hasDocuments ? (
                <Sparkles size={30} className="icon-cyan" />
              ) : (
                <FolderOpen size={30} className="icon-cyan" />
              )}
            </div>
            <h2 className="welcome-title">
              {hasDocuments ? 'Enterprise Trust Observability Console' : 'Welcome to Your Isolated Vault'}
            </h2>
            <p className="welcome-subtitle">
              {hasDocuments ? (
                <>
                  Every synthesized claim is verified via DeBERTa-v3 NLI against exact parent coordinates.
                  Inquiries outside indexed vault documentation dynamically trigger <strong>Knowledge Gap Detection</strong> with
                  disclaimed open-world routing.
                </>
              ) : (
                <>
                  Load a local folder path or drag-and-drop files (<code>.pdf</code>, <code>.csv</code>,{' '}
                  <code>.md</code>, <code>.rtf</code>, <code>.docx</code>, <code>.xlsx</code>) in the{' '}
                  <strong>Document Vault</strong> sidebar to ground answers in your private documents.
                </>
              )}
            </p>
          </div>
        ) : (
          <div className="messages-list">
            {messages.map((msg, idx) => (
              <MessageItem
                key={msg.id || idx}
                message={msg}
                onCitationClick={onCitationClick}
                onCitationHover={onCitationHover}
                onInspectAudit={onInspectAudit}
                onInspectEvidence={onInspectEvidence}
              />
            ))}

            {loading && (
              <div className="message-item-wrapper assistant-message">
                <div className="message-avatar">
                  <Loader2 size={16} className="spin icon-accent" />
                </div>
                <div className="message-bubble glass-panel loading-bubble">
                  <div className="loading-state-content">
                    <span className="pulsing-text">Synthesizing draft & executing DeBERTa-v3 NLI verification...</span>
                    <span className="loading-subtext text-xs text-muted">Checking knowledge gap floor & parent coordinates</span>
                  </div>
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>
        )}
      </div>

      {/* Input Composer Dock */}
      <div className="composer-dock">
        <form className="composer-form glass-panel" onSubmit={handleSubmit}>
          <textarea
            ref={textareaRef}
            className="composer-textarea"
            placeholder={
              vaultRestoring
                ? 'Restoring memory & indexing vault — ready momentarily...'
                : 'Ask a question across indexed documents and tables (Enter to send)...'
            }
            value={inputQuery}
            onChange={(e) => setInputQuery(e.target.value)}
            onKeyDown={handleKeyDown}
            rows={1}
            disabled={loading || vaultRestoring}
          />
          <button
            type="submit"
            className="btn-send"
            disabled={!inputQuery.trim() || loading || vaultRestoring}
            title={vaultRestoring ? 'Waiting for vault restoration...' : 'Send query'}
          >
            {loading || vaultRestoring ? <Loader2 size={16} className="spin" /> : <Send size={16} />}
          </button>
        </form>
        <div className="composer-hint font-mono">
          DeBERTa-v3 Groundedness Gate &bull; DuckDB Relational Router &bull; Shift + Enter for newline
        </div>
      </div>
    </main>
  );
}
