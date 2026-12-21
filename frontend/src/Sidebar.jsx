import React, { useState } from 'react';
import {
  Plus,
  MessageSquare,
  Trash2,
  ChevronDown,
  ChevronRight,
  FolderGit2,
  RefreshCw,
  FileText,
  Database,
  Table,
  CheckCircle2,
  Shield,
  FolderOpen,
  AlertCircle,
  Loader2,
  LogOut,
  User as UserIcon,
} from 'lucide-react';

export default function Sidebar({
  user = null,
  onLogout,
  threads = [],
  activeThreadId = '',
  onNewChat,
  onSelectThread,
  onDeleteThread,
  documents = [],
  tables = [],
  activeSourceDir = '',
  onRefresh,
  refreshing = false,
  refreshStatus = null,
  onLoadFolder,
  loadingFolder = false,
  folderFeedback = null,
}) {
  const [vaultExpanded, setVaultExpanded] = useState(false);
  const [folderInput, setFolderInput] = useState('');

  const handleFolderSubmit = (e) => {
    e.preventDefault();
    if (!onLoadFolder || loadingFolder) return;
    const target = folderInput.trim() || activeSourceDir;
    onLoadFolder(target);
  };

  const formatThreadDate = (dateStr) => {
    if (!dateStr) return '';
    try {
      const d = new Date(dateStr);
      if (isNaN(d.getTime())) return '';
      const now = new Date();
      const diffDays = Math.floor((now - d) / (1000 * 60 * 60 * 24));
      if (diffDays === 0) return 'Today';
      if (diffDays === 1) return 'Yesterday';
      if (diffDays < 7) return `${diffDays}d ago`;
      return d.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
    } catch {
      return '';
    }
  };

  return (
    <aside className="sidebar-container glass-panel">
      {/* Brand Header */}
      <div className="sidebar-brand">
        <div className="brand-icon-wrapper">
          <Shield size={20} className="brand-shield" />
        </div>
        <div>
          <h1 className="brand-title">TrustRAG</h1>
          <p className="brand-subtitle">Verifiable AI & Lineage</p>
        </div>
      </div>

      {/* Prominent New Chat Action */}
      <div className="new-chat-wrapper">
        <button
          className="btn-new-chat"
          onClick={onNewChat}
          title="Start a new conversation thread"
        >
          <Plus size={16} />
          <span>New Chat</span>
        </button>
      </div>

      {/* Conversations Thread History Section */}
      <div className="threads-section">
        <div className="section-header-row">
          <span className="section-title">Conversations</span>
          <span className="count-badge">{threads.length}</span>
        </div>

        <div className="threads-scroll-area">
          {threads.length === 0 ? (
            <div className="empty-threads-hint">No past conversations</div>
          ) : (
            threads.map((t) => {
              const isActive = t.thread_id === activeThreadId;
              return (
                <div
                  key={t.thread_id}
                  className={`thread-item ${isActive ? 'active' : ''}`}
                  onClick={() => onSelectThread(t.thread_id)}
                  title={t.title}
                >
                  <MessageSquare size={14} className="thread-icon" />
                  <div className="thread-content-block">
                    <span className="thread-title">{t.title || 'Untitled Session'}</span>
                    <span className="thread-date font-mono">{formatThreadDate(t.created_at)}</span>
                  </div>
                  <button
                    className="btn-delete-thread"
                    title="Delete conversation"
                    onClick={(e) => {
                      e.stopPropagation();
                      onDeleteThread(t.thread_id);
                    }}
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
              );
            })
          )}
        </div>
      </div>

      {/* Collapsible Document Vault Section */}
      <div className="vault-collapsible-wrapper">
        <div
          className="vault-toggle-bar"
          onClick={() => setVaultExpanded((prev) => !prev)}
        >
          <div className="vault-title-group">
            {vaultExpanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
            <FolderGit2 size={15} className="icon-cyan" />
            <span className="vault-title">Document Vault</span>
          </div>

          <button
            className={`btn-sync-mini ${refreshing ? 'syncing' : ''}`}
            onClick={(e) => {
              e.stopPropagation();
              onRefresh();
            }}
            disabled={refreshing}
            title={`Sync & Re-index ${activeSourceDir || 'data/raw'} directory`}
          >
            <RefreshCw size={11} className={refreshing ? 'spin' : ''} />
            <span>{refreshing ? 'Syncing...' : 'Sync'}</span>
          </button>
        </div>

        {refreshStatus && (
          <div className="vault-status-banner-mini">
            <CheckCircle2 size={12} className="icon-emerald" />
            <span>{refreshStatus}</span>
          </div>
        )}

        {vaultExpanded && (
          <div className="vault-expanded-content">
            <div className="vault-source-subhint">
              <span>Active:</span>
              <code className="font-mono vault-source-path" title={activeSourceDir || 'Not configured'}>
                {activeSourceDir || 'Not set'}
              </code>
            </div>

            <form className="vault-folder-form" onSubmit={handleFolderSubmit}>
              <input
                type="text"
                className="vault-folder-input font-mono"
                value={folderInput}
                onChange={(e) => setFolderInput(e.target.value)}
                placeholder={activeSourceDir || 'Enter folder path...'}
                disabled={loadingFolder}
                aria-label="Document vault folder path"
              />
              <button
                type="submit"
                className="btn-load-folder"
                disabled={loadingFolder}
                title="Load and index documents from directory"
              >
                {loadingFolder ? (
                  <>
                    <Loader2 size={11} className="spin" />
                    <span>Loading...</span>
                  </>
                ) : (
                  <>
                    <FolderOpen size={11} />
                    <span>Load Folder</span>
                  </>
                )}
              </button>
            </form>

            {folderFeedback && (
              <div
                className={`vault-folder-feedback ${
                  folderFeedback.type === 'error' ? 'is-error' : 'is-success'
                }`}
                title={folderFeedback.message}
              >
                {folderFeedback.type === 'error' ? (
                  <AlertCircle size={12} />
                ) : (
                  <CheckCircle2 size={12} />
                )}
                <span>{folderFeedback.message}</span>
              </div>
            )}

            {/* Document Ingestion Catalog */}
            <div className="catalog-group">
              <div className="catalog-header-row">
                <div className="group-title">
                  <FileText size={13} />
                  <span>Active Documents</span>
                </div>
                <span className="count-badge">{documents.length}</span>
              </div>

              <div className="catalog-list">
                {documents.length === 0 ? (
                  <div className="empty-catalog-hint">No documents found</div>
                ) : (
                  documents.map((doc, idx) => (
                    <div key={idx} className="catalog-item" title={doc}>
                      <FileText size={12} className="item-icon doc" />
                      <span className="item-name font-mono">{doc}</span>
                      <span className="status-badge-mini">Indexed</span>
                    </div>
                  ))
                )}
              </div>
            </div>

            {/* DuckDB Tabular Catalogs */}
            <div className="catalog-group">
              <div className="catalog-header-row">
                <div className="group-title">
                  <Database size={13} />
                  <span>DuckDB Tables</span>
                </div>
                <span className="count-badge tabular">{tables.length}</span>
              </div>

              <div className="catalog-list">
                {tables.length === 0 ? (
                  <div className="empty-catalog-hint">No tables registered</div>
                ) : (
                  tables.map((table, idx) => (
                    <div key={idx} className="catalog-item" title={table}>
                      <Table size={12} className="item-icon table" />
                      <span className="item-name font-mono">{table}</span>
                      <span className="status-badge-mini tabular">SQL</span>
                    </div>
                  ))
                )}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Footer User Identity & Sign Out */}
      <div className="sidebar-footer">
        <div className="sidebar-user-row">
          <div className="sidebar-user-badge" title={user?.email || user?.username || 'Signed in user'}>
            <UserIcon size={13} className="icon-cyan" />
            <span className="sidebar-username font-mono">{user?.username || 'user'}</span>
          </div>
          {onLogout && (
            <button
              type="button"
              className="btn-sign-out"
              onClick={onLogout}
              title="Sign out"
            >
              <LogOut size={12} />
              <span>Sign Out</span>
            </button>
          )}
        </div>
        <div className="system-status-indicator">
          <span className="pulse-dot"></span>
          <span>Engine Connected</span>
        </div>
      </div>
    </aside>
  );
}
