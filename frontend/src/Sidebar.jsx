import React, { useState, useRef } from 'react';
import {
  Plus,
  MessageSquare,
  Trash2,
  Pencil,
  Check,
  X,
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
  UploadCloud,
} from 'lucide-react';

export default function Sidebar({
  user = null,
  onLogout,
  threads = [],
  activeThreadId = '',
  onNewChat,
  onSelectThread,
  onRenameThread,
  onDeleteThread,
  onClearThreads,
  documents = [],
  tables = [],
  activeSourceDir = '',
  onRefresh,
  refreshing = false,
  refreshStatus = null,
  onLoadFolder,
  loadingFolder = false,
  folderFeedback = null,
  onDismissFolderFeedback,
  onUploadFiles,
  uploadingFiles = false,
  uploadFeedback = null,
  onDismissUploadFeedback,
  vaultStatus = { status: 'idle', message: '' },
}) {
  const [vaultExpanded, setVaultExpanded] = useState(true);
  const [folderInput, setFolderInput] = useState('');
  const [editingThreadId, setEditingThreadId] = useState(null);
  const [editingTitle, setEditingTitle] = useState('');
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef(null);

  const handleFolderSubmit = (e) => {
    e.preventDefault();
    if (!onLoadFolder || loadingFolder) return;
    const target = folderInput.trim() || activeSourceDir;
    onLoadFolder(target);
  };

  const startEditingThread = (e, thread) => {
    e.stopPropagation();
    setEditingThreadId(thread.thread_id);
    setEditingTitle(thread.title || '');
  };

  const commitRename = (threadId) => {
    const trimmed = editingTitle.trim();
    const original = threads.find((t) => t.thread_id === threadId)?.title || '';
    setEditingThreadId(null);
    if (trimmed && trimmed !== original && onRenameThread) {
      onRenameThread(threadId, trimmed);
    }
  };

  const cancelRename = () => {
    setEditingThreadId(null);
    setEditingTitle('');
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (!uploadingFiles && !isDragging) {
      setIsDragging(true);
    }
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    if (uploadingFiles || !onUploadFiles) return;
    const droppedFiles = e.dataTransfer?.files;
    if (droppedFiles && droppedFiles.length > 0) {
      onUploadFiles(Array.from(droppedFiles));
    }
  };

  const handleFileInputChange = (e) => {
    const selected = e.target.files;
    if (selected && selected.length > 0 && onUploadFiles) {
      onUploadFiles(Array.from(selected));
    }
    e.target.value = '';
  };

  const formatThreadDate = (dateStr) => {
    if (!dateStr) return '';
    try {
      const d = new Date(dateStr);
      if (isNaN(d.getTime())) return '';
      const diffMs = Date.now() - d.getTime();
      const diffDays = Math.floor(diffMs / (1000 * 60 * 60 * 24));
      if (diffDays <= 0) return 'Today';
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
          type="button"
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
          <div className="section-header-actions">
            {threads.length > 1 && onClearThreads && (
              <button
                type="button"
                className="btn-clear-threads"
                onClick={onClearThreads}
                title="Clear all conversations"
              >
                Clear
              </button>
            )}
            <span className="count-badge">{threads.length}</span>
          </div>
        </div>

        <div className="threads-scroll-area">
          {threads.length === 0 ? (
            <div className="empty-threads-hint">No past conversations yet</div>
          ) : (
            threads.map((t) => {
              const isActive = t.thread_id === activeThreadId;
              const isEditing = editingThreadId === t.thread_id;

              return (
                <div
                  key={t.thread_id}
                  className={`thread-item ${isActive ? 'active' : ''}`}
                  onClick={() => {
                    if (!isEditing) onSelectThread(t.thread_id);
                  }}
                  title={t.title}
                >
                  <MessageSquare size={14} className="thread-icon" />
                  <div className="thread-content-block">
                    {isEditing ? (
                      <input
                        type="text"
                        className="thread-rename-input"
                        value={editingTitle}
                        onChange={(e) => setEditingTitle(e.target.value)}
                        onClick={(e) => e.stopPropagation()}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') {
                            e.preventDefault();
                            commitRename(t.thread_id);
                          } else if (e.key === 'Escape') {
                            e.preventDefault();
                            cancelRename();
                          }
                        }}
                        onBlur={() => commitRename(t.thread_id)}
                        autoFocus
                        aria-label="Rename conversation"
                      />
                    ) : (
                      <>
                        <span className="thread-title">{t.title || 'Untitled Session'}</span>
                        <span className="thread-date font-mono">{formatThreadDate(t.created_at)}</span>
                      </>
                    )}
                  </div>

                  {isEditing ? (
                    <div className="thread-item-actions" onClick={(e) => e.stopPropagation()}>
                      <button
                        type="button"
                        className="btn-thread-action confirm"
                        title="Save title"
                        onMouseDown={(e) => {
                          e.preventDefault();
                          commitRename(t.thread_id);
                        }}
                      >
                        <Check size={12} />
                      </button>
                      <button
                        type="button"
                        className="btn-thread-action"
                        title="Cancel"
                        onMouseDown={(e) => {
                          e.preventDefault();
                          cancelRename();
                        }}
                      >
                        <X size={12} />
                      </button>
                    </div>
                  ) : (
                    <div className="thread-item-actions">
                      {onRenameThread && (
                        <button
                          type="button"
                          className="btn-rename-thread"
                          title="Rename conversation"
                          onClick={(e) => startEditingThread(e, t)}
                        >
                          <Pencil size={12} />
                        </button>
                      )}
                      <button
                        type="button"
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
                  )}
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
            type="button"
            className={`btn-sync-mini ${refreshing ? 'syncing' : ''}`}
            onClick={(e) => {
              e.stopPropagation();
              onRefresh();
            }}
            disabled={refreshing || loadingFolder || uploadingFiles}
            title={`Sync & Re-index ${activeSourceDir || 'vault'} directory`}
          >
            <RefreshCw size={11} className={refreshing ? 'spin' : ''} />
            <span>{refreshing ? 'Syncing...' : 'Sync'}</span>
          </button>
        </div>

        {vaultStatus?.status === 'indexing' && (
          <div className="vault-status-banner-mini vault-restoring-banner">
            <Loader2 size={12} className="spin icon-cyan" />
            <span>{vaultStatus.message || 'Restoring memory & indexing vault...'}</span>
          </div>
        )}

        {refreshStatus && (
          <div
            className={`vault-status-banner-mini ${refreshStatus.isError ? 'is-error' : ''}`}
          >
            {refreshStatus.isError ? (
              <AlertCircle size={12} />
            ) : (
              <CheckCircle2 size={12} className="icon-emerald" />
            )}
            <span>{refreshStatus.message || refreshStatus}</span>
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
                disabled={loadingFolder || uploadingFiles}
                aria-label="Document vault folder path"
              />
              <button
                type="submit"
                className="btn-load-folder"
                disabled={loadingFolder || uploadingFiles}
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
                <span className="vault-feedback-text">{folderFeedback.message}</span>
                {onDismissFolderFeedback && (
                  <button
                    type="button"
                    className="btn-dismiss-banner"
                    onClick={onDismissFolderFeedback}
                    aria-label="Dismiss notification"
                  >
                    <X size={11} />
                  </button>
                )}
              </div>
            )}

            {/* Drag-and-Drop / Click-to-Browse File Upload */}
            <div
              className={`vault-dropzone ${isDragging ? 'is-dragging' : ''} ${
                uploadingFiles ? 'is-uploading' : ''
              }`}
              onDragEnter={handleDragOver}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              onClick={() => !uploadingFiles && fileInputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if ((e.key === 'Enter' || e.key === ' ') && !uploadingFiles) {
                  e.preventDefault();
                  fileInputRef.current?.click();
                }
              }}
              aria-label="Upload documents to vault"
            >
              <input
                ref={fileInputRef}
                type="file"
                multiple
                accept=".pdf,.csv,.tsv,.md,.rtf,.docx,.txt,.xlsx,.xls"
                onChange={handleFileInputChange}
                style={{ display: 'none' }}
              />
              {uploadingFiles ? (
                <div className="dropzone-state">
                  <Loader2 size={16} className="spin icon-cyan" />
                  <span className="dropzone-label">Uploading & indexing files...</span>
                </div>
              ) : (
                <div className="dropzone-state">
                  <UploadCloud size={16} className="icon-cyan" />
                  <span className="dropzone-label">
                    Drop files here or <strong>browse</strong>
                  </span>
                  <span className="dropzone-types font-mono">
                    .pdf .csv .tsv .md .rtf .docx .txt .xlsx
                  </span>
                </div>
              )}
            </div>

            {uploadFeedback && (
              <div
                className={`vault-folder-feedback ${
                  uploadFeedback.type === 'error' ? 'is-error' : 'is-success'
                }`}
              >
                {uploadFeedback.type === 'error' ? (
                  <AlertCircle size={12} />
                ) : (
                  <CheckCircle2 size={12} />
                )}
                <div className="vault-feedback-text">
                  <div>{uploadFeedback.message}</div>
                  {Array.isArray(uploadFeedback.details) && uploadFeedback.details.length > 0 && (
                    <div className="upload-details-list font-mono">
                      {uploadFeedback.details.map((item, idx) => (
                        <div key={idx} className={item.status === 'error' ? 'text-rose' : ''}>
                          {item.filename}:{' '}
                          {item.status === 'indexed'
                            ? `${item.chunks_indexed} chunk${item.chunks_indexed === 1 ? '' : 's'}`
                            : item.error || 'failed'}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
                {onDismissUploadFeedback && (
                  <button
                    type="button"
                    className="btn-dismiss-banner"
                    onClick={onDismissUploadFeedback}
                    aria-label="Dismiss upload feedback"
                  >
                    <X size={11} />
                  </button>
                )}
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
                  <div className="empty-catalog-hint">
                    No vault documents yet. Load a folder path above or drop files to index.
                  </div>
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
