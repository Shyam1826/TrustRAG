import React, { useState, useEffect, useCallback, useRef } from 'react';
import Sidebar from './Sidebar';
import ChatArea from './ChatArea';
import AuthScreen from './AuthScreen';
import ProvenanceModal from './ProvenanceModal';
import TrustAuditDrawer from './TrustAuditDrawer';
import EvidenceInspectorDrawer from './EvidenceInspectorDrawer';
import './App.css';

const TOKEN_STORAGE_KEY = 'trustrag_jwt_token';
const USER_STORAGE_KEY = 'trustrag_auth_user';

export default function App() {
  const [token, setToken] = useState(() => localStorage.getItem(TOKEN_STORAGE_KEY) || '');
  const [currentUser, setCurrentUser] = useState(() => {
    try {
      const raw = localStorage.getItem(USER_STORAGE_KEY);
      return raw ? JSON.parse(raw) : null;
    } catch {
      return null;
    }
  });
  const [authNotice, setAuthNotice] = useState(null);
  const [vaultStatus, setVaultStatus] = useState({ status: 'idle', message: '', progress: null });
  const prevVaultStatusRef = useRef('idle');

  const [threads, setThreads] = useState([]);
  const [activeThreadId, setActiveThreadId] = useState('default_thread');
  const [messages, setMessages] = useState([]);
  const [documents, setDocuments] = useState([]);
  const [tables, setTables] = useState([]);
  const [activeSourceDir, setActiveSourceDir] = useState('');
  const [loading, setLoading] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [refreshStatus, setRefreshStatus] = useState(null);
  const [loadingFolder, setLoadingFolder] = useState(false);
  const [folderFeedback, setFolderFeedback] = useState(null);
  const [uploadingFiles, setUploadingFiles] = useState(false);
  const [uploadFeedback, setUploadFeedback] = useState(null);

  // Inspector & Modal State
  const [activeProvenance, setActiveProvenance] = useState(null);
  const [activeAudit, setActiveAudit] = useState(null);
  const [activeEvidence, setActiveEvidence] = useState(null);

  const API_BASE = '/api';

  const resetWorkspaceState = useCallback(() => {
    setThreads([]);
    setActiveThreadId('default_thread');
    setMessages([]);
    setDocuments([]);
    setTables([]);
    setActiveSourceDir('');
    setFolderFeedback(null);
    setUploadFeedback(null);
    setRefreshStatus(null);
    setVaultStatus({ status: 'idle', message: '', progress: null });
    prevVaultStatusRef.current = 'idle';
    setActiveProvenance(null);
    setActiveAudit(null);
    setActiveEvidence(null);
  }, []);

  const handleUnauthorized = useCallback(
    (notice = 'Session expired. Please sign in again.') => {
      localStorage.removeItem(TOKEN_STORAGE_KEY);
      localStorage.removeItem(USER_STORAGE_KEY);
      setToken('');
      setCurrentUser(null);
      resetWorkspaceState();
      if (notice) {
        setAuthNotice(notice);
      }
    },
    [resetWorkspaceState]
  );

  const handleLogout = useCallback(() => {
    handleUnauthorized(null);
  }, [handleUnauthorized]);

  const authFetch = useCallback(
    async (url, options = {}, explicitToken = null) => {
      const activeToken = explicitToken || token;
      const headers = {
        ...(options.headers || {}),
        ...(activeToken ? { Authorization: `Bearer ${activeToken}` } : {}),
      };
      const res = await fetch(url, { ...options, headers });
      if (res.status === 401) {
        handleUnauthorized('Your session is invalid or expired. Please sign in again.');
      }
      return res;
    },
    [token, handleUnauthorized]
  );

  const fetchCatalogs = useCallback(
    async (explicitToken = null) => {
      try {
        const res = await authFetch(`${API_BASE}/documents`, {}, explicitToken);
        if (res.ok) {
          const data = await res.json();
          setDocuments(data.documents || []);
          setTables(data.tables || []);
          setActiveSourceDir(data.active_source_dir || '');
        }
      } catch (err) {
        console.error('Failed to load documents catalog:', err);
      }
    },
    [authFetch]
  );

  const fetchThreads = useCallback(
    async (explicitToken = null) => {
      try {
        const res = await authFetch(`${API_BASE}/threads`, {}, explicitToken);
        if (res.ok) {
          const data = await res.json();
          setThreads(data || []);
          return data;
        }
      } catch (err) {
        console.error('Failed to load conversation threads:', err);
      }
      return [];
    },
    [authFetch]
  );

  const fetchThreadMessages = useCallback(
    async (threadId, explicitToken = null) => {
      if (!threadId) return;
      try {
        const res = await authFetch(
          `${API_BASE}/threads/${encodeURIComponent(threadId)}/messages`,
          {},
          explicitToken
        );
        if (res.ok) {
          const hist = await res.json();
          const sanitizedHist = (hist || []).map((m) => ({
            ...m,
            route: m.route || 'Hybrid Narrative',
            sql_query: m.route === 'DuckDB SQL' ? m.sql_query || null : null,
            tabular_results: m.route === 'DuckDB SQL' ? m.tabular_results || null : null,
          }));
          setMessages(sanitizedHist);
        }
      } catch (err) {
        console.error(`Failed to load messages for thread ${threadId}:`, err);
      }
    },
    [authFetch]
  );

  const fetchVaultStatus = useCallback(
    async (explicitToken = null) => {
      try {
        const res = await authFetch(`${API_BASE}/vault/status`, {}, explicitToken);
        if (res.ok) {
          const data = await res.json();
          const nextStatus = data.status || 'idle';
          const prevStatus = prevVaultStatusRef.current;
          prevVaultStatusRef.current = nextStatus;

          setVaultStatus({
            status: nextStatus,
            message: data.message || '',
            progress: data.progress || null,
          });
          if (data.active_source_dir) {
            setActiveSourceDir(data.active_source_dir);
          }

          if (nextStatus === 'error' && data.message) {
            setFolderFeedback({ type: 'error', message: data.message });
          } else if (prevStatus === 'indexing' && nextStatus === 'ready') {
            await fetchCatalogs(explicitToken);
          }
          return nextStatus;
        }
      } catch (err) {
        console.error('Failed to fetch vault status:', err);
      }
      return null;
    },
    [authFetch, fetchCatalogs]
  );

  // Hydrate workspace immediately on token change without blocking UI
  useEffect(() => {
    let cancelled = false;

    const bootstrapSession = async () => {
      if (!token) {
        return;
      }
      try {
        const res = await fetch(`${API_BASE}/auth/me`, {
          headers: { Authorization: `Bearer ${token}` },
        });
        if (cancelled) return;
        if (res.status === 401) {
          handleUnauthorized(null);
          return;
        }
        if (res.ok) {
          const me = await res.json();
          setCurrentUser(me);
          localStorage.setItem(USER_STORAGE_KEY, JSON.stringify(me));
          if (me.active_source_dir) {
            setActiveSourceDir(me.active_source_dir);
          }
        }
        await Promise.all([
          fetchCatalogs(token),
          fetchVaultStatus(token),
          fetchThreads(token).then(async (thList) => {
            if (!cancelled) {
              const initialThread = thList && thList.length > 0 ? thList[0].thread_id : 'default_thread';
              setActiveThreadId(initialThread);
              await fetchThreadMessages(initialThread, token);
            }
          }),
        ]);
      } catch (err) {
        console.error('Failed to verify session:', err);
      }
    };

    bootstrapSession();
    return () => {
      cancelled = true;
    };
  }, [token, fetchCatalogs, fetchThreads, fetchThreadMessages, fetchVaultStatus, handleUnauthorized]);

  // Poll /api/vault/status every 1.5s while background restoration/indexing is active
  useEffect(() => {
    if (!token || vaultStatus.status !== 'indexing') {
      return undefined;
    }
    const timer = setInterval(() => {
      fetchVaultStatus(token);
    }, 1500);
    return () => clearInterval(timer);
  }, [token, vaultStatus.status, fetchVaultStatus]);

  const handleAuthSuccess = async (newToken, userObj) => {
    resetWorkspaceState();
    setAuthNotice(null);
    localStorage.setItem(TOKEN_STORAGE_KEY, newToken);
    localStorage.setItem(USER_STORAGE_KEY, JSON.stringify(userObj));
    setCurrentUser(userObj);
    setActiveSourceDir(userObj.active_source_dir || '');
    setToken(newToken);
  };

  // Handle Thread Creation ("New Chat")
  const handleNewChat = async () => {
    try {
      const res = await authFetch(`${API_BASE}/threads`, { method: 'POST' });
      if (res.ok) {
        const newThread = await res.json();
        setThreads((prev) => [
          { thread_id: newThread.thread_id, title: newThread.title, created_at: new Date().toISOString() },
          ...prev,
        ]);
        setActiveThreadId(newThread.thread_id);
        setMessages([]);
      }
    } catch (err) {
      console.error('Failed to create new chat thread:', err);
    }
  };

  // Handle Selecting a Thread
  const handleSelectThread = (threadId) => {
    if (threadId === activeThreadId) return;
    setActiveThreadId(threadId);
    setMessages([]);
    fetchThreadMessages(threadId);
  };

  // Handle Inline Thread Rename
  const handleRenameThread = async (threadId, newTitle) => {
    const cleanTitle = (newTitle || '').trim();
    if (!cleanTitle) return;

    const prevThreads = threads;
    setThreads((prev) =>
      prev.map((t) => (t.thread_id === threadId ? { ...t, title: cleanTitle } : t))
    );

    try {
      const res = await authFetch(`${API_BASE}/threads/${encodeURIComponent(threadId)}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title: cleanTitle }),
      });
      if (!res.ok && res.status !== 401) {
        setThreads(prevThreads);
      } else if (res.ok) {
        const updated = await res.json();
        setThreads((prev) =>
          prev.map((t) => (t.thread_id === threadId ? { ...t, title: updated.title } : t))
        );
      }
    } catch (err) {
      console.error(`Failed to rename thread ${threadId}:`, err);
      setThreads(prevThreads);
    }
  };

  // Handle Deleting a Thread
  const handleDeleteThread = async (threadId) => {
    try {
      const res = await authFetch(`${API_BASE}/threads/${encodeURIComponent(threadId)}`, {
        method: 'DELETE',
      });
      if (res.ok) {
        const updated = threads.filter((t) => t.thread_id !== threadId);
        setThreads(updated);

        if (threadId === activeThreadId) {
          if (updated.length > 0) {
            const nextThreadId = updated[0].thread_id;
            setActiveThreadId(nextThreadId);
            fetchThreadMessages(nextThreadId);
          } else {
            await handleNewChat();
          }
        }
      }
    } catch (err) {
      console.error(`Failed to delete thread ${threadId}:`, err);
    }
  };

  // Handle Clearing All Threads
  const handleClearThreads = async () => {
    try {
      const res = await authFetch(`${API_BASE}/threads`, { method: 'DELETE' });
      if (res.ok) {
        setThreads([]);
        setMessages([]);
        await handleNewChat();
      }
    } catch (err) {
      console.error('Failed to clear threads:', err);
    }
  };

  // Handle Manual Directory Re-sync
  const handleRefreshDocuments = async () => {
    setRefreshing(true);
    setRefreshStatus(null);
    try {
      const res = await authFetch(`${API_BASE}/documents/refresh`, {
        method: 'POST',
      });
      if (res.ok) {
        const data = await res.json();
        setDocuments(data.documents || []);
        setTables(data.tables || []);
        setActiveSourceDir(data.active_source_dir || '');
        setRefreshStatus({
          isError: false,
          message: `Vault synced (${data.documents?.length || 0} doc${data.documents?.length === 1 ? '' : 's'})`,
        });
      } else if (res.status !== 401) {
        setRefreshStatus({ isError: true, message: 'Sync failed' });
      }
    } catch (err) {
      console.error('Failed to sync vault:', err);
      setRefreshStatus({ isError: true, message: 'Sync error' });
    } finally {
      setRefreshing(false);
      setTimeout(() => setRefreshStatus(null), 4000);
    }
  };

  // Handle Dynamic Folder Switching
  const handleLoadFolder = async (directoryPath) => {
    const trimmedPath = (directoryPath || '').trim();
    if (!trimmedPath) {
      setFolderFeedback({ type: 'error', message: 'Enter a directory path to load.' });
      return;
    }

    setLoadingFolder(true);
    setFolderFeedback(null);
    try {
      const res = await authFetch(`${API_BASE}/vault/set-directory`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          directory_path: trimmedPath,
          force_reindex: false,
          clear_previous: true,
        }),
      });
      if (res.status === 401) return;
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        const resolvedDir = data.active_source_dir || trimmedPath;
        const count = data.indexed_files ?? 0;
        setActiveSourceDir(resolvedDir);
        setDocuments(data.documents || []);
        setTables(data.tables || []);
        setFolderFeedback({
          type: 'success',
          message: `Indexed ${count} file${count === 1 ? '' : 's'} from ${resolvedDir}`,
        });
        await fetchCatalogs();
      } else {
        setFolderFeedback({
          type: 'error',
          message: data.detail || 'Failed to load folder.',
        });
      }
    } catch (err) {
      console.error('Failed to switch vault directory:', err);
      setFolderFeedback({
        type: 'error',
        message: err.message || 'Network error while loading folder.',
      });
    } finally {
      setLoadingFolder(false);
    }
  };

  // Handle Drag-and-Drop / Browse File Upload
  const handleUploadFiles = async (fileList) => {
    if (!fileList || fileList.length === 0) return;
    setUploadingFiles(true);
    setUploadFeedback(null);

    try {
      const formData = new FormData();
      fileList.forEach((f) => {
        formData.append('files', f);
      });

      const res = await authFetch(`${API_BASE}/upload`, {
        method: 'POST',
        body: formData,
      });
      if (res.status === 401) return;

      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        if (Array.isArray(data.documents)) {
          setDocuments(data.documents);
        }
        if (Array.isArray(data.tables)) {
          setTables(data.tables);
        }
        if (data.active_source_dir) {
          setActiveSourceDir(data.active_source_dir);
        }

        const results = data.results || [];
        const okCount = results.filter((r) => r.status === 'indexed').length || data.uploaded_count || 0;
        const errCount = results.filter((r) => r.status === 'error').length;

        setUploadFeedback({
          type: errCount > 0 && okCount === 0 ? 'error' : 'success',
          message:
            errCount > 0
              ? `Indexed ${okCount} file(s), ${errCount} failed.`
              : `Uploaded & indexed ${okCount} file${okCount === 1 ? '' : 's'}.`,
          details: results,
        });
        await fetchCatalogs();
      } else {
        setUploadFeedback({
          type: 'error',
          message: data.detail || 'Upload failed.',
        });
      }
    } catch (err) {
      console.error('Failed to upload files:', err);
      setUploadFeedback({
        type: 'error',
        message: err.message || 'Network error during upload.',
      });
    } finally {
      setUploadingFiles(false);
    }
  };

  // Handle Chat Submission
  const handleSendMessage = async (queryText) => {
    if (!queryText.trim()) return;

    const userMsg = {
      id: `user-${Date.now()}`,
      role: 'user',
      content: queryText,
      created_at: new Date().toISOString(),
    };

    setMessages((prev) => [...prev, userMsg]);
    setLoading(true);

    try {
      const res = await authFetch(`${API_BASE}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: queryText,
          thread_id: activeThreadId || 'default_thread',
        }),
      });

      if (res.status === 401) return;

      if (res.ok) {
        const data = await res.json();
        const assistantMsg = {
          id: `asst-${Date.now()}`,
          role: 'assistant',
          content: data.answer,
          grounding_mode: data.grounding_mode || 'closed_world',
          source_attribution: data.source_attribution || 'INTERNAL_DOCUMENT_VAULT',
          gap_reason: data.gap_reason || null,
          trust_score: data.trust_score,
          trust_verdict: data.trust_verdict || data.verdict || 'PASS',
          verdict: data.verdict || data.trust_verdict || 'PASS',
          contexts: data.contexts || [],
          citations: data.contexts || [],
          audits: data.audits || data.claims || [],
          claims: data.claims || data.audits || [],
          provenance_map: data.provenance_map || {},
          latency_breakdown: data.latency_breakdown || {},
          route: data.route || 'Hybrid Narrative',
          sql_query: data.sql_query || null,
          tabular_results: data.tabular_results || null,
          created_at: new Date().toISOString(),
        };
        setMessages((prev) => [...prev, assistantMsg]);
        fetchThreads();
      } else {
        const err = await res.json().catch(() => ({}));
        const errorMsg = {
          id: `err-${Date.now()}`,
          role: 'assistant',
          content: `Error: ${err.detail || 'Failed to complete verified synthesis.'}`,
          grounding_mode: 'closed_world',
          trust_score: 0.0,
          trust_verdict: 'TRIGGER_REWRITE',
          verdict: 'TRIGGER_REWRITE',
          created_at: new Date().toISOString(),
        };
        setMessages((prev) => [...prev, errorMsg]);
      }
    } catch (err) {
      const networkErrorMsg = {
        id: `err-${Date.now()}`,
        role: 'assistant',
        content: `Network Error: ${err.message}. Ensure backend is running on port 8000.`,
        grounding_mode: 'closed_world',
        trust_score: 0.0,
        trust_verdict: 'TRIGGER_REWRITE',
        verdict: 'TRIGGER_REWRITE',
        created_at: new Date().toISOString(),
      };
      setMessages((prev) => [...prev, networkErrorMsg]);
    } finally {
      setLoading(false);
    }
  };

  const handleOpenEvidence = (docKey, coord, targetCtx, message) => {
    setActiveEvidence({
      contexts: message.contexts || message.citations || [],
      activeDocKey: docKey,
      provenanceMap: message.provenance_map || {},
      audits: message.audits || message.claims || [],
      groundingMode: message.grounding_mode || 'closed_world',
    });
  };

  const handleInspectWholeEvidence = (message) => {
    setActiveEvidence({
      contexts: message.contexts || message.citations || [],
      activeDocKey: message.contexts && message.contexts.length > 0 ? 'Doc-1' : null,
      provenanceMap: message.provenance_map || {},
      audits: message.audits || message.claims || [],
      groundingMode: message.grounding_mode || 'closed_world',
    });
  };

  if (!token || !currentUser) {
    return <AuthScreen onAuthSuccess={handleAuthSuccess} initialNotice={authNotice} />;
  }

  const activeThreadObj = threads.find((t) => t.thread_id === activeThreadId);
  const activeThreadTitle = activeThreadObj ? activeThreadObj.title : activeThreadId;

  return (
    <div className="app-layout">
      <div className="bg-glow-orb" style={{ top: '-100px', left: '-100px', background: '#3b82f6' }} />
      <div className="bg-glow-orb" style={{ bottom: '-150px', right: '-100px', background: '#059669' }} />

      <div className="layout-grid">
        <Sidebar
          user={currentUser}
          onLogout={handleLogout}
          threads={threads}
          activeThreadId={activeThreadId}
          onNewChat={handleNewChat}
          onSelectThread={handleSelectThread}
          onRenameThread={handleRenameThread}
          onDeleteThread={handleDeleteThread}
          onClearThreads={handleClearThreads}
          documents={documents}
          tables={tables}
          activeSourceDir={activeSourceDir}
          onRefresh={handleRefreshDocuments}
          refreshing={refreshing}
          refreshStatus={refreshStatus}
          onLoadFolder={handleLoadFolder}
          loadingFolder={loadingFolder}
          folderFeedback={folderFeedback}
          onDismissFolderFeedback={() => setFolderFeedback(null)}
          onUploadFiles={handleUploadFiles}
          uploadingFiles={uploadingFiles}
          uploadFeedback={uploadFeedback}
          onDismissUploadFeedback={() => setUploadFeedback(null)}
          vaultStatus={vaultStatus}
        />

        <ChatArea
          messages={messages}
          onSendMessage={handleSendMessage}
          loading={loading}
          onCitationClick={handleOpenEvidence}
          onInspectAudit={(msg) => setActiveAudit(msg)}
          onInspectEvidence={handleInspectWholeEvidence}
          activeThreadId={activeThreadId}
          activeThreadTitle={activeThreadTitle}
          hasDocuments={documents.length > 0}
          vaultRestoring={vaultStatus.status === 'indexing'}
          vaultStatusMessage={vaultStatus.message}
        />
      </div>

      {activeEvidence && (
        <EvidenceInspectorDrawer
          isOpen={Boolean(activeEvidence)}
          onClose={() => setActiveEvidence(null)}
          contexts={activeEvidence.contexts}
          activeDocKey={activeEvidence.activeDocKey}
          onSelectDocKey={(key) =>
            setActiveEvidence((prev) => ({ ...prev, activeDocKey: key }))
          }
          provenanceMap={activeEvidence.provenanceMap}
          audits={activeEvidence.audits}
          groundingMode={activeEvidence.groundingMode}
        />
      )}

      {activeAudit && (
        <TrustAuditDrawer
          isOpen={Boolean(activeAudit)}
          onClose={() => setActiveAudit(null)}
          auditData={activeAudit}
        />
      )}

      {activeProvenance && (
        <ProvenanceModal
          docKey={activeProvenance.docKey}
          coordinate={activeProvenance.coordinate}
          onClose={() => setActiveProvenance(null)}
        />
      )}
    </div>
  );
}
