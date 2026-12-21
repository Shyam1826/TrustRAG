import React, { useState, useEffect } from 'react';
import Sidebar from './Sidebar';
import ChatArea from './ChatArea';
import ProvenanceModal from './ProvenanceModal';
import TrustAuditDrawer from './TrustAuditDrawer';
import EvidenceInspectorDrawer from './EvidenceInspectorDrawer';
import './App.css';

export default function App() {
  const [threads, setThreads] = useState([]);
  const [activeThreadId, setActiveThreadId] = useState('default_thread');
  const [messages, setMessages] = useState([]);
  const [documents, setDocuments] = useState([]);
  const [tables, setTables] = useState([]);
  const [activeSourceDir, setActiveSourceDir] = useState('data/raw');
  const [loading, setLoading] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [refreshStatus, setRefreshStatus] = useState(null);
  const [loadingFolder, setLoadingFolder] = useState(false);
  const [folderFeedback, setFolderFeedback] = useState(null);

  // Inspector & Modal State
  const [activeProvenance, setActiveProvenance] = useState(null); // { docKey, coordinate }
  const [activeAudit, setActiveAudit] = useState(null); // message / audit data
  const [activeEvidence, setActiveEvidence] = useState(null); // { contexts, activeDocKey, provenanceMap }

  const API_BASE = '/api';

  // Fetch initial catalogs and thread list
  const fetchCatalogs = async () => {
    try {
      const res = await fetch(`${API_BASE}/documents`);
      if (res.ok) {
        const data = await res.json();
        setDocuments(data.documents || []);
        setTables(data.tables || []);
        if (data.active_source_dir) {
          setActiveSourceDir(data.active_source_dir);
        }
      }
    } catch (err) {
      console.error('Failed to load documents catalog:', err);
    }
  };

  const fetchThreads = async () => {
    try {
      const res = await fetch(`${API_BASE}/threads`);
      if (res.ok) {
        const data = await res.json();
        setThreads(data || []);
        return data;
      }
    } catch (err) {
      console.error('Failed to load conversation threads:', err);
    }
    return [];
  };

  const fetchThreadMessages = async (threadId) => {
    if (!threadId) return;
    try {
      const res = await fetch(`${API_BASE}/threads/${encodeURIComponent(threadId)}/messages`);
      if (res.ok) {
        const hist = await res.json();
        const sanitizedHist = (hist || []).map((m) => ({
          ...m,
          route: m.route || 'Hybrid Narrative',
          sql_query: m.route === 'DuckDB SQL' ? (m.sql_query || null) : null,
          tabular_results: m.route === 'DuckDB SQL' ? (m.tabular_results || null) : null,
        }));
        setMessages(sanitizedHist);
      }
    } catch (err) {
      console.error(`Failed to load messages for thread ${threadId}:`, err);
    }
  };

  // Initial Bootstrap
  useEffect(() => {
    fetchCatalogs();
    fetchThreads().then((thList) => {
      const initialThread = thList && thList.length > 0 ? thList[0].thread_id : 'default_thread';
      setActiveThreadId(initialThread);
      fetchThreadMessages(initialThread);
    });
  }, []);

  // Handle Thread Creation ("New Chat")
  const handleNewChat = async () => {
    try {
      const res = await fetch(`${API_BASE}/threads`, { method: 'POST' });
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

  // Handle Deleting a Thread
  const handleDeleteThread = async (threadId) => {
    try {
      const res = await fetch(`${API_BASE}/threads/${encodeURIComponent(threadId)}`, {
        method: 'DELETE',
      });
      if (res.ok) {
        const updated = threads.filter((t) => t.thread_id !== threadId);
        setThreads(updated);

        // If active thread was deleted, transition to next thread or create new
        if (threadId === activeThreadId) {
          if (updated.length > 0) {
            const nextThreadId = updated[0].thread_id;
            setActiveThreadId(nextThreadId);
            fetchThreadMessages(nextThreadId);
          } else {
            handleNewChat();
          }
        }
      }
    } catch (err) {
      console.error(`Failed to delete thread ${threadId}:`, err);
    }
  };

  // Handle Manual Directory Re-sync
  const handleRefreshDocuments = async () => {
    setRefreshing(true);
    setRefreshStatus(null);
    try {
      const res = await fetch(`${API_BASE}/documents/refresh`, {
        method: 'POST',
      });
      if (res.ok) {
        const data = await res.json();
        setDocuments(data.documents || []);
        setTables(data.tables || []);
        if (data.active_source_dir) {
          setActiveSourceDir(data.active_source_dir);
        }
        setRefreshStatus(`Vault synced (${data.documents?.length || 0} doc${data.documents?.length === 1 ? '' : 's'})`);
      } else {
        setRefreshStatus('Sync failed');
      }
    } catch (err) {
      console.error('Failed to sync vault:', err);
      setRefreshStatus('Sync error');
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
      const res = await fetch(`${API_BASE}/vault/set-directory`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          directory_path: trimmedPath,
          force_reindex: false,
          clear_previous: true,
        }),
      });
      const data = await res.json();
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

  // Handle Chat Submission
  const handleSendMessage = async (queryText) => {
    if (!queryText.trim()) return;

    // Optimistic user message
    const userMsg = {
      id: `user-${Date.now()}`,
      role: 'user',
      content: queryText,
      created_at: new Date().toISOString(),
    };

    setMessages((prev) => [...prev, userMsg]);
    setLoading(true);

    try {
      const res = await fetch(`${API_BASE}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: queryText,
          thread_id: activeThreadId || 'default_thread',
        }),
      });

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

        // Auto-refresh thread list so newly synthesized titles update in sidebar
        fetchThreads();
      } else {
        const err = await res.json();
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

  // Open Evidence Inspector for specific citation chip or message
  const handleOpenEvidence = (docKey, coord, targetCtx, message) => {
    setActiveEvidence({
      contexts: message.contexts || message.citations || [],
      activeDocKey: docKey,
      provenanceMap: message.provenance_map || {},
    });
  };

  // Open Evidence Inspector for whole message
  const handleInspectWholeEvidence = (message) => {
    setActiveEvidence({
      contexts: message.contexts || message.citations || [],
      activeDocKey: (message.contexts && message.contexts.length > 0) ? 'Doc-1' : null,
      provenanceMap: message.provenance_map || {},
    });
  };

  const activeThreadObj = threads.find((t) => t.thread_id === activeThreadId);
  const activeThreadTitle = activeThreadObj ? activeThreadObj.title : activeThreadId;

  return (
    <div className="app-layout">
      {/* Ambience Background Orbs */}
      <div className="bg-glow-orb" style={{ top: '-100px', left: '-100px', background: '#3b82f6' }} />
      <div className="bg-glow-orb" style={{ bottom: '-150px', right: '-100px', background: '#059669' }} />

      {/* Main Workspace Layout */}
      <div className="layout-grid">
        <Sidebar
          threads={threads}
          activeThreadId={activeThreadId}
          onNewChat={handleNewChat}
          onSelectThread={handleSelectThread}
          onDeleteThread={handleDeleteThread}
          documents={documents}
          tables={tables}
          activeSourceDir={activeSourceDir}
          onRefresh={handleRefreshDocuments}
          refreshing={refreshing}
          refreshStatus={refreshStatus}
          onLoadFolder={handleLoadFolder}
          loadingFolder={loadingFolder}
          folderFeedback={folderFeedback}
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
        />
      </div>

      {/* Evidence Inspector Drawer */}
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
        />
      )}

      {/* Trust Audit DeBERTa Claims Drawer */}
      {activeAudit && (
        <TrustAuditDrawer
          isOpen={Boolean(activeAudit)}
          onClose={() => setActiveAudit(null)}
          auditData={activeAudit}
        />
      )}

      {/* Optional Legacy Coordinate Modal */}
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
