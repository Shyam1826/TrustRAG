import React, { useState } from 'react';
import { Shield, Lock, User, Mail, ArrowRight, AlertCircle, Loader2 } from 'lucide-react';

export default function AuthScreen({ onAuthSuccess, initialNotice = null }) {
  const [mode, setMode] = useState('login'); // 'login' | 'register'
  const [username, setUsername] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(initialNotice);

  const handleModeSwitch = (nextMode) => {
    setMode(nextMode);
    setError(null);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (loading) return;

    const cleanUsername = username.trim();
    if (!cleanUsername || !password) {
      setError('Please enter both username and password.');
      return;
    }
    if (mode === 'register' && password.length < 4) {
      setError('Password must be at least 4 characters long.');
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const endpoint = mode === 'register' ? '/api/auth/register' : '/api/auth/login';
      const payload =
        mode === 'register'
          ? {
              username: cleanUsername,
              password,
              ...(email.trim() ? { email: email.trim() } : {}),
            }
          : {
              username: cleanUsername,
              password,
            };

      const res = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setError(data.detail || 'Authentication failed. Please check your credentials.');
        return;
      }

      if (onAuthSuccess && data.access_token && data.user) {
        onAuthSuccess(data.access_token, data.user);
      } else {
        setError('Invalid authentication response from server.');
      }
    } catch (err) {
      setError(err.message || 'Unable to connect to TrustRAG backend.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="auth-screen">
      <div className="bg-glow-orb" style={{ top: '-120px', left: '-100px', background: '#3b82f6' }} />
      <div className="bg-glow-orb" style={{ bottom: '-140px', right: '-100px', background: '#059669' }} />

      <div className="auth-card glass-panel">
        <div className="auth-brand-header">
          <div className="brand-icon-wrapper auth-shield-badge">
            <Shield size={24} className="brand-shield" />
          </div>
          <div>
            <h1 className="auth-title">TrustRAG</h1>
            <p className="auth-subtitle">Isolated Enterprise Knowledge & Verification Console</p>
          </div>
        </div>

        <div className="auth-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'login'}
            className={`auth-tab-btn ${mode === 'login' ? 'active' : ''}`}
            onClick={() => handleModeSwitch('login')}
            disabled={loading}
          >
            Sign In
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'register'}
            className={`auth-tab-btn ${mode === 'register' ? 'active' : ''}`}
            onClick={() => handleModeSwitch('register')}
            disabled={loading}
          >
            Create Account
          </button>
        </div>

        {error && (
          <div className="auth-error-banner" role="alert">
            <AlertCircle size={15} />
            <span>{error}</span>
          </div>
        )}

        <form className="auth-form" onSubmit={handleSubmit}>
          <div className="auth-field">
            <label htmlFor="auth-username">Username{mode === 'login' ? ' or Email' : ''}</label>
            <div className="auth-input-wrap">
              <User size={15} className="auth-input-icon" />
              <input
                id="auth-username"
                type="text"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                placeholder={mode === 'login' ? 'Enter username or email' : 'Choose a username'}
                autoComplete="username"
                disabled={loading}
                required
              />
            </div>
          </div>

          {mode === 'register' && (
            <div className="auth-field">
              <label htmlFor="auth-email">
                Email <span className="auth-optional">(optional)</span>
              </label>
              <div className="auth-input-wrap">
                <Mail size={15} className="auth-input-icon" />
                <input
                  id="auth-email"
                  type="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="name@company.com"
                  autoComplete="email"
                  disabled={loading}
                />
              </div>
            </div>
          )}

          <div className="auth-field">
            <label htmlFor="auth-password">Password</label>
            <div className="auth-input-wrap">
              <Lock size={15} className="auth-input-icon" />
              <input
                id="auth-password"
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder={mode === 'register' ? 'At least 4 characters' : 'Enter password'}
                autoComplete={mode === 'register' ? 'new-password' : 'current-password'}
                disabled={loading}
                required
              />
            </div>
          </div>

          <button type="submit" className="btn-auth-submit" disabled={loading}>
            {loading ? (
              <>
                <Loader2 size={16} className="spin" />
                <span>{mode === 'register' ? 'Creating Account...' : 'Signing In...'}</span>
              </>
            ) : (
              <>
                <span>{mode === 'register' ? 'Create Account & Enter Vault' : 'Sign In to Vault'}</span>
                <ArrowRight size={16} />
              </>
            )}
          </button>
        </form>
      </div>
    </div>
  );
}
