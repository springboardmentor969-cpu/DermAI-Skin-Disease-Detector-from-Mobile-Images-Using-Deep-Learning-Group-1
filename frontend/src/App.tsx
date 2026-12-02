import React, { useState, useEffect } from 'react';
import Navbar from './components/Navbar';
import AnalyzePage from './pages/AnalyzePage';
import HistoryPage from './pages/HistoryPage';
import MetricsPage from './pages/MetricsPage';
import AboutPage from './pages/AboutPage';
import LoginPage from './pages/LoginPage';
import PatientPortalPage from './pages/PatientPortalPage';
import DoctorPortalPage from './pages/DoctorPortalPage';
import { AuthProvider, useAuth } from './context/AuthContext';
import { api } from './services/api';
import type { UserRole } from './types';

type Page =
  | 'analyze'
  | 'history'
  | 'metrics'
  | 'about'
  | 'login'
  | 'patient-portal'
  | 'doctor-portal';

function MainApp() {
  const { user, role, isAuthenticated } = useAuth();
  const [page, setPage] = useState<Page>(() => {
    // If user already authenticated, default to their specialized portal
    if (role === 'doctor') return 'doctor-portal';
    if (role === 'patient') return 'patient-portal';
    return 'login';
  });
  const [loginRoleHint, setLoginRoleHint] = useState<UserRole>('patient');
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);

  // Check backend health on mount and retry periodically
  useEffect(() => {
    let mounted = true;
    const checkHealth = () => {
      api.healthCheck()
        .then(() => {
          if (mounted) setBackendOnline(true);
        })
        .catch(() => {
          if (mounted) setBackendOnline(false);
        });
    };
    checkHealth();
    const interval = setInterval(checkHealth, 3000);
    return () => {
      mounted = false;
      clearInterval(interval);
    };
  }, []);

  const handleNavigate = (targetPage: string, roleHint?: UserRole) => {
    if (roleHint) {
      setLoginRoleHint(roleHint);
    }
    setPage(targetPage as Page);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleLoginSuccess = (userRole: UserRole) => {
    if (userRole === 'doctor') {
      setPage('doctor-portal');
    } else {
      setPage('patient-portal');
    }
  };

  const renderPage = () => {
    switch (page) {
      case 'login':
        return (
          <LoginPage
            initialRole={loginRoleHint}
            onSuccess={handleLoginSuccess}
          />
        );
      case 'patient-portal':
        return (
          <PatientPortalPage
            onStartScan={() => setPage('analyze')}
            onViewHistory={() => setPage('history')}
          />
        );
      case 'doctor-portal':
        return (
          <DoctorPortalPage
            onOpenAnalyzer={() => setPage('analyze')}
            onOpenMetrics={() => setPage('metrics')}
          />
        );
      case 'analyze':
        return <AnalyzePage />;
      case 'history':
        return <HistoryPage />;
      case 'metrics':
        return <MetricsPage />;
      case 'about':
        return <AboutPage />;
      default:
        return <AnalyzePage />;
    }
  };

  return (
    <div className="app-container">
      <Navbar currentPage={page} onNavigate={handleNavigate} />

      {/* Backend offline warning */}
      {backendOnline === false && (
        <div
          className="alert alert-danger"
          style={{
            borderRadius: 0,
            borderLeft: 'none',
            borderRight: 'none',
            justifyContent: 'center',
            fontSize: '0.85rem',
          }}
        >
          ⚠️ Backend server is offline. Start it with:{' '}
          <code
            style={{
              background: 'rgba(0,0,0,0.3)',
              padding: '2px 6px',
              borderRadius: '4px',
              margin: '0 4px',
            }}
          >
            uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
          </code>
          in the project root.
        </div>
      )}

      <main className="main-content">{renderPage()}</main>

      {/* Footer */}
      <footer
        style={{
          borderTop: '1px solid var(--border-color)',
          padding: '1.25rem',
          textAlign: 'center',
          color: 'var(--text-muted)',
          fontSize: '0.78rem',
          background: 'rgba(255, 255, 255, 0.95)',
        }}
      >
        DermAI v1.0 · Educational Research Prototype · Not for Clinical Use ·{' '}
        <span style={{ color: 'var(--text-secondary)' }}>
          HAM10000 Dataset · MobileNetV3 · Grad-CAM · Role-Based Patient & Doctor Portals
        </span>
      </footer>

      {/* Background gradient */}
      <div
        style={{
          position: 'fixed',
          inset: 0,
          zIndex: -1,
          pointerEvents: 'none',
          background:
            'radial-gradient(ellipse 80% 50% at 50% -20%, rgba(37,99,235,0.06) 0%, transparent 70%)',
        }}
      />
    </div>
  );
}

function App() {
  return (
    <AuthProvider>
      <MainApp />
    </AuthProvider>
  );
}

export default App;
