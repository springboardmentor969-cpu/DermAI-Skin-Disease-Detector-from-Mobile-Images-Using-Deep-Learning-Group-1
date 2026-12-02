import React, { useState } from 'react';
import {
  Activity, FlaskConical, History, BarChart3, Info,
  Stethoscope, User, LogIn, LogOut, ChevronDown, Shield, Sparkles
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import type { UserRole } from '../types';

interface NavbarProps {
  currentPage: string;
  onNavigate: (page: string, roleHint?: UserRole) => void;
}

const Navbar: React.FC<NavbarProps> = ({ currentPage, onNavigate }) => {
  const { user, role, isAuthenticated, logout } = useAuth();
  const [userMenuOpen, setUserMenuOpen] = useState(false);

  // Dynamic Navigation Links based on active role
  const getNavLinks = () => {
    if (role === 'doctor') {
      return [
        { id: 'doctor-portal', label: 'Doctor Workspace', icon: Stethoscope },
        { id: 'analyze', label: 'Clinical Inference', icon: Activity },
        { id: 'history', label: 'Case Queue', icon: History },
        { id: 'metrics', label: 'HAM10000 Metrics', icon: BarChart3 },
        { id: 'about', label: 'About Model', icon: Info },
      ];
    } else if (role === 'patient') {
      return [
        { id: 'patient-portal', label: 'Patient Home', icon: Shield },
        { id: 'analyze', label: 'Scan My Skin', icon: Activity },
        { id: 'history', label: 'My Past Scans', icon: History },
        { id: 'about', label: 'About DermAI', icon: Info },
      ];
    } else {
      return [
        { id: 'analyze', label: 'Analyze Lesion', icon: Activity },
        { id: 'history', label: 'History', icon: History },
        { id: 'metrics', label: 'Metrics', icon: BarChart3 },
        { id: 'about', label: 'About', icon: Info },
      ];
    }
  };

  const navLinks = getNavLinks();

  return (
    <nav className="navbar" style={{
      position: 'sticky',
      top: 0,
      zIndex: 100,
      backdropFilter: 'blur(16px)',
      background: 'rgba(255, 255, 255, 0.96)',
      borderBottom: '1px solid #e2e8f0',
      boxShadow: '0 1px 4px rgba(15, 23, 42, 0.05)'
    }}>
      <div className="container">
        <div style={{
          display: 'flex', alignItems: 'center', justifyContent: 'space-between',
          height: '64px',
        }}>
          {/* Logo */}
          <button
            onClick={() => onNavigate(role === 'doctor' ? 'doctor-portal' : (role === 'patient' ? 'patient-portal' : 'analyze'))}
            style={{
              display: 'flex', alignItems: 'center', gap: '10px',
              background: 'none', border: 'none', cursor: 'pointer', padding: 0,
            }}
          >
            <div style={{
              width: 36, height: 36,
              background: 'linear-gradient(135deg, #2563eb, #0284c7)',
              borderRadius: '10px',
              display: 'flex', alignItems: 'center', justifyContent: 'center',
              boxShadow: '0 3px 10px rgba(37, 99, 235, 0.25)',
            }}>
              <FlaskConical size={20} color="white" />
            </div>
            <span style={{
              fontFamily: 'var(--font-display)', fontWeight: 800, fontSize: '1.25rem',
              color: '#1d4ed8', letterSpacing: '-0.01em',
            }}>
              DermAI
            </span>
            <span className="badge badge-blue" style={{ marginLeft: '4px' }}>
              v1.0
            </span>
          </button>

          {/* Nav Links */}
          <div style={{ display: 'flex', gap: '4px', alignItems: 'center' }}>
            {navLinks.map(({ id, label, icon: Icon }) => {
              const isActive = currentPage === id;
              return (
                <button
                  key={id}
                  onClick={() => onNavigate(id)}
                  style={{
                    display: 'flex', alignItems: 'center', gap: '6px',
                    padding: '7px 14px',
                    background: isActive ? '#eff6ff' : 'transparent',
                    border: isActive ? '1px solid #bfdbfe' : '1px solid transparent',
                    borderRadius: '8px',
                    cursor: 'pointer',
                    color: isActive ? '#1d4ed8' : '#475569',
                    fontSize: '0.875rem', fontWeight: isActive ? 600 : 500,
                    transition: 'all 0.2s',
                    fontFamily: 'var(--font-body)',
                  }}
                  onMouseEnter={e => {
                    if (!isActive) {
                      (e.currentTarget as HTMLButtonElement).style.color = '#0f172a';
                      (e.currentTarget as HTMLButtonElement).style.background = '#f8fafc';
                    }
                  }}
                  onMouseLeave={e => {
                    if (!isActive) {
                      (e.currentTarget as HTMLButtonElement).style.color = '#475569';
                      (e.currentTarget as HTMLButtonElement).style.background = 'transparent';
                    }
                  }}
                >
                  <Icon size={15} />
                  <span className="nav-label">{label}</span>
                </button>
              );
            })}
          </div>

          {/* Right Action: Auth & Role Profile */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            {isAuthenticated && user ? (
              <div style={{ position: 'relative' }}>
                <button
                  onClick={() => setUserMenuOpen(!userMenuOpen)}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: '8px',
                    padding: '5px 12px 5px 6px',
                    background: role === 'doctor' ? '#eff6ff' : '#ecfdf5',
                    border: `1px solid ${role === 'doctor' ? '#bfdbfe' : '#a7f3d0'}`,
                    borderRadius: '24px',
                    cursor: 'pointer',
                    color: '#0f172a',
                    fontSize: '0.85rem'
                  }}
                >
                  <div style={{
                    width: 28,
                    height: 28,
                    borderRadius: '50%',
                    background: role === 'doctor' ? '#2563eb' : '#059669',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    color: 'white'
                  }}>
                    {role === 'doctor' ? <Stethoscope size={15} /> : <User size={15} />}
                  </div>
                  <span style={{ fontWeight: 600, maxWidth: '140px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                    {user.full_name}
                  </span>
                  <span style={{
                    fontSize: '0.7rem',
                    textTransform: 'uppercase',
                    padding: '2px 6px',
                    borderRadius: '10px',
                    background: role === 'doctor' ? '#dbeafe' : '#d1fae5',
                    color: role === 'doctor' ? '#1d4ed8' : '#065f46',
                    fontWeight: 700
                  }}>
                    {role}
                  </span>
                  <ChevronDown size={14} color="#64748b" />
                </button>

                {/* Dropdown Menu */}
                {userMenuOpen && (
                  <div style={{
                    position: 'absolute',
                    right: 0,
                    top: '115%',
                    background: '#ffffff',
                    border: '1px solid #e2e8f0',
                    borderRadius: '14px',
                    padding: '8px',
                    minWidth: '210px',
                    boxShadow: '0 10px 25px -5px rgba(15, 23, 42, 0.1)',
                    zIndex: 200
                  }}>
                    <div style={{ padding: '8px 10px', borderBottom: '1px solid #f1f5f9', marginBottom: '4px' }}>
                      <div style={{ fontSize: '0.75rem', color: '#64748b' }}>Signed in as</div>
                      <div style={{ fontSize: '0.88rem', fontWeight: 600, color: '#0f172a' }}>{user.email}</div>
                    </div>

                    <button
                      onClick={() => {
                        setUserMenuOpen(false);
                        onNavigate(role === 'doctor' ? 'doctor-portal' : 'patient-portal');
                      }}
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: '8px',
                        width: '100%',
                        padding: '8px 10px',
                        background: 'transparent',
                        border: 'none',
                        color: '#334155',
                        borderRadius: '8px',
                        cursor: 'pointer',
                        fontSize: '0.82rem',
                        textAlign: 'left'
                      }}
                      onMouseEnter={e => (e.currentTarget.style.background = '#f8fafc')}
                      onMouseLeave={e => (e.currentTarget.style.background = 'transparent')}
                    >
                      {role === 'doctor' ? <Stethoscope size={14} color="#2563eb" /> : <Shield size={14} color="#059669" />}
                      <span>My Portal Dashboard</span>
                    </button>

                    <button
                      onClick={() => {
                        setUserMenuOpen(false);
                        onNavigate('login');
                      }}
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: '8px',
                        width: '100%',
                        padding: '8px 10px',
                        background: 'transparent',
                        border: 'none',
                        color: '#334155',
                        borderRadius: '8px',
                        cursor: 'pointer',
                        fontSize: '0.82rem',
                        textAlign: 'left'
                      }}
                      onMouseEnter={e => (e.currentTarget.style.background = '#f8fafc')}
                      onMouseLeave={e => (e.currentTarget.style.background = 'transparent')}
                    >
                      <Sparkles size={14} color="#0284c7" />
                      <span>Switch Role / Portal</span>
                    </button>

                    <div style={{ height: '1px', background: '#f1f5f9', margin: '4px 0' }} />

                    <button
                      onClick={() => {
                        setUserMenuOpen(false);
                        logout();
                        onNavigate('login');
                      }}
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: '8px',
                        width: '100%',
                        padding: '8px 10px',
                        background: 'transparent',
                        border: 'none',
                        color: '#dc2626',
                        borderRadius: '8px',
                        cursor: 'pointer',
                        fontSize: '0.82rem',
                        textAlign: 'left'
                      }}
                      onMouseEnter={e => (e.currentTarget.style.background = '#fef2f2')}
                      onMouseLeave={e => (e.currentTarget.style.background = 'transparent')}
                    >
                      <LogOut size={14} />
                      <span>Sign Out</span>
                    </button>
                  </div>
                )}
              </div>
            ) : (
              <div style={{ display: 'flex', gap: '8px' }}>
                <button
                  onClick={() => onNavigate('login', 'patient')}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: '6px',
                    padding: '7px 14px',
                    background: '#f0fdf4',
                    border: '1px solid #bbf7d0',
                    borderRadius: '8px',
                    color: '#15803d',
                    fontSize: '0.82rem',
                    fontWeight: 600,
                    cursor: 'pointer',
                    transition: 'all 0.15s ease'
                  }}
                  onMouseEnter={e => (e.currentTarget.style.background = '#dcfce7')}
                  onMouseLeave={e => (e.currentTarget.style.background = '#f0fdf4')}
                >
                  <User size={14} />
                  <span>Patient</span>
                </button>

                <button
                  onClick={() => onNavigate('login', 'doctor')}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: '6px',
                    padding: '7px 14px',
                    background: '#eff6ff',
                    border: '1px solid #bfdbfe',
                    borderRadius: '8px',
                    color: '#1d4ed8',
                    fontSize: '0.82rem',
                    fontWeight: 600,
                    cursor: 'pointer',
                    transition: 'all 0.15s ease'
                  }}
                  onMouseEnter={e => (e.currentTarget.style.background = '#dbeafe')}
                  onMouseLeave={e => (e.currentTarget.style.background = '#eff6ff')}
                >
                  <Stethoscope size={14} />
                  <span>Doctor</span>
                </button>
              </div>
            )}
          </div>
        </div>
      </div>

      <style>{`
        @media (max-width: 768px) {
          .nav-label { display: none; }
        }
      `}</style>
    </nav>
  );
};

export default Navbar;
