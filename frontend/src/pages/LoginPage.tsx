import React, { useState } from 'react';
import {
  Stethoscope, User as UserIcon, Lock, Mail, ArrowRight,
  ShieldCheck, Award, Building, Sparkles, CheckCircle2,
  AlertCircle, KeyRound, Eye, EyeOff
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import type { UserRole } from '../types';

interface LoginPageProps {
  initialRole?: UserRole;
  onSuccess?: (role: UserRole) => void;
}

const inputStyle: React.CSSProperties = {
  width: '100%',
  padding: '10px 12px',
  background: '#f8fafc',
  border: '1px solid #cbd5e1',
  borderRadius: '10px',
  color: '#0f172a',
  fontSize: '0.9rem',
  outline: 'none',
  fontFamily: 'var(--font-body)',
};

const inputWithIconStyle: React.CSSProperties = {
  ...inputStyle,
  paddingLeft: '38px',
};

const labelStyle: React.CSSProperties = {
  display: 'block',
  fontSize: '0.82rem',
  fontWeight: 500,
  color: '#334155',
  marginBottom: '6px',
};

const LoginPage: React.FC<LoginPageProps> = ({ initialRole = 'patient', onSuccess }) => {
  const { login, register, loginAsDemo } = useAuth();
  const [role, setRole] = useState<UserRole>(initialRole);
  const [isRegister, setIsRegister] = useState(false);
  const [showPassword, setShowPassword] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [identifier, setIdentifier] = useState('');
  const [password, setPassword] = useState('');
  const [fullName, setFullName] = useState('');
  const [username, setUsername] = useState('');
  const [email, setEmail] = useState('');
  const [medicalId, setMedicalId] = useState('');
  const [specialization, setSpecialization] = useState('');
  const [hospital, setHospital] = useState('');

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setIsLoading(true);
    try {
      if (isRegister) {
        await register({
          username: username.trim(),
          email: email.trim(),
          password,
          role,
          full_name: fullName.trim(),
          medical_id: medicalId.trim() || undefined,
          specialization: specialization.trim() || undefined,
          hospital: hospital.trim() || undefined,
        });
      } else {
        await login({ identifier: identifier.trim(), password, role });
      }
      if (onSuccess) onSuccess(role);
    } catch (err: any) {
      setError(err?.message || 'Authentication failed. Please check your credentials.');
    } finally {
      setIsLoading(false);
    }
  };

  const handleQuickLogin = async (targetRole: UserRole) => {
    setError(null);
    setIsLoading(true);
    try {
      await loginAsDemo(targetRole);
      if (onSuccess) onSuccess(targetRole);
    } catch (err: any) {
      setError(err?.message || 'Login failed. Make sure the backend server is running.');
    } finally {
      setIsLoading(false);
    }
  };

  const isDoctor = role === 'doctor';

  return (
    <div style={{
      maxWidth: '560px',
      margin: '2rem auto 4rem',
      padding: '0 1rem',
      animation: 'fadeIn 0.3s ease-out'
    }}>
      {/* Role Selection Tabs */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: '1fr 1fr',
        gap: '8px',
        padding: '6px',
        background: '#f1f5f9',
        border: '1px solid #e2e8f0',
        borderRadius: '16px',
        marginBottom: '1.5rem',
      }}>
        <button
          type="button"
          onClick={() => { setRole('patient'); setError(null); }}
          style={{
            display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '8px',
            padding: '12px 16px', borderRadius: '12px', border: 'none', cursor: 'pointer',
            fontSize: '0.95rem', fontWeight: 600, transition: 'all 0.2s ease',
            background: !isDoctor ? 'linear-gradient(135deg, #059669, #10b981)' : 'transparent',
            color: !isDoctor ? '#ffffff' : '#64748b',
            boxShadow: !isDoctor ? '0 4px 14px rgba(16, 185, 129, 0.3)' : 'none',
          }}
        >
          <UserIcon size={18} />
          <span>Patient Portal</span>
        </button>

        <button
          type="button"
          onClick={() => { setRole('doctor'); setError(null); }}
          style={{
            display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '8px',
            padding: '12px 16px', borderRadius: '12px', border: 'none', cursor: 'pointer',
            fontSize: '0.95rem', fontWeight: 600, transition: 'all 0.2s ease',
            background: isDoctor ? 'linear-gradient(135deg, #2563eb, #3b82f6)' : 'transparent',
            color: isDoctor ? '#ffffff' : '#64748b',
            boxShadow: isDoctor ? '0 4px 14px rgba(37, 99, 235, 0.3)' : 'none',
          }}
        >
          <Stethoscope size={18} />
          <span>Doctor / MD Portal</span>
        </button>
      </div>

      {/* Main Form Card */}
      <div style={{
        background: '#ffffff',
        border: `1px solid ${isDoctor ? '#bfdbfe' : '#a7f3d0'}`,
        borderRadius: '20px',
        padding: '2rem',
        boxShadow: `0 20px 40px -15px ${isDoctor ? 'rgba(37, 99, 235, 0.1)' : 'rgba(16, 185, 129, 0.1)'}`,
        position: 'relative',
        overflow: 'hidden',
      }}>
        {/* Top accent bar */}
        <div style={{
          position: 'absolute', top: 0, left: 0, right: 0, height: '4px',
          background: isDoctor
            ? 'linear-gradient(90deg, #2563eb, #0284c7)'
            : 'linear-gradient(90deg, #059669, #10b981)',
        }} />

        {/* Header */}
        <div style={{ textAlign: 'center', marginBottom: '1.75rem' }}>
          <div style={{
            width: 48, height: 48, margin: '0 auto 12px', borderRadius: '14px',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
            background: isDoctor ? '#eff6ff' : '#ecfdf5',
            border: `1px solid ${isDoctor ? '#bfdbfe' : '#a7f3d0'}`,
            color: isDoctor ? '#2563eb' : '#059669',
          }}>
            {isDoctor ? <Stethoscope size={24} /> : <UserIcon size={24} />}
          </div>
          <h2 style={{
            fontSize: '1.5rem', fontWeight: 700, color: '#0f172a',
            fontFamily: 'var(--font-display)', marginBottom: '4px',
          }}>
            {isDoctor
              ? (isRegister ? 'Register Clinician Account' : 'Doctor Clinical Sign In')
              : (isRegister ? 'Create Patient Account' : 'Patient Skin Screening Sign In')}
          </h2>
          <p style={{ fontSize: '0.875rem', color: '#64748b' }}>
            {isDoctor
              ? 'Access differential probabilities, Grad-CAM maps, and case reviews'
              : 'Secure access to skin image scans and tele-consultations'}
          </p>
        </div>

        {/* Quick Access */}
        <div style={{
          background: '#f8fafc', border: '1px dashed #cbd5e1',
          borderRadius: '12px', padding: '12px', marginBottom: '1.5rem', textAlign: 'center',
        }}>
          <div style={{
            display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '6px',
            fontSize: '0.78rem', color: '#0284c7', fontWeight: 600,
            textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '8px',
          }}>
            <Sparkles size={14} /> Quick One-Click Access
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '8px' }}>
            <button
              type="button"
              onClick={() => handleQuickLogin('patient')}
              disabled={isLoading}
              style={{
                display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '6px',
                padding: '9px 12px', background: '#ecfdf5', border: '1px solid #a7f3d0',
                borderRadius: '8px', color: '#065f46', fontSize: '0.85rem', fontWeight: 600,
                cursor: 'pointer', transition: 'all 0.15s ease',
              }}
            >
              <UserIcon size={15} /> Patient
            </button>
            <button
              type="button"
              onClick={() => handleQuickLogin('doctor')}
              disabled={isLoading}
              style={{
                display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '6px',
                padding: '9px 12px', background: '#eff6ff', border: '1px solid #bfdbfe',
                borderRadius: '8px', color: '#1d4ed8', fontSize: '0.85rem', fontWeight: 600,
                cursor: 'pointer', transition: 'all 0.15s ease',
              }}
            >
              <Stethoscope size={15} /> Doctor
            </button>
          </div>
        </div>

        {/* Error */}
        {error && (
          <div style={{
            display: 'flex', alignItems: 'center', gap: '8px', padding: '10px 14px',
            background: '#fef2f2', border: '1px solid #fecaca', borderRadius: '10px',
            color: '#dc2626', fontSize: '0.85rem', marginBottom: '1.25rem',
          }}>
            <AlertCircle size={16} style={{ flexShrink: 0 }} />
            <span>{error}</span>
          </div>
        )}

        {/* Form */}
        <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          {isRegister ? (
            <>
              <div>
                <label style={labelStyle}>Full Legal Name</label>
                <div style={{ position: 'relative' }}>
                  <UserIcon size={16} style={{ position: 'absolute', left: '12px', top: '12px', color: '#94a3b8' }} />
                  <input
                    type="text" required
                    placeholder={isDoctor ? 'Dr. Marcus Vance, MD' : 'Jane Doe'}
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    style={inputWithIconStyle}
                  />
                </div>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px' }}>
                <div>
                  <label style={labelStyle}>Username</label>
                  <input type="text" required placeholder="user123"
                    value={username} onChange={(e) => setUsername(e.target.value)}
                    style={inputStyle} />
                </div>
                <div>
                  <label style={labelStyle}>Email</label>
                  <input type="email" required placeholder="name@example.com"
                    value={email} onChange={(e) => setEmail(e.target.value)}
                    style={inputStyle} />
                </div>
              </div>

              {isDoctor && (
                <>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px' }}>
                    <div>
                      <label style={labelStyle}>Medical License ID</label>
                      <div style={{ position: 'relative' }}>
                        <Award size={16} style={{ position: 'absolute', left: '12px', top: '12px', color: '#94a3b8' }} />
                        <input type="text" required={isDoctor} placeholder="LIC-MD-92810"
                          value={medicalId} onChange={(e) => setMedicalId(e.target.value)}
                          style={inputWithIconStyle} />
                      </div>
                    </div>
                    <div>
                      <label style={labelStyle}>Specialty</label>
                      <input type="text" placeholder="Dermatologist"
                        value={specialization} onChange={(e) => setSpecialization(e.target.value)}
                        style={inputStyle} />
                    </div>
                  </div>

                  <div>
                    <label style={labelStyle}>Hospital or Clinic Affiliation</label>
                    <div style={{ position: 'relative' }}>
                      <Building size={16} style={{ position: 'absolute', left: '12px', top: '12px', color: '#94a3b8' }} />
                      <input type="text" placeholder="Memorial Hospital Dermatology Department"
                        value={hospital} onChange={(e) => setHospital(e.target.value)}
                        style={inputWithIconStyle} />
                    </div>
                  </div>
                </>
              )}

              <div>
                <label style={labelStyle}>Create Password (min 6 chars)</label>
                <div style={{ position: 'relative' }}>
                  <Lock size={16} style={{ position: 'absolute', left: '12px', top: '12px', color: '#94a3b8' }} />
                  <input
                    type={showPassword ? 'text' : 'password'}
                    required placeholder="••••••••"
                    value={password} onChange={(e) => setPassword(e.target.value)}
                    style={{ ...inputWithIconStyle, paddingRight: '38px' }}
                  />
                  <button type="button" onClick={() => setShowPassword(!showPassword)}
                    style={{ position: 'absolute', right: '12px', top: '10px', background: 'none', border: 'none', color: '#94a3b8', cursor: 'pointer', padding: 0 }}>
                    {showPassword ? <EyeOff size={16} /> : <Eye size={16} />}
                  </button>
                </div>
              </div>
            </>
          ) : (
            <>
              <div>
                <label style={labelStyle}>
                  {isDoctor ? 'Doctor Email or Username' : 'Patient Email or Username'}
                </label>
                <div style={{ position: 'relative' }}>
                  <Mail size={16} style={{ position: 'absolute', left: '12px', top: '12px', color: '#94a3b8' }} />
                  <input
                    type="text" required
                    placeholder={isDoctor ? 'doctor@dermai.org or dr.smith' : 'patient@dermai.org or alex.johnson'}
                    value={identifier} onChange={(e) => setIdentifier(e.target.value)}
                    style={inputWithIconStyle}
                  />
                </div>
              </div>

              <div>
                <label style={labelStyle}>Password</label>
                <div style={{ position: 'relative' }}>
                  <Lock size={16} style={{ position: 'absolute', left: '12px', top: '12px', color: '#94a3b8' }} />
                  <input
                    type={showPassword ? 'text' : 'password'}
                    required placeholder="••••••••"
                    value={password} onChange={(e) => setPassword(e.target.value)}
                    style={{ ...inputWithIconStyle, paddingRight: '38px' }}
                  />
                  <button type="button" onClick={() => setShowPassword(!showPassword)}
                    style={{ position: 'absolute', right: '12px', top: '10px', background: 'none', border: 'none', color: '#94a3b8', cursor: 'pointer', padding: 0 }}>
                    {showPassword ? <EyeOff size={16} /> : <Eye size={16} />}
                  </button>
                </div>
              </div>
            </>
          )}

          {/* Submit */}
          <button
            type="submit"
            disabled={isLoading}
            style={{
              display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '8px',
              padding: '12px', marginTop: '6px', borderRadius: '10px', border: 'none',
              cursor: isLoading ? 'wait' : 'pointer', fontWeight: 600, fontSize: '0.95rem',
              color: 'white',
              background: isDoctor
                ? 'linear-gradient(135deg, #2563eb, #3b82f6)'
                : 'linear-gradient(135deg, #059669, #10b981)',
              boxShadow: isDoctor
                ? '0 4px 15px rgba(37, 99, 235, 0.35)'
                : '0 4px 15px rgba(16, 185, 129, 0.35)',
              opacity: isLoading ? 0.7 : 1,
              transition: 'all 0.2s',
            }}
          >
            {isLoading ? (
              <span>Authenticating...</span>
            ) : (
              <>
                <span>
                  {isRegister
                    ? (isDoctor ? 'Complete Doctor Registration' : 'Create Patient Profile')
                    : (isDoctor ? 'Sign In as Doctor' : 'Sign In as Patient')}
                </span>
                <ArrowRight size={18} />
              </>
            )}
          </button>
        </form>

        {/* Toggle */}
        <div style={{
          marginTop: '1.5rem', paddingTop: '1rem',
          borderTop: '1px solid #f1f5f9',
          display: 'flex', justifyContent: 'center', gap: '6px',
          fontSize: '0.85rem', color: '#64748b',
        }}>
          <span>{isRegister ? 'Already have an account?' : 'Need a new account?'}</span>
          <button
            type="button"
            onClick={() => { setIsRegister(!isRegister); setError(null); }}
            style={{
              background: 'none', border: 'none', padding: 0,
              color: isDoctor ? '#2563eb' : '#059669',
              fontWeight: 600, cursor: 'pointer', textDecoration: 'underline',
            }}
          >
            {isRegister ? 'Sign in here' : 'Register now'}
          </button>
        </div>
      </div>
    </div>
  );
};

export default LoginPage;
