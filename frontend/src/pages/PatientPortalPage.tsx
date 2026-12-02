import React, { useState, useEffect, useCallback } from 'react';
import {
  Camera, Stethoscope, CheckCircle2, AlertTriangle,
  Clock, Shield, FileText, ChevronRight, Info, RefreshCw, Download
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { api } from '../services/api';
import type { AnalysisResult, DoctorInfo, HistoryItem } from '../types';
import AnalysisReportModal from '../components/AnalysisReportModal';

interface PatientPortalPageProps {
  onStartScan: () => void;
  onViewHistory: () => void;
}

const PatientPortalPage: React.FC<PatientPortalPageProps> = ({ onStartScan, onViewHistory }) => {
  const { user } = useAuth();
  const [doctors, setDoctors] = useState<DoctorInfo[]>([]);
  const [recentScans, setRecentScans] = useState<HistoryItem[]>([]);
  const [loadingScans, setLoadingScans] = useState(true);
  const [consultModalDoc, setConsultModalDoc] = useState<DoctorInfo | null>(null);
  const [selectedScanForConsult, setSelectedScanForConsult] = useState<string>('');
  const [submittingConsult, setSubmittingConsult] = useState(false);
  const [consultationSent, setConsultationSent] = useState(false);
  const [consultError, setConsultError] = useState<string | null>(null);
  const [reportModalData, setReportModalData] = useState<AnalysisResult | null>(null);
  const [loadingReportId, setLoadingReportId] = useState<string | null>(null);

  const loadPatientScans = useCallback(async () => {
    setLoadingScans(true);
    try {
      const res = await api.getHistory(25, 0, undefined, user?.id ? { patientId: user.id } : undefined);
      setRecentScans(res.items || []);
      if (res.items && res.items.length > 0 && !selectedScanForConsult) {
        setSelectedScanForConsult(res.items[0].analysis_id);
      }
    } catch {
      // ignore transient errors
    } finally {
      setLoadingScans(false);
    }
  }, [user?.id, selectedScanForConsult]);

  useEffect(() => {
    api.getDoctors()
      .then(res => setDoctors(res.doctors || []))
      .catch(() => {});

    loadPatientScans();
  }, [loadPatientScans]);

  const handleOpenReport = async (analysisId: string) => {
    setLoadingReportId(analysisId);
    try {
      const fullReport = await api.getAnalysisById(analysisId);
      setReportModalData(fullReport);
    } catch (err: any) {
      alert(err?.message || 'Unable to load full analysis report.');
    } finally {
      setLoadingReportId(null);
    }
  };

  const handleBookConsult = (doc: DoctorInfo) => {
    setConsultModalDoc(doc);
    setConsultError(null);
    setConsultationSent(false);
    if (recentScans.length > 0) {
      setSelectedScanForConsult(recentScans[0].analysis_id);
    }
  };

  const submitConsult = async () => {
    if (!consultModalDoc || !selectedScanForConsult) {
      setConsultError('Please complete a skin scan first before requesting doctor review.');
      return;
    }
    setSubmittingConsult(true);
    setConsultError(null);
    try {
      await api.reportCaseToDoctor(selectedScanForConsult, {
        doctor_id: consultModalDoc.id,
        doctor_name: consultModalDoc.name,
        patient_id: user?.id,
        patient_name: user?.full_name,
        patient_medical_id: user?.medical_id,
      });
      setConsultationSent(true);
      await loadPatientScans();
      setTimeout(() => {
        setConsultModalDoc(null);
        setConsultationSent(false);
      }, 1800);
    } catch (err: any) {
      setConsultError(err?.message || 'Failed to send case to doctor.');
    } finally {
      setSubmittingConsult(false);
    }
  };

  const verifiedCount = recentScans.filter(s => s.verification_status === 'verified').length;
  const pendingCount = recentScans.filter(s => s.verification_status !== 'verified').length;

  return (
    <div className="container" style={{ padding: '2rem 1.5rem 4rem' }}>
      {/* Welcome Banner */}
      <div style={{
        background: 'linear-gradient(135deg, rgba(37, 99, 235, 0.08) 0%, rgba(2, 132, 199, 0.06) 100%)',
        border: '1px solid rgba(37, 99, 235, 0.2)',
        borderRadius: '20px',
        padding: '2rem',
        marginBottom: '2rem',
        position: 'relative',
        overflow: 'hidden'
      }}>
        <div style={{ position: 'relative', zIndex: 1, maxWidth: '720px' }}>
          <div style={{ display: 'inline-flex', alignItems: 'center', gap: '6px', padding: '4px 10px', background: '#eff6ff', borderRadius: '20px', color: '#1d4ed8', fontSize: '0.8rem', fontWeight: 600, marginBottom: '12px' }}>
            <Shield size={14} /> Personal Skin Screening Portal
          </div>
          <h1 style={{ fontSize: '2rem', fontWeight: 700, color: '#0f172a', fontFamily: 'var(--font-display)', marginBottom: '8px' }}>
            Hello, {user?.full_name || 'Patient'}
          </h1>
          <p style={{ color: '#475569', fontSize: '0.95rem', lineHeight: 1.6, marginBottom: '1.5rem' }}>
            Track skin spots, monitor changes over time using computer vision assistance, and connect directly with certified dermatologists for follow-up review.
          </p>

          <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap' }}>
            <button
              onClick={onStartScan}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '8px',
                padding: '12px 20px',
                background: 'linear-gradient(135deg, #2563eb, #0284c7)',
                border: 'none',
                borderRadius: '12px',
                color: 'white',
                fontWeight: 600,
                fontSize: '0.95rem',
                cursor: 'pointer',
                boxShadow: '0 4px 14px rgba(37, 99, 235, 0.3)'
              }}
            >
              <Camera size={18} />
              <span>Scan a New Skin Spot</span>
            </button>

            <button
              onClick={onViewHistory}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '8px',
                padding: '12px 18px',
                background: '#ffffff',
                border: '1px solid #e2e8f0',
                borderRadius: '12px',
                color: '#334155',
                fontWeight: 500,
                fontSize: '0.95rem',
                cursor: 'pointer'
              }}
            >
              <Clock size={16} />
              <span>View Past Scans</span>
            </button>
          </div>
        </div>

        {/* Decorative Badge */}
        <div style={{
          position: 'absolute',
          right: '2rem',
          top: '50%',
          transform: 'translateY(-50%)',
          display: 'none',
          opacity: 0.15,
        }}>
          <Shield size={180} color="#10b981" />
        </div>
      </div>

      {/* My Skin Scan Reports & Doctor Verification Status */}
      <div style={{
        background: 'var(--bg-card)',
        border: '1px solid var(--border-color)',
        borderRadius: '18px',
        padding: '1.5rem',
        marginBottom: '2.5rem'
      }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px', marginBottom: '1.25rem' }}>
          <div>
            <h2 style={{ fontSize: '1.25rem', fontWeight: 700, color: '#0f172a', fontFamily: 'var(--font-display)', display: 'flex', alignItems: 'center', gap: '8px', margin: 0 }}>
              <FileText size={20} color="#2563eb" />
              <span>My Scan Reports &amp; Doctor Verification</span>
            </h2>
            <p style={{ fontSize: '0.84rem', color: '#64748b', marginTop: '4px' }}>
              Every skin scan you run is automatically sent to the dermatologist queue. Verified verdicts and downloadable PDF/JSON/CSV reports appear here.
            </p>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
            <span className="badge badge-green">{verifiedCount} Doctor Verified</span>
            <span className="badge badge-blue">{pendingCount} Pending Review</span>
            <button
              type="button"
              onClick={loadPatientScans}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '5px',
                padding: '6px 12px',
                background: '#f8fafc',
                border: '1px solid #cbd5e1',
                borderRadius: '8px',
                color: '#334155',
                fontSize: '0.8rem',
                fontWeight: 600,
                cursor: 'pointer'
              }}
            >
              <RefreshCw size={13} /> Refresh
            </button>
          </div>
        </div>

        {loadingScans ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
            <div className="skeleton" style={{ height: 76, borderRadius: 12 }} />
            <div className="skeleton" style={{ height: 76, borderRadius: 12 }} />
          </div>
        ) : recentScans.length === 0 ? (
          <div style={{ textAlign: 'center', padding: '2.25rem 1rem', background: '#f8fafc', borderRadius: '14px', border: '1px dashed #cbd5e1' }}>
            <Camera size={36} color="#94a3b8" style={{ margin: '0 auto 10px' }} />
            <p style={{ fontWeight: 600, color: '#0f172a', marginBottom: '4px' }}>No scans recorded for your account yet</p>
            <p style={{ fontSize: '0.84rem', color: '#64748b', marginBottom: '1rem' }}>
              Upload a skin photo to receive AI classification, Grad-CAM visuals, and automatic dermatologist review.
            </p>
            <button
              type="button"
              onClick={onStartScan}
              className="btn-primary"
              style={{ padding: '9px 18px', fontSize: '0.86rem' }}
            >
              <Camera size={16} /> Scan New Skin Image
            </button>
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
            {recentScans.map(scan => {
              const isVerified = scan.verification_status === 'verified';
              const isHighRisk = ['mel', 'bcc', 'akiec'].includes(scan.predicted_class);
              return (
                <div
                  key={scan.analysis_id}
                  style={{
                    background: '#f8fafc',
                    border: `1px solid ${isVerified ? '#a7f3d0' : '#e2e8f0'}`,
                    borderRadius: '14px',
                    padding: '1rem 1.25rem',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: '10px'
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '10px' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
                      <span style={{
                        padding: '4px 10px',
                        borderRadius: '8px',
                        fontSize: '0.76rem',
                        fontWeight: 700,
                        background: isHighRisk ? '#fef2f2' : '#ecfdf5',
                        color: isHighRisk ? '#dc2626' : '#059669',
                        border: `1px solid ${isHighRisk ? '#fecaca' : '#a7f3d0'}`
                      }}>
                        {scan.predicted_class.toUpperCase()} · {(scan.confidence_score * 100).toFixed(1)}%
                      </span>
                      <div>
                        <div style={{ fontSize: '0.94rem', fontWeight: 700, color: '#0f172a' }}>
                          {scan.predicted_class_name}
                        </div>
                        <div style={{ fontSize: '0.76rem', color: '#64748b' }}>
                          Scan ID: {scan.analysis_id.slice(0, 8)} · {new Date(scan.timestamp).toLocaleString()} · Quality: {scan.quality_status}
                        </div>
                      </div>
                    </div>

                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                      <span style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '5px',
                        padding: '4px 10px',
                        borderRadius: '9999px',
                        fontSize: '0.75rem',
                        fontWeight: 700,
                        background: isVerified ? '#d1fae5' : '#dbeafe',
                        color: isVerified ? '#065f46' : '#1e40af'
                      }}>
                        {isVerified ? <CheckCircle2 size={13} /> : <Clock size={13} />}
                        {isVerified ? 'Doctor Verified' : 'Reported · Pending Verification'}
                      </span>

                      <button
                        type="button"
                        onClick={() => handleOpenReport(scan.analysis_id)}
                        disabled={loadingReportId === scan.analysis_id}
                        style={{
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: '6px',
                          padding: '7px 13px',
                          background: 'linear-gradient(135deg, #0284c7, #2563eb)',
                          border: 'none',
                          borderRadius: '9px',
                          color: '#ffffff',
                          fontSize: '0.8rem',
                          fontWeight: 600,
                          cursor: 'pointer'
                        }}
                      >
                        <Download size={14} />
                        <span>{loadingReportId === scan.analysis_id ? 'Loading...' : 'View & Download Report'}</span>
                      </button>
                    </div>
                  </div>

                  {/* Doctor Verdict Strip in Patient Report */}
                  {isVerified ? (
                    <div style={{
                      background: '#ecfdf5',
                      border: '1px solid #a7f3d0',
                      borderRadius: '10px',
                      padding: '10px 12px',
                      fontSize: '0.82rem',
                      color: '#065f46'
                    }}>
                      <div style={{ fontWeight: 700, marginBottom: '2px', display: 'flex', alignItems: 'center', gap: '6px', flexWrap: 'wrap' }}>
                        <Stethoscope size={14} />
                        <span>Verified by {scan.verified_by_doctor_name || 'Attending Dermatologist'}</span>
                        {scan.verified_at && (
                          <span style={{ fontWeight: 500, fontSize: '0.74rem', color: '#047857' }}>
                            ({new Date(scan.verified_at).toLocaleString()})
                          </span>
                        )}
                      </div>
                      <div><strong>Clinical Verdict:</strong> {scan.doctor_verdict}</div>
                      {scan.doctor_notes && (
                        <div><strong>Doctor Notes:</strong> {scan.doctor_notes}</div>
                      )}
                    </div>
                  ) : (
                    <div style={{
                      background: '#eff6ff',
                      border: '1px solid #bfdbfe',
                      borderRadius: '10px',
                      padding: '8px 12px',
                      fontSize: '0.78rem',
                      color: '#1e40af',
                      display: 'flex',
                      alignItems: 'center',
                      gap: '6px'
                    }}>
                      <AlertTriangle size={14} color="#2563eb" style={{ flexShrink: 0 }} />
                      <span>
                        Reported to <strong>{scan.assigned_doctor_name || 'Dermatology Clinical Queue'}</strong>. Doctor review and verdict will appear here once signed.
                      </span>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Grid: Instructions & ABCDE Guidelines */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))',
        gap: '1.5rem',
        marginBottom: '2.5rem'
      }}>
        {/* Photo Capture Tips */}
        <div style={{
          background: 'var(--bg-card)',
          border: '1px solid var(--border-color)',
          borderRadius: '16px',
          padding: '1.5rem'
        }}>
          <h3 style={{ fontSize: '1.1rem', fontWeight: 600, color: '#0f172a', marginBottom: '12px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Camera size={18} color="#2563eb" />
            <span>How to Take a High-Quality Skin Photo</span>
          </h3>
          <ul style={{ listStyle: 'none', padding: 0, margin: 0, display: 'flex', flexDirection: 'column', gap: '10px' }}>
            <li style={{ display: 'flex', alignItems: 'flex-start', gap: '8px', fontSize: '0.88rem', color: '#334155' }}>
              <CheckCircle2 size={16} color="#059669" style={{ flexShrink: 0, marginTop: '3px' }} />
              <span><strong>Good Lighting:</strong> Use natural daylight or bright, even indoor light without direct flash reflection.</span>
            </li>
            <li style={{ display: 'flex', alignItems: 'flex-start', gap: '8px', fontSize: '0.88rem', color: '#334155' }}>
              <CheckCircle2 size={16} color="#059669" style={{ flexShrink: 0, marginTop: '3px' }} />
              <span><strong>Focus on the Spot:</strong> Hold camera ~10–15 cm away so the lesion fills the center of the screen clearly.</span>
            </li>
            <li style={{ display: 'flex', alignItems: 'flex-start', gap: '8px', fontSize: '0.88rem', color: '#334155' }}>
              <CheckCircle2 size={16} color="#059669" style={{ flexShrink: 0, marginTop: '3px' }} />
              <span><strong>Keep Steady:</strong> Ensure no motion blur so the edge details and pigmentation are sharp.</span>
            </li>
          </ul>
        </div>

        {/* ABCDE Early Warning Signs */}
        <div style={{
          background: 'var(--bg-card)',
          border: '1px solid var(--border-color)',
          borderRadius: '16px',
          padding: '1.5rem'
        }}>
          <h3 style={{ fontSize: '1.1rem', fontWeight: 600, color: '#0f172a', marginBottom: '12px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Info size={18} color="#2563eb" />
            <span>ABCDE Rule for Melanoma Screening</span>
          </h3>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, 1fr)', gap: '8px', textAlign: 'center' }}>
            {[
              { letter: 'A', title: 'Asymmetry', desc: 'One half does not match the other' },
              { letter: 'B', title: 'Border', desc: 'Edges are irregular or notched' },
              { letter: 'C', title: 'Color', desc: 'Varying shades of tan, brown, black' },
              { letter: 'D', title: 'Diameter', desc: 'Greater than 6mm (pencil eraser)' },
              { letter: 'E', title: 'Evolving', desc: 'Changing in size, shape, or symptom' },
            ].map(item => (
              <div key={item.letter} style={{
                background: '#eff6ff',
                border: '1px solid #bfdbfe',
                borderRadius: '10px',
                padding: '10px 4px'
              }}>
                <div style={{ fontSize: '1.25rem', fontWeight: 800, color: '#1d4ed8' }}>{item.letter}</div>
                <div style={{ fontSize: '0.75rem', fontWeight: 600, color: '#0f172a', marginTop: '2px' }}>{item.title}</div>
                <div style={{ fontSize: '0.65rem', color: '#475569', marginTop: '4px', lineHeight: 1.2 }}>{item.desc}</div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Available Dermatologists Section */}
      <div style={{ marginBottom: '2.5rem' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem' }}>
          <div>
            <h2 style={{ fontSize: '1.3rem', fontWeight: 700, color: '#0f172a', fontFamily: 'var(--font-display)' }}>
              Certified Dermatologists for Review
            </h2>
            <p style={{ fontSize: '0.85rem', color: '#64748b' }}>
              Connect directly with verified specialists to review your scan and provide clinical advice.
            </p>
          </div>
        </div>

        <div style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fill, minmax(340px, 1fr))',
          gap: '1rem'
        }}>
          {doctors.map(doc => (
            <div
              key={doc.id}
              style={{
                background: 'var(--bg-card)',
                border: '1px solid var(--border-color)',
                borderRadius: '16px',
                padding: '1.25rem',
                display: 'flex',
                flexDirection: 'column',
                justifyContent: 'space-between'
              }}
            >
              <div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '12px', marginBottom: '10px' }}>
                  <div style={{
                    width: 44,
                    height: 44,
                    borderRadius: '50%',
                    background: 'rgba(59, 130, 246, 0.15)',
                    border: '1px solid rgba(59, 130, 246, 0.3)',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    color: '#60a5fa'
                  }}>
                    <Stethoscope size={20} />
                  </div>
                  <div>
                    <h4 style={{ fontSize: '1rem', fontWeight: 600, color: '#0f172a', margin: 0 }}>
                      {doc.name}
                    </h4>
                    <span style={{ fontSize: '0.78rem', color: '#059669', display: 'flex', alignItems: 'center', gap: '4px' }}>
                      <span style={{ width: 6, height: 6, borderRadius: '50%', background: '#10b981' }} />
                      Available for Tele-Review
                    </span>
                  </div>
                </div>

                <div style={{ fontSize: '0.85rem', color: '#334155', marginBottom: '4px' }}>
                  <strong>Specialty:</strong> {doc.specialization}
                </div>
                <div style={{ fontSize: '0.82rem', color: '#64748b', marginBottom: '12px' }}>
                  <strong>Affiliation:</strong> {doc.hospital} · License: {doc.medical_id || 'Verified'}
                </div>
              </div>

              <button
                onClick={() => handleBookConsult(doc)}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  gap: '6px',
                  width: '100%',
                  padding: '9px 12px',
                  background: 'rgba(59, 130, 246, 0.15)',
                  border: '1px solid rgba(59, 130, 246, 0.35)',
                  borderRadius: '10px',
                  color: '#60a5fa',
                  fontSize: '0.85rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                  transition: 'all 0.15s ease'
                }}
              >
                <span>Request Case Review</span>
                <ChevronRight size={15} />
              </button>
            </div>
          ))}
        </div>
      </div>

      {/* Consultation Modal */}
      {consultModalDoc && (
        <div style={{
          position: 'fixed',
          inset: 0,
          background: 'rgba(0, 0, 0, 0.7)',
          backdropFilter: 'blur(6px)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          zIndex: 1000,
          padding: '1rem'
        }}>
          <div style={{
            background: 'var(--bg-card)',
            border: '1px solid var(--border-color)',
            borderRadius: '20px',
            maxWidth: '480px',
            width: '100%',
            padding: '2rem',
            boxShadow: '0 25px 50px -12px rgba(0, 0, 0, 0.5)'
          }}>
            {consultationSent ? (
              <div style={{ textAlign: 'center', padding: '1rem 0' }}>
                <CheckCircle2 size={54} color="#10b981" style={{ margin: '0 auto 1rem' }} />
                <h3 style={{ fontSize: '1.25rem', fontWeight: 700, color: '#0f172a', marginBottom: '8px' }}>
                  Case Sent Successfully!
                </h3>
                <p style={{ color: '#475569', fontSize: '0.9rem' }}>
                  Your scan report and Grad-CAM visuals have been assigned to <strong>{consultModalDoc.name}</strong> for verification.
                </p>
              </div>
            ) : (
              <>
                <h3 style={{ fontSize: '1.25rem', fontWeight: 700, color: '#0f172a', marginBottom: '8px' }}>
                  Send Scan to {consultModalDoc.name}
                </h3>
                <p style={{ color: '#475569', fontSize: '0.85rem', marginBottom: '1rem' }}>
                  The doctor will inspect your DermAI screening score, lesion segmentation, Grad-CAM heatmap, and sign a clinical verification verdict.
                </p>

                <div style={{
                  background: '#f8fafc',
                  border: '1px solid #e2e8f0',
                  borderRadius: '12px',
                  padding: '12px',
                  marginBottom: '1rem',
                  fontSize: '0.85rem',
                  color: '#334155'
                }}>
                  <div><strong>Patient:</strong> {user?.full_name || 'Patient'} ({user?.medical_id || 'Outpatient'})</div>
                  <div><strong>Doctor:</strong> {consultModalDoc.name}</div>
                  <div><strong>Clinic:</strong> {consultModalDoc.hospital}</div>
                </div>

                {recentScans.length > 0 ? (
                  <div style={{ marginBottom: '1rem' }}>
                    <label style={{ display: 'block', fontSize: '0.8rem', fontWeight: 600, color: '#334155', marginBottom: '6px' }}>
                      Select Scan to Send
                    </label>
                    <select
                      value={selectedScanForConsult}
                      onChange={e => setSelectedScanForConsult(e.target.value)}
                      style={{
                        width: '100%',
                        padding: '8px 10px',
                        background: '#ffffff',
                        border: '1px solid #cbd5e1',
                        borderRadius: '8px',
                        color: '#0f172a',
                        fontSize: '0.84rem'
                      }}
                    >
                      {recentScans.map(s => (
                        <option key={s.analysis_id} value={s.analysis_id}>
                          {s.predicted_class.toUpperCase()} ({(s.confidence_score * 100).toFixed(1)}%) — {new Date(s.timestamp).toLocaleDateString()}
                        </option>
                      ))}
                    </select>
                  </div>
                ) : (
                  <div style={{ marginBottom: '1rem', fontSize: '0.82rem', color: '#b45309', background: '#fffbeb', padding: '10px', borderRadius: '8px', border: '1px solid #fde68a' }}>
                    You haven't scanned a skin image yet. Please run a scan first so we can attach the report.
                  </div>
                )}

                {consultError && (
                  <div style={{ marginBottom: '1rem', fontSize: '0.82rem', color: '#dc2626' }}>
                    {consultError}
                  </div>
                )}

                <div style={{ display: 'flex', gap: '10px', justifyContent: 'flex-end' }}>
                  <button
                    onClick={() => setConsultModalDoc(null)}
                    style={{
                      padding: '10px 16px',
                      background: '#f8fafc',
                      border: '1px solid #cbd5e1',
                      borderRadius: '10px',
                      color: '#475569',
                      cursor: 'pointer',
                      fontSize: '0.85rem'
                    }}
                  >
                    Cancel
                  </button>
                  <button
                    onClick={submitConsult}
                    disabled={submittingConsult || recentScans.length === 0}
                    style={{
                      padding: '10px 18px',
                      background: 'linear-gradient(135deg, #059669, #10b981)',
                      border: 'none',
                      borderRadius: '10px',
                      color: 'white',
                      fontWeight: 600,
                      cursor: recentScans.length === 0 ? 'not-allowed' : 'pointer',
                      opacity: recentScans.length === 0 ? 0.6 : 1,
                      fontSize: '0.85rem'
                    }}
                  >
                    {submittingConsult ? 'Sending...' : 'Confirm & Send Case'}
                  </button>
                </div>
              </>
            )}
          </div>
        </div>
      )}

      {reportModalData && (
        <AnalysisReportModal
          isOpen={!!reportModalData}
          onClose={() => setReportModalData(null)}
          result={reportModalData}
        />
      )}
    </div>
  );
};

export default PatientPortalPage;

