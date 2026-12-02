import React, { useState, useEffect, useCallback } from 'react';
import {
  Activity, FileText, CheckCircle2, AlertTriangle,
  Clock, Eye, Check, ClipboardList, Award, Download, RefreshCw, Stethoscope
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { api } from '../services/api';
import type { HistoryItem, AnalysisResult } from '../types';
import AnalysisReportModal from '../components/AnalysisReportModal';

interface DoctorPortalPageProps {
  onOpenAnalyzer: () => void;
  onOpenMetrics: () => void;
}

const formatImageSrc = (raw?: string | null): string => {
  if (!raw) return '';
  if (raw.startsWith('data:') || raw.startsWith('blob:') || raw.startsWith('http')) {
    return raw;
  }
  return `data:image/jpeg;base64,${raw}`;
};

const DoctorPortalPage: React.FC<DoctorPortalPageProps> = ({ onOpenAnalyzer, onOpenMetrics }) => {
  const { user } = useAuth();
  const [cases, setCases] = useState<HistoryItem[]>([]);
  const [totalCases, setTotalCases] = useState(0);
  const [isLoading, setIsLoading] = useState(true);
  const [statusFilter, setStatusFilter] = useState<'all' | 'pending' | 'verified'>('all');
  const [selectedCaseId, setSelectedCaseId] = useState<string | null>(null);
  const [caseDetails, setCaseDetails] = useState<AnalysisResult | null>(null);
  const [doctorNote, setDoctorNote] = useState('');
  const [doctorVerdict, setDoctorVerdict] = useState<string>('Recommend Clinical Follow-up in 3 Months');
  const [isSavingVerdict, setIsSavingVerdict] = useState(false);
  const [verdictSaved, setVerdictSaved] = useState(false);
  const [verdictError, setVerdictError] = useState<string | null>(null);
  const [reportModalResult, setReportModalResult] = useState<AnalysisResult | null>(null);
  const [loadingReportId, setLoadingReportId] = useState<string | null>(null);

  const fetchCases = useCallback(async () => {
    setIsLoading(true);
    try {
      const res = await api.getHistory(50, 0, undefined, { reportedOnly: true });
      setCases(res.items || []);
      setTotalCases(res.total || 0);
    } catch {
      // fallback
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchCases();
  }, [fetchCases]);

  const handleInspectCase = async (id: string) => {
    setSelectedCaseId(id);
    setVerdictSaved(false);
    setVerdictError(null);
    try {
      const res = await api.getAnalysisById(id);
      setCaseDetails(res);
      setDoctorVerdict(
        res.doctor_verification?.doctor_verdict ||
        (['mel', 'bcc', 'akiec'].includes(res.predicted_class)
          ? 'Suspect Dysplasia / High Risk - Recommend Dermoscopy Biopsy'
          : 'Confirm Benign - No Intervention')
      );
      setDoctorNote(res.doctor_verification?.doctor_notes || '');
    } catch {
      setCaseDetails(null);
    }
  };

  const handleOpenReportFromRow = async (id: string) => {
    setLoadingReportId(id);
    try {
      const res = await api.getAnalysisById(id);
      setReportModalResult(res);
    } catch (err: any) {
      alert(err?.message || 'Unable to load analysis report.');
    } finally {
      setLoadingReportId(null);
    }
  };

  const handleSaveVerdict = async () => {
    if (!selectedCaseId) return;
    setIsSavingVerdict(true);
    setVerdictError(null);
    try {
      const updated = await api.verifyCase(selectedCaseId, {
        verdict: doctorVerdict,
        notes: doctorNote,
        doctor_id: user?.id,
        doctor_name: user?.full_name || 'Dr. Sarah Smith, MD',
        doctor_medical_id: user?.medical_id || 'LIC-DM-84920',
      });
      setCaseDetails(updated);
      setVerdictSaved(true);
      await fetchCases();
    } catch (err: any) {
      setVerdictError(err?.message || 'Failed to save clinical verification.');
    } finally {
      setIsSavingVerdict(false);
    }
  };

  // Compute summary stats
  const pendingCount = cases.filter(c => c.verification_status !== 'verified').length;
  const verifiedCount = cases.filter(c => c.verification_status === 'verified').length;
  const malignantCount = cases.filter(c => ['mel', 'bcc', 'akiec'].includes(c.predicted_class)).length;
  const filteredCases = cases.filter(c => {
    if (statusFilter === 'pending') return c.verification_status !== 'verified';
    if (statusFilter === 'verified') return c.verification_status === 'verified';
    return true;
  });

  return (
    <div className="container" style={{ padding: '2rem 1.5rem 4rem' }}>
      {/* Clinician Header Profile */}
      <div style={{
        background: 'linear-gradient(135deg, rgba(37, 99, 235, 0.08) 0%, rgba(2, 132, 199, 0.06) 100%)',
        border: '1px solid rgba(37, 99, 235, 0.2)',
        borderRadius: '20px',
        padding: '2rem',
        marginBottom: '2rem',
        position: 'relative',
        overflow: 'hidden'
      }}>
        <div style={{ position: 'relative', zIndex: 1, display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '1.5rem' }}>
          <div>
            <div style={{
              display: 'inline-flex', alignItems: 'center', gap: '6px',
              padding: '4px 10px', background: '#eff6ff',
              borderRadius: '20px', color: '#1d4ed8', fontSize: '0.8rem', fontWeight: 600,
              marginBottom: '10px'
            }}>
              <Award size={14} /> Doctor Clinical Workspace
            </div>
            <h1 style={{ fontSize: '1.85rem', fontWeight: 700, color: '#0f172a', fontFamily: 'var(--font-display)', marginBottom: '4px' }}>
              {user?.full_name || 'Dr. Sarah Smith, MD'}
            </h1>
            <div style={{ display: 'flex', gap: '16px', flexWrap: 'wrap', fontSize: '0.88rem', color: '#475569', marginBottom: '1.25rem' }}>
              <span><strong>Specialty:</strong> {user?.specialization || 'Consultant Dermatologist'}</span>
              <span><strong>Affiliation:</strong> {user?.hospital || 'DermAI Clinical Center'}</span>
              <span><strong>License:</strong> {user?.medical_id || 'LIC-DM-84920'}</span>
            </div>
            <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
              <button
                onClick={onOpenAnalyzer}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '8px',
                  padding: '10px 18px',
                  background: 'linear-gradient(135deg, #2563eb, #3b82f6)',
                  border: 'none',
                  borderRadius: '10px',
                  color: 'white',
                  fontWeight: 600,
                  fontSize: '0.9rem',
                  cursor: 'pointer',
                  boxShadow: '0 4px 14px rgba(59, 130, 246, 0.35)'
                }}
              >
                <Activity size={16} />
                <span>Launch Clinical AI Inference</span>
              </button>

              <button
                onClick={onOpenMetrics}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '8px',
                  padding: '10px 16px',
                  background: '#ffffff',
                  border: '1px solid #cbd5e1',
                  borderRadius: '10px',
                  color: '#334155',
                  fontWeight: 600,
                  fontSize: '0.9rem',
                  cursor: 'pointer'
                }}
              >
                <FileText size={16} />
                <span>View HAM10000 Metrics</span>
              </button>
            </div>
          </div>

          {/* Quick Metrics KPI cards */}
          <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap' }}>
            <div style={{
              background: '#ffffff',
              border: '1px solid var(--border-color)',
              borderRadius: '14px',
              padding: '12px 18px',
              textAlign: 'center',
              minWidth: '105px'
            }}>
              <div style={{ fontSize: '1.5rem', fontWeight: 700, color: '#0f172a' }}>{totalCases}</div>
              <div style={{ fontSize: '0.75rem', color: '#64748b' }}>Total Scans</div>
            </div>
            <div style={{
              background: '#ffffff',
              border: '1px solid rgba(37, 99, 235, 0.3)',
              borderRadius: '14px',
              padding: '12px 18px',
              textAlign: 'center',
              minWidth: '105px'
            }}>
              <div style={{ fontSize: '1.5rem', fontWeight: 700, color: '#2563eb' }}>{pendingCount}</div>
              <div style={{ fontSize: '0.75rem', color: '#1d4ed8' }}>Pending Review</div>
            </div>
            <div style={{
              background: '#ffffff',
              border: '1px solid rgba(16, 185, 129, 0.3)',
              borderRadius: '14px',
              padding: '12px 18px',
              textAlign: 'center',
              minWidth: '105px'
            }}>
              <div style={{ fontSize: '1.5rem', fontWeight: 700, color: '#059669' }}>{verifiedCount}</div>
              <div style={{ fontSize: '0.75rem', color: '#047857' }}>Verified</div>
            </div>
            <div style={{
              background: '#ffffff',
              border: '1px solid rgba(239, 68, 68, 0.3)',
              borderRadius: '14px',
              padding: '12px 18px',
              textAlign: 'center',
              minWidth: '105px'
            }}>
              <div style={{ fontSize: '1.5rem', fontWeight: 700, color: '#dc2626' }}>{malignantCount}</div>
              <div style={{ fontSize: '0.75rem', color: '#b91c1c' }}>High Attention</div>
            </div>
          </div>
        </div>
      </div>

      {/* Patient Triage Queue Table */}
      <div style={{
        background: 'var(--bg-card)',
        border: '1px solid var(--border-color)',
        borderRadius: '16px',
        padding: '1.5rem',
        marginBottom: '2rem'
      }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1.25rem', flexWrap: 'wrap', gap: '10px' }}>
          <div>
            <h3 style={{ fontSize: '1.15rem', fontWeight: 700, color: '#0f172a', display: 'flex', alignItems: 'center', gap: '8px' }}>
              <ClipboardList size={18} color="#60a5fa" />
              <span>Patient Case Triage & Review Queue</span>
            </h3>
            <p style={{ fontSize: '0.82rem', color: '#64748b' }}>
              Review patient scans, inspect Grad-CAM activation regions, and log clinical diagnostic opinions.
            </p>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
            {([
              { id: 'all', label: `All (${cases.length})` },
              { id: 'pending', label: `Pending (${pendingCount})` },
              { id: 'verified', label: `Verified (${verifiedCount})` },
            ] as const).map(tab => (
              <button
                key={tab.id}
                onClick={() => setStatusFilter(tab.id)}
                style={{
                  padding: '6px 12px',
                  borderRadius: '8px',
                  fontSize: '0.78rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                  background: statusFilter === tab.id ? '#2563eb' : '#f8fafc',
                  color: statusFilter === tab.id ? '#ffffff' : '#475569',
                  border: `1px solid ${statusFilter === tab.id ? '#2563eb' : '#cbd5e1'}`,
                }}
              >
                {tab.label}
              </button>
            ))}
            <button
              onClick={fetchCases}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '6px',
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
              <RefreshCw size={14} /> Refresh
            </button>
          </div>
        </div>

        {/* Table */}
        {isLoading ? (
          <div style={{ textAlign: 'center', padding: '2.5rem', color: '#64748b' }}>Loading reported patient cases...</div>
        ) : filteredCases.length === 0 ? (
          <div style={{ textAlign: 'center', padding: '3rem 1rem', color: '#64748b' }}>
            <ClipboardList size={40} style={{ opacity: 0.4, margin: '0 auto 10px' }} />
            <p>{cases.length === 0 ? 'No patient cases recorded in database yet.' : 'No cases match the selected filter.'}</p>
            <button
              onClick={onOpenAnalyzer}
              style={{
                marginTop: '12px',
                padding: '8px 16px',
                background: '#eff6ff',
                border: '1px solid #bfdbfe',
                borderRadius: '8px',
                color: '#1d4ed8',
                fontWeight: 600,
                cursor: 'pointer',
                fontSize: '0.85rem'
              }}
            >
              Analyze First Lesion Image
            </button>
          </div>
        ) : (
          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.85rem' }}>
              <thead>
                <tr style={{ borderBottom: '1px solid #e2e8f0', textAlign: 'left', color: '#64748b' }}>
                  <th style={{ padding: '10px 12px' }}>Patient</th>
                  <th style={{ padding: '10px 12px' }}>Timestamp</th>
                  <th style={{ padding: '10px 12px' }}>AI Classification</th>
                  <th style={{ padding: '10px 12px' }}>Confidence</th>
                  <th style={{ padding: '10px 12px' }}>Verification</th>
                  <th style={{ padding: '10px 12px', textAlign: 'right' }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {filteredCases.map(c => {
                  const isHighAttention = ['mel', 'bcc', 'akiec'].includes(c.predicted_class);
                  const isVerified = c.verification_status === 'verified';
                  return (
                    <tr
                      key={c.analysis_id}
                      style={{
                        borderBottom: '1px solid #f1f5f9',
                        transition: 'background 0.15s ease'
                      }}
                      onMouseEnter={e => (e.currentTarget.style.background = '#f8fafc')}
                      onMouseLeave={e => (e.currentTarget.style.background = 'transparent')}
                    >
                      <td style={{ padding: '12px' }}>
                        <div style={{ fontWeight: 600, color: '#0f172a' }}>
                          {c.patient_name || 'Outpatient Scan'}
                        </div>
                        <div style={{ fontSize: '0.74rem', color: '#64748b', fontFamily: 'monospace' }}>
                          {c.patient_medical_id ? `${c.patient_medical_id} · ` : ''}{c.analysis_id.slice(0, 8)}
                        </div>
                      </td>
                      <td style={{ padding: '12px', color: '#334155' }}>
                        {new Date(c.timestamp).toLocaleString(undefined, { dateStyle: 'short', timeStyle: 'short' })}
                      </td>
                      <td style={{ padding: '12px' }}>
                        <span style={{
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: '6px',
                          padding: '3px 8px',
                          borderRadius: '6px',
                          fontSize: '0.78rem',
                          fontWeight: 600,
                          background: isHighAttention ? 'rgba(239, 68, 68, 0.12)' : 'rgba(16, 185, 129, 0.12)',
                          color: isHighAttention ? '#dc2626' : '#059669',
                          border: `1px solid ${isHighAttention ? 'rgba(239, 68, 68, 0.3)' : 'rgba(16, 185, 129, 0.3)'}`
                        }}>
                          {isHighAttention && <AlertTriangle size={12} />}
                          {c.predicted_class_name} ({c.predicted_class.toUpperCase()})
                        </span>
                      </td>
                      <td style={{ padding: '12px', color: '#0f172a', fontWeight: 600 }}>
                        {(c.confidence_score * 100).toFixed(1)}%
                      </td>
                      <td style={{ padding: '12px' }}>
                        {isVerified ? (
                          <div>
                            <span style={{
                              display: 'inline-flex',
                              alignItems: 'center',
                              gap: '4px',
                              padding: '3px 8px',
                              borderRadius: '9999px',
                              fontSize: '0.74rem',
                              fontWeight: 700,
                              background: '#d1fae5',
                              color: '#065f46'
                            }}>
                              <CheckCircle2 size={12} /> Verified
                            </span>
                            {c.doctor_verdict && (
                              <div style={{ fontSize: '0.72rem', color: '#475569', marginTop: '3px', maxWidth: '180px', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }} title={c.doctor_verdict}>
                                {c.doctor_verdict}
                              </div>
                            )}
                          </div>
                        ) : (
                          <span style={{
                            display: 'inline-flex',
                            alignItems: 'center',
                            gap: '4px',
                            padding: '3px 8px',
                            borderRadius: '9999px',
                            fontSize: '0.74rem',
                            fontWeight: 700,
                            background: '#dbeafe',
                            color: '#1e40af'
                          }}>
                            <Clock size={12} /> Pending Review
                          </span>
                        )}
                      </td>
                      <td style={{ padding: '12px', textAlign: 'right' }}>
                        <div style={{ display: 'inline-flex', gap: '6px' }}>
                          <button
                            onClick={() => handleInspectCase(c.analysis_id)}
                            style={{
                              display: 'inline-flex',
                              alignItems: 'center',
                              gap: '4px',
                              padding: '6px 11px',
                              background: '#eff6ff',
                              border: '1px solid #bfdbfe',
                              borderRadius: '6px',
                              color: '#1d4ed8',
                              fontSize: '0.78rem',
                              fontWeight: 600,
                              cursor: 'pointer'
                            }}
                          >
                            <Eye size={13} />
                            <span>{isVerified ? 'Review' : 'Verify'}</span>
                          </button>
                          <button
                            onClick={() => handleOpenReportFromRow(c.analysis_id)}
                            disabled={loadingReportId === c.analysis_id}
                            style={{
                              display: 'inline-flex',
                              alignItems: 'center',
                              gap: '4px',
                              padding: '6px 11px',
                              background: '#f8fafc',
                              border: '1px solid #cbd5e1',
                              borderRadius: '6px',
                              color: '#334155',
                              fontSize: '0.78rem',
                              fontWeight: 600,
                              cursor: 'pointer'
                            }}
                            title="View & Download PDF / JSON / CSV Report"
                          >
                            <Download size={13} />
                            <span>{loadingReportId === c.analysis_id ? '...' : 'Report'}</span>
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Case Review Inspection Modal */}
      {selectedCaseId && caseDetails && (
        <div style={{
          position: 'fixed',
          inset: 0,
          background: 'rgba(0, 0, 0, 0.75)',
          backdropFilter: 'blur(8px)',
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
            maxWidth: '780px',
            width: '100%',
            maxHeight: '90vh',
            overflowY: 'auto',
            padding: '2rem',
            boxShadow: '0 25px 50px -12px rgba(0, 0, 0, 0.7)'
          }}>
            {verdictSaved ? (
              <div style={{ textAlign: 'center', padding: '1.75rem 1rem' }}>
                <CheckCircle2 size={54} color="#10b981" style={{ margin: '0 auto 1rem' }} />
                <h3 style={{ fontSize: '1.3rem', fontWeight: 700, color: '#0f172a', marginBottom: '8px' }}>
                  Clinical Verification Recorded
                </h3>
                <p style={{ color: '#475569', fontSize: '0.9rem', marginBottom: '1.5rem' }}>
                  Verdict and diagnostic notes are now saved and immediately visible on the patient's report ({user?.full_name || 'Dr. Sarah Smith, MD'}).
                </p>
                <div style={{ display: 'flex', justifyContent: 'center', gap: '10px', flexWrap: 'wrap' }}>
                  <button
                    onClick={() => {
                      setReportModalResult(caseDetails);
                    }}
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: '6px',
                      padding: '10px 18px',
                      background: 'linear-gradient(135deg, #0284c7, #2563eb)',
                      border: 'none',
                      borderRadius: '10px',
                      color: '#ffffff',
                      fontWeight: 600,
                      cursor: 'pointer',
                      fontSize: '0.86rem'
                    }}
                  >
                    <Download size={16} />
                    <span>Download Signed Report (PDF / JSON / CSV)</span>
                  </button>
                  <button
                    onClick={() => {
                      setSelectedCaseId(null);
                      setCaseDetails(null);
                      setVerdictSaved(false);
                    }}
                    style={{
                      padding: '10px 18px',
                      background: '#f8fafc',
                      border: '1px solid #cbd5e1',
                      borderRadius: '10px',
                      color: '#334155',
                      fontWeight: 600,
                      cursor: 'pointer',
                      fontSize: '0.86rem'
                    }}
                  >
                    Done
                  </button>
                </div>
              </div>
            ) : (
              <>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1.25rem', borderBottom: '1px solid var(--border-color)', paddingBottom: '1rem' }}>
                  <div>
                    <span style={{ fontSize: '0.78rem', color: '#2563eb', fontWeight: 700 }}>
                      CASE AUDIT · {caseDetails.patient_info?.patient_name || 'Outpatient Scan'}
                      {caseDetails.patient_info?.patient_medical_id ? ` (${caseDetails.patient_info.patient_medical_id})` : ''}
                    </span>
                    <h3 style={{ fontSize: '1.25rem', fontWeight: 700, color: '#0f172a', margin: '2px 0 0' }}>
                      Inspection: {caseDetails.predicted_class_name} ({caseDetails.predicted_class.toUpperCase()})
                    </h3>
                  </div>
                  <button
                    onClick={() => setSelectedCaseId(null)}
                    style={{
                      background: 'none',
                      border: 'none',
                      color: '#64748b',
                      cursor: 'pointer',
                      fontSize: '1.2rem'
                    }}
                  >
                    ✕
                  </button>
                </div>

                {/* Grid: Original + GradCAM + Softmax distribution */}
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '1rem', marginBottom: '1.25rem' }}>
                  {/* Original Image */}
                  {caseDetails.original_image_base64 && (
                    <div>
                      <h4 style={{ fontSize: '0.85rem', fontWeight: 600, color: '#334155', marginBottom: '8px' }}>
                        Original Patient Photo
                      </h4>
                      <img
                        src={formatImageSrc(caseDetails.original_image_base64)}
                        alt="Original Lesion"
                        style={{ width: '100%', height: '210px', objectFit: 'contain', background: '#0f172a', borderRadius: '12px', border: '1px solid var(--border-color)' }}
                      />
                    </div>
                  )}

                  {/* GradCAM Heatmap */}
                  <div>
                    <h4 style={{ fontSize: '0.85rem', fontWeight: 600, color: '#334155', marginBottom: '8px' }}>
                      Grad-CAM Saliency Map
                    </h4>
                    {caseDetails.explainability ? (
                      <img
                        src={formatImageSrc(caseDetails.explainability.overlay_base64)}
                        alt="Grad-CAM Activation"
                        style={{ width: '100%', height: '210px', objectFit: 'contain', background: '#000', borderRadius: '12px', border: '1px solid var(--border-color)' }}
                      />
                    ) : (
                      <div style={{ height: '210px', background: '#f1f5f9', borderRadius: '12px', display: 'flex', alignItems: 'center', justifyContent: 'center', color: '#64748b' }}>
                        No Grad-CAM overlay available
                      </div>
                    )}
                  </div>

                  {/* Differential Probabilities */}
                  <div>
                    <h4 style={{ fontSize: '0.85rem', fontWeight: 600, color: '#334155', marginBottom: '8px' }}>
                      Differential Softmax (Top-3)
                    </h4>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                      {caseDetails.top_predictions.map(pred => (
                        <div key={pred.class_code} style={{ background: '#f8fafc', padding: '8px 12px', borderRadius: '8px', border: '1px solid #e2e8f0' }}>
                          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem', marginBottom: '4px' }}>
                            <span style={{ color: '#0f172a', fontWeight: 500 }}>{pred.class_name} ({pred.class_code})</span>
                            <span style={{ color: '#2563eb', fontWeight: 600 }}>{pred.percentage.toFixed(1)}%</span>
                          </div>
                          <div style={{ width: '100%', height: '6px', background: '#e2e8f0', borderRadius: '3px', overflow: 'hidden' }}>
                            <div style={{ width: `${pred.percentage}%`, height: '100%', background: '#3b82f6', borderRadius: '3px' }} />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>

                {/* Automated Clinical Screening Note */}
                {caseDetails.clinical_review && (
                  <div style={{
                    background: caseDetails.clinical_review.flagged ? '#fffbeb' : '#f0fdf4',
                    border: `1px solid ${caseDetails.clinical_review.flagged ? '#fcd34d' : '#86efac'}`,
                    borderRadius: '10px',
                    padding: '10px 14px',
                    marginBottom: '1rem',
                    fontSize: '0.82rem',
                    color: caseDetails.clinical_review.flagged ? '#92400e' : '#166534'
                  }}>
                    <strong>Automated Screening ({caseDetails.clinical_review.status_label}):</strong> {caseDetails.clinical_review.summary}
                  </div>
                )}

                {/* Doctor Note & Verdict Form */}
                <div style={{ background: '#f8fafc', border: '1px solid #e2e8f0', borderRadius: '12px', padding: '1.25rem', marginBottom: '1.25rem' }}>
                  <h4 style={{ fontSize: '0.9rem', fontWeight: 600, color: '#0f172a', marginBottom: '8px', display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <Stethoscope size={16} color="#2563eb" />
                    <span>Physician Clinical Verification &amp; Triage Verdict</span>
                  </h4>

                  <div style={{ marginBottom: '10px' }}>
                    <label style={{ display: 'block', fontSize: '0.8rem', color: '#475569', fontWeight: 600, marginBottom: '4px' }}>Clinical Verdict</label>
                    <select
                      value={doctorVerdict}
                      onChange={e => setDoctorVerdict(e.target.value)}
                      style={{
                        width: '100%',
                        padding: '8px 12px',
                        background: '#ffffff',
                        border: '1px solid #cbd5e1',
                        borderRadius: '8px',
                        color: '#0f172a',
                        fontSize: '0.85rem'
                      }}
                    >
                      <option value="Confirm Benign - No Intervention">Confirm Benign - No Intervention</option>
                      <option value="Recommend Clinical Follow-up in 3 Months">Recommend Clinical Follow-up in 3 Months</option>
                      <option value="Suspect Dysplasia / High Risk - Recommend Dermoscopy Biopsy">Suspect Dysplasia / High Risk - Recommend Dermoscopy Biopsy</option>
                      <option value="Re-take Photo - Ambiguous Saliency Quality">Re-take Photo - Ambiguous Saliency Quality</option>
                    </select>
                  </div>

                  <div>
                    <label style={{ display: 'block', fontSize: '0.8rem', color: '#475569', fontWeight: 600, marginBottom: '4px' }}>Doctor's Notes</label>
                    <textarea
                      rows={3}
                      placeholder="Enter clinical assessment notes, lesion perimeter observation, or biopsy instructions..."
                      value={doctorNote}
                      onChange={e => setDoctorNote(e.target.value)}
                      style={{
                        width: '100%',
                        padding: '8px 12px',
                        background: '#ffffff',
                        border: '1px solid #cbd5e1',
                        borderRadius: '8px',
                        color: '#0f172a',
                        fontSize: '0.85rem',
                        resize: 'vertical'
                      }}
                    />
                  </div>
                  {verdictError && (
                    <div style={{ marginTop: '8px', fontSize: '0.8rem', color: '#dc2626' }}>
                      {verdictError}
                    </div>
                  )}
                </div>

                {/* Modal Actions */}
                <div style={{ display: 'flex', gap: '10px', justifyContent: 'space-between', flexWrap: 'wrap' }}>
                  <button
                    onClick={() => setReportModalResult(caseDetails)}
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: '6px',
                      padding: '10px 14px',
                      background: '#f8fafc',
                      border: '1px solid #cbd5e1',
                      borderRadius: '10px',
                      color: '#334155',
                      fontWeight: 600,
                      cursor: 'pointer',
                      fontSize: '0.84rem'
                    }}
                  >
                    <Download size={15} />
                    <span>Download Report</span>
                  </button>

                  <div style={{ display: 'flex', gap: '10px' }}>
                    <button
                      onClick={() => setSelectedCaseId(null)}
                      style={{
                        padding: '10px 16px',
                        background: '#ffffff',
                        border: '1px solid #cbd5e1',
                        borderRadius: '10px',
                        color: '#475569',
                        cursor: 'pointer',
                        fontSize: '0.85rem'
                      }}
                    >
                      Close
                    </button>
                    <button
                      onClick={handleSaveVerdict}
                      disabled={isSavingVerdict}
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: '6px',
                        padding: '10px 18px',
                        background: 'linear-gradient(135deg, #059669, #10b981)',
                        border: 'none',
                        borderRadius: '10px',
                        color: 'white',
                        fontWeight: 600,
                        cursor: 'pointer',
                        fontSize: '0.85rem'
                      }}
                    >
                      <Check size={16} />
                      <span>{isSavingVerdict ? 'Saving...' : 'Sign & Verify Case'}</span>
                    </button>
                  </div>
                </div>
              </>
            )}
          </div>
        </div>
      )}

      {reportModalResult && (
        <AnalysisReportModal
          isOpen={!!reportModalResult}
          onClose={() => setReportModalResult(null)}
          result={reportModalResult}
        />
      )}
    </div>
  );
};

export default DoctorPortalPage;

