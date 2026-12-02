import React, { useState, useEffect, useCallback } from 'react';
import {
  History, Trash2, ChevronLeft, ChevronRight, Filter,
  Clock, Search, AlertCircle, RefreshCw, Download, CheckCircle2, Stethoscope
} from 'lucide-react';
import { api } from '../services/api';
import { useAuth } from '../context/AuthContext';
import type { AnalysisResult, HistoryItem, HistoryResponse } from '../types';
import AnalysisReportModal from '../components/AnalysisReportModal';

const CLASS_COLORS: Record<string, string> = {
  mel: '#f87171',
  bcc: '#fb923c',
  akiec: '#fbbf24',
  bkl: '#34d399',
  df: '#34d399',
  nv: '#34d399',
  vasc: '#60a5fa',
};

const CLASS_LABELS: Record<string, string> = {
  akiec: 'AKIEC', bcc: 'BCC', bkl: 'BKL', df: 'DF', mel: 'MEL', nv: 'NV', vasc: 'VASC',
};

const HistoryPage: React.FC = () => {
  const { user, role } = useAuth();
  const [data, setData] = useState<HistoryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [page, setPage] = useState(0);
  const [classFilter, setClassFilter] = useState('');
  const [deleting, setDeleting] = useState<string | null>(null);
  const [reportModalData, setReportModalData] = useState<AnalysisResult | null>(null);
  const [loadingReportId, setLoadingReportId] = useState<string | null>(null);
  const LIMIT = 10;

  const fetchHistory = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getHistory(LIMIT, page * LIMIT, classFilter || undefined, {
        patientId: role === 'patient' ? user?.id : undefined,
      });
      setData(res);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }, [page, classFilter, role, user?.id]);

  useEffect(() => { fetchHistory(); }, [fetchHistory]);

  const handleViewReport = async (id: string) => {
    setLoadingReportId(id);
    try {
      const full = await api.getAnalysisById(id);
      setReportModalData(full);
    } catch (e: any) {
      alert('Failed to load report: ' + e.message);
    } finally {
      setLoadingReportId(null);
    }
  };

  const handleDelete = async (id: string) => {
    setDeleting(id);
    try {
      await api.deleteAnalysis(id);
      fetchHistory();
    } catch (e: any) {
      alert('Failed to delete: ' + e.message);
    } finally {
      setDeleting(null);
    }
  };

  const totalPages = data ? Math.ceil(data.total / LIMIT) : 0;

  return (
    <div className="container" style={{ padding: '2.5rem 1.5rem', maxWidth: '1000px', margin: '0 auto' }}>
      {/* Header */}
      <div className="animate-fade-in" style={{ marginBottom: '2rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px', marginBottom: '0.5rem' }}>
          <div style={{
            width: 42, height: 42, background: 'linear-gradient(135deg,#3b82f6,#8b5cf6)',
            borderRadius: '11px', display: 'flex', alignItems: 'center', justifyContent: 'center',
          }}>
            <History size={22} color="white" />
          </div>
          <div>
            <h1 className="section-title" style={{ marginBottom: 0 }}>Analysis History</h1>
            <p className="section-subtitle">Past predictions stored in local SQLite database</p>
          </div>
        </div>
      </div>

      {/* Controls */}
      <div className="glass-card animate-fade-in delay-1" style={{ padding: '1.25rem', marginBottom: '1.5rem', display: 'flex', gap: '1rem', alignItems: 'center', flexWrap: 'wrap' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flex: 1, minWidth: '160px' }}>
          <Filter size={16} style={{ color: 'var(--text-muted)' }} />
          <select
            value={classFilter}
            onChange={e => { setClassFilter(e.target.value); setPage(0); }}
            id="class-filter-select"
            style={{
              background: '#f8fafc', border: '1px solid #e2e8f0',
              borderRadius: '8px', color: '#0f172a', padding: '6px 10px', fontSize: '0.875rem',
              cursor: 'pointer', outline: 'none', flex: 1,
            }}
          >
            <option value="" style={{ background: '#fff' }}>All Classes</option>
            {Object.entries(CLASS_LABELS).map(([code, label]) => (
              <option key={code} value={code} style={{ background: '#fff' }}>{label} - {code}</option>
            ))}
          </select>
        </div>

        <button className="btn-secondary" onClick={fetchHistory} style={{ padding: '7px 14px', fontSize: '0.85rem' }}>
          <RefreshCw size={14} />
          Refresh
        </button>

        {data && (
          <span style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
            {data.total} record{data.total !== 1 ? 's' : ''} total
          </span>
        )}
      </div>

      {/* Content */}
      {loading ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
          {[...Array(5)].map((_, i) => (
            <div key={i} className="skeleton" style={{ height: 72, borderRadius: 12 }} />
          ))}
        </div>
      ) : error ? (
        <div className="glass-card animate-fade-in" style={{ padding: '2.5rem', textAlign: 'center' }}>
          <AlertCircle size={36} style={{ color: 'var(--accent-danger)', margin: '0 auto 1rem' }} />
          <p style={{ color: '#0f172a', fontWeight: 600 }}>Failed to load history</p>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.875rem', marginTop: '4px' }}>{error}</p>
          <button className="btn-primary" onClick={fetchHistory} style={{ marginTop: '1.25rem' }}>
            Retry
          </button>
        </div>
      ) : !data?.items.length ? (
        <div className="glass-card animate-fade-in" style={{ padding: '3rem', textAlign: 'center' }}>
          <Search size={40} style={{ color: 'var(--text-muted)', margin: '0 auto 1rem' }} />
          <p style={{ color: '#0f172a', fontWeight: 600, fontSize: '1.05rem' }}>No analysis records found</p>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.875rem', marginTop: '6px' }}>
            {classFilter ? `No records for class "${classFilter}".` : 'Upload an image on the Analyze page to get started.'}
          </p>
        </div>
      ) : (
        <>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
            {data.items.map((item, i) => (
              <HistoryRow
                key={item.analysis_id}
                item={item}
                index={i}
                onDelete={handleDelete}
                onViewReport={handleViewReport}
                deleting={deleting === item.analysis_id}
                loadingReport={loadingReportId === item.analysis_id}
              />
            ))}
          </div>

          {reportModalData && (
            <AnalysisReportModal
              isOpen={!!reportModalData}
              onClose={() => setReportModalData(null)}
              result={reportModalData}
            />
          )}

          {/* Pagination */}
          {totalPages > 1 && (
            <div style={{ display: 'flex', justifyContent: 'center', alignItems: 'center', gap: '1rem', marginTop: '1.5rem' }}>
              <button
                className="btn-secondary"
                onClick={() => setPage(p => p - 1)}
                disabled={page === 0}
                style={{ padding: '7px 14px' }}
              >
                <ChevronLeft size={16} />
                Prev
              </button>
              <span style={{ color: 'var(--text-secondary)', fontSize: '0.875rem' }}>
                Page {page + 1} of {totalPages}
              </span>
              <button
                className="btn-secondary"
                onClick={() => setPage(p => p + 1)}
                disabled={page >= totalPages - 1}
                style={{ padding: '7px 14px' }}
              >
                Next
                <ChevronRight size={16} />
              </button>
            </div>
          )}
        </>
      )}
    </div>
  );
};

interface HistoryRowProps {
  item: HistoryItem;
  index: number;
  onDelete: (id: string) => void;
  onViewReport: (id: string) => void;
  deleting: boolean;
  loadingReport: boolean;
}

const HistoryRow: React.FC<HistoryRowProps> = ({ item, index, onDelete, onViewReport, deleting, loadingReport }) => {
  const color = CLASS_COLORS[item.predicted_class] || '#94a3b8';
  const confidence = Math.round(item.confidence_score * 100);
  const isVerified = item.verification_status === 'verified';

  return (
    <div
      className="glass-card animate-fade-in"
      style={{
        padding: '1rem 1.25rem', animationDelay: `${index * 0.05}s`,
        display: 'flex', alignItems: 'center', gap: '1rem', flexWrap: 'wrap',
      }}
    >
      {/* Color indicator */}
      <div style={{
        width: 4, height: 48, borderRadius: 2, background: color, flexShrink: 0,
      }} />

      {/* Class badge */}
      <div style={{
        minWidth: 56, padding: '4px 10px', borderRadius: '6px', textAlign: 'center',
        background: `${color}18`, border: `1px solid ${color}33`,
      }}>
        <span style={{ fontSize: '0.75rem', fontWeight: 700, color, textTransform: 'uppercase' }}>
          {item.predicted_class}
        </span>
      </div>

      {/* Name, date & doctor verification status */}
      <div style={{ flex: 1, minWidth: '200px' }}>
        <p style={{ fontSize: '0.875rem', fontWeight: 600, color: '#0f172a', lineHeight: 1.3 }}>
          {item.predicted_class_name}
        </p>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginTop: '4px', flexWrap: 'wrap' }}>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '4px', fontSize: '0.75rem', color: 'var(--text-muted)' }}>
            <Clock size={12} />
            {new Date(item.timestamp).toLocaleString()}
          </span>
          <span style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '4px',
            padding: '2px 8px',
            borderRadius: '9999px',
            fontSize: '0.72rem',
            fontWeight: 700,
            background: isVerified ? '#d1fae5' : '#dbeafe',
            color: isVerified ? '#065f46' : '#1e40af',
          }}>
            {isVerified ? <CheckCircle2 size={11} /> : <Stethoscope size={11} />}
            {isVerified
              ? `Verified by ${item.verified_by_doctor_name || 'Doctor'}`
              : `Reported to ${item.assigned_doctor_name || 'Doctor'} (Pending)`}
          </span>
        </div>
        {isVerified && item.doctor_verdict && (
          <p style={{ fontSize: '0.76rem', color: '#065f46', marginTop: '4px', fontWeight: 500 }}>
            Verdict: {item.doctor_verdict}{item.doctor_notes ? ` — "${item.doctor_notes}"` : ''}
          </p>
        )}
      </div>

      {/* Confidence */}
      <div style={{ minWidth: '80px', textAlign: 'center' }}>
        <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Confidence</span>
        <p style={{ fontWeight: 700, fontSize: '1rem', color }}>
          {confidence}%
        </p>
      </div>

      {/* Quality */}
      <div style={{ minWidth: '80px', textAlign: 'center' }}>
        <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Quality</span>
        <p style={{ fontWeight: 600, fontSize: '0.85rem', color: item.quality_status === 'Good' ? '#34d399' : '#fbbf24' }}>
          {item.quality_status}
        </p>
      </div>

      {/* Report Download */}
      <button
        onClick={() => onViewReport(item.analysis_id)}
        disabled={loadingReport}
        style={{
          display: 'inline-flex',
          alignItems: 'center',
          gap: '5px',
          padding: '7px 12px',
          background: '#eff6ff',
          border: '1px solid #bfdbfe',
          borderRadius: '8px',
          color: '#1d4ed8',
          fontSize: '0.78rem',
          fontWeight: 600,
          cursor: 'pointer',
          flexShrink: 0,
        }}
        title="View & Download PDF / JSON / CSV Report"
      >
        <Download size={13} />
        <span>{loadingReport ? 'Loading...' : 'Report'}</span>
      </button>

      {/* Delete */}
      <button
        className="btn-danger"
        onClick={() => onDelete(item.analysis_id)}
        disabled={deleting}
        style={{ padding: '6px 10px', flexShrink: 0 }}
        title="Delete record"
      >
        <Trash2 size={14} />
      </button>
    </div>
  );
};

export default HistoryPage;
