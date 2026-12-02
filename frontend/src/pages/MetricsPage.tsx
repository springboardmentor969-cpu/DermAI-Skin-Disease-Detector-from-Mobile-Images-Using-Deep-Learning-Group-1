import React, { useState, useEffect } from 'react';
import {
  BarChart3, Activity, CheckCircle, XCircle, Cpu,
  RefreshCw, AlertCircle, TrendingUp, Award
} from 'lucide-react';
import {
  RadarChart, PolarGrid, PolarAngleAxis, Radar,
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis,
  CartesianGrid, Tooltip, Legend, Cell
} from 'recharts';
import { api } from '../services/api';
import type { EvaluationMetrics, ModelStatus } from '../types';

const CLASS_COLORS: Record<string, string> = {
  akiec: '#fbbf24', bcc: '#fb923c', bkl: '#34d399',
  df: '#60a5fa', mel: '#f87171', nv: '#a78bfa', vasc: '#22d3ee',
};

const MetricsPage: React.FC = () => {
  const [metrics, setMetrics] = useState<EvaluationMetrics | null>(null);
  const [modelStatus, setModelStatus] = useState<ModelStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const fetchAll = async () => {
    setLoading(true);
    setError(null);
    try {
      const [m, ms] = await Promise.all([api.getEvaluationMetrics(), api.getModelStatus()]);
      setMetrics(m);
      setModelStatus(ms);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { fetchAll(); }, []);

  return (
    <div className="container" style={{ padding: '2.5rem 1.5rem', maxWidth: '1100px', margin: '0 auto' }}>
      {/* Header */}
      <div className="animate-fade-in" style={{ marginBottom: '2rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '1rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
            <div style={{
              width: 42, height: 42, background: 'linear-gradient(135deg,#06b6d4,#3b82f6)',
              borderRadius: '11px', display: 'flex', alignItems: 'center', justifyContent: 'center',
            }}>
              <BarChart3 size={22} color="white" />
            </div>
            <div>
              <h1 className="section-title" style={{ marginBottom: 0 }}>Model Metrics</h1>
              <p className="section-subtitle">Performance evaluation on HAM10000 held-out test split</p>
            </div>
          </div>
          <button className="btn-secondary" onClick={fetchAll} style={{ padding: '8px 16px', fontSize: '0.85rem' }}>
            <RefreshCw size={14} />
            Refresh
          </button>
        </div>
      </div>

      {/* Model Status Card */}
      {modelStatus && (
        <div className="glass-card animate-fade-in delay-1" style={{ padding: '1.25rem', marginBottom: '1.5rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', flexWrap: 'wrap' }}>
            <div style={{
              width: 10, height: 10, borderRadius: '50%',
              background: modelStatus.is_loaded ? '#10b981' : '#6b7280',
              boxShadow: modelStatus.is_loaded ? '0 0 8px #10b981' : 'none',
              animation: modelStatus.is_loaded ? 'pulse-glow 2s ease-in-out infinite' : 'none',
              flexShrink: 0,
            }} />
            <div style={{ flex: 1 }}>
              <p style={{ fontWeight: 600, color: '#0f172a', fontSize: '0.9rem' }}>
                {modelStatus.is_loaded ? 'Model Loaded & Ready' : 'Model Not Loaded'}
              </p>
              <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>{modelStatus.message}</p>
            </div>
            <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
              <span className="badge badge-blue">{modelStatus.model_name}</span>
              <span className="badge badge-cyan">
                <Cpu size={10} />
                {modelStatus.device?.toUpperCase()}
              </span>
              <span className="badge badge-purple">{modelStatus.num_classes} classes</span>
            </div>
          </div>
        </div>
      )}

      {loading ? (
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
          {[...Array(4)].map((_, i) => <div key={i} className="skeleton" style={{ height: 140, borderRadius: 16 }} />)}
        </div>
      ) : error ? (
        <div className="glass-card" style={{ padding: '2.5rem', textAlign: 'center' }}>
          <AlertCircle size={36} style={{ color: 'var(--accent-danger)', margin: '0 auto 1rem' }} />
          <p style={{ color: '#0f172a', fontWeight: 600 }}>Failed to load metrics</p>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.875rem', marginTop: '4px' }}>{error}</p>
        </div>
      ) : !metrics?.is_available ? (
        <div className="glass-card-elevated animate-fade-in" style={{ padding: '3rem', textAlign: 'center' }}>
          <Award size={44} style={{ color: 'var(--text-muted)', margin: '0 auto 1rem' }} />
          <h3 style={{ color: 'white', fontSize: '1.1rem', fontWeight: 700, marginBottom: '0.5rem' }}>
            No Evaluation Metrics Yet
          </h3>
          <p style={{ color: 'var(--text-secondary)', maxWidth: '440px', margin: '0 auto', fontSize: '0.9rem' }}>
            {metrics?.message || 'Train and evaluate a model first to see performance metrics here.'}
          </p>
          <div className="alert alert-info" style={{ marginTop: '1.5rem', textAlign: 'left' }}>
            <Activity size={16} style={{ flexShrink: 0 }} />
            <div>
              <strong>How to get metrics:</strong> Run the training script from the project root:
              <code style={{ display: 'block', marginTop: '6px', background: 'rgba(0,0,0,0.3)', padding: '8px', borderRadius: '6px', fontSize: '0.8rem' }}>
                python ml/training/train.py --epochs 20 --batch-size 32
              </code>
            </div>
          </div>
        </div>
      ) : (
        <MetricsDisplay metrics={metrics} />
      )}
    </div>
  );
};

const MetricsDisplay: React.FC<{ metrics: EvaluationMetrics }> = ({ metrics }) => {
  const overallCards = [
    { label: 'Overall Accuracy', value: metrics.overall_accuracy, color: '#3b82f6', icon: Activity },
    { label: 'Balanced Accuracy', value: metrics.balanced_accuracy, color: '#06b6d4', icon: TrendingUp },
    { label: 'Macro F1 Score', value: metrics.macro_f1, color: '#8b5cf6', icon: Award },
    { label: 'Weighted F1', value: metrics.weighted_f1, color: '#10b981', icon: CheckCircle },
  ];

  const perClassData = metrics.per_class_metrics
    ? Object.entries(metrics.per_class_metrics).map(([cls, m]) => ({
        class: cls.toUpperCase(),
        Precision: parseFloat((m.precision * 100).toFixed(1)),
        Recall: parseFloat((m.recall * 100).toFixed(1)),
        F1: parseFloat((m.f1 * 100).toFixed(1)),
        fill: CLASS_COLORS[cls] || '#60a5fa',
      }))
    : [];

  const radarData = perClassData.map(d => ({ subject: d.class, F1: d.F1 }));

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      {/* Overall Stats */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '1rem' }}>
        {overallCards.map(({ label, value, color, icon: Icon }, i) => (
          <div key={label} className={`glass-card-elevated animate-fade-in delay-${i + 1}`} style={{ padding: '1.5rem', textAlign: 'center' }}>
            <div style={{
              width: 44, height: 44, borderRadius: '12px', margin: '0 auto 0.75rem',
              background: `${color}18`, display: 'flex', alignItems: 'center', justifyContent: 'center',
            }}>
              <Icon size={22} style={{ color }} />
            </div>
            <p style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.06em', marginBottom: '6px' }}>
              {label}
            </p>
            <p style={{ fontFamily: 'var(--font-display)', fontSize: '2rem', fontWeight: 800, color, lineHeight: 1 }}>
              {value !== undefined ? `${(value * 100).toFixed(1)}%` : '—'}
            </p>
          </div>
        ))}
      </div>

      {/* Per-class bar chart */}
      {perClassData.length > 0 && (
        <div className="glass-card-elevated animate-fade-in" style={{ padding: '1.5rem' }}>
          <h3 style={{ fontFamily: 'var(--font-display)', fontSize: '1rem', fontWeight: 700, color: '#0f172a', marginBottom: '1.25rem' }}>
            Per-Class Performance (%)
          </h3>
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={perClassData} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
              <XAxis dataKey="class" tick={{ fill: '#94a3b8', fontSize: 12 }} axisLine={false} tickLine={false} />
              <YAxis domain={[0, 100]} tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} />
              <Tooltip
                contentStyle={{ background: '#fff', border: '1px solid #bfdbfe', borderRadius: '10px', color: '#0f172a', fontSize: '0.85rem' }}
                cursor={{ fill: 'rgba(255,255,255,0.04)' }}
              />
              <Legend wrapperStyle={{ color: '#94a3b8', fontSize: '0.8rem' }} />
              <Bar dataKey="Precision" fill="#3b82f6" radius={[4, 4, 0, 0]} />
              <Bar dataKey="Recall" fill="#06b6d4" radius={[4, 4, 0, 0]} />
              <Bar dataKey="F1" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Radar Chart */}
      {radarData.length > 0 && (
        <div className="glass-card-elevated animate-fade-in" style={{ padding: '1.5rem' }}>
          <h3 style={{ fontFamily: 'var(--font-display)', fontSize: '1rem', fontWeight: 700, color: '#0f172a', marginBottom: '1.25rem' }}>
            F1-Score Radar (Per Class)
          </h3>
          <ResponsiveContainer width="100%" height={280}>
            <RadarChart data={radarData}>
              <PolarGrid stroke="#e2e8f0" />
              <PolarAngleAxis dataKey="subject" tick={{ fill: '#94a3b8', fontSize: 12 }} />
              <Radar name="F1 Score" dataKey="F1" stroke="#3b82f6" fill="#3b82f6" fillOpacity={0.2} />
              <Tooltip
                contentStyle={{ background: '#fff', border: '1px solid #bfdbfe', borderRadius: '10px', color: '#0f172a', fontSize: '0.85rem' }}
              />
            </RadarChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Per-class table */}
      {metrics.per_class_metrics && (
        <div className="glass-card-elevated animate-fade-in" style={{ padding: '1.5rem', overflowX: 'auto' }}>
          <h3 style={{ fontFamily: 'var(--font-display)', fontSize: '1rem', fontWeight: 700, color: '#0f172a', marginBottom: '1.25rem' }}>
            Detailed Per-Class Metrics
          </h3>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.875rem' }}>
            <thead>
              <tr style={{ borderBottom: '1px solid #e2e8f0' }}>
                {['Class', 'Precision', 'Recall', 'F1-Score', 'Support'].map(h => (
                  <th key={h} style={{ padding: '8px 12px', textAlign: h === 'Class' ? 'left' : 'center', color: 'var(--text-muted)', fontWeight: 600, fontSize: '0.78rem', textTransform: 'uppercase', letterSpacing: '0.06em' }}>
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {Object.entries(metrics.per_class_metrics).map(([cls, m]) => {
                const color = CLASS_COLORS[cls] || '#94a3b8';
                return (
                  <tr key={cls} style={{ borderBottom: '1px solid #f1f5f9', transition: 'background 0.2s' }}>
                    <td style={{ padding: '10px 12px' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                        <div style={{ width: 8, height: 8, borderRadius: '50%', background: color }} />
                        <span style={{ fontWeight: 600, color: '#0f172a' }}>{cls.toUpperCase()}</span>
                      </div>
                    </td>
                    {[m.precision, m.recall, m.f1].map((v, i) => (
                      <td key={i} style={{ padding: '10px 12px', textAlign: 'center' }}>
                        <span style={{ color: v >= 0.8 ? '#34d399' : v >= 0.6 ? '#fbbf24' : '#f87171', fontWeight: 600 }}>
                          {(v * 100).toFixed(1)}%
                        </span>
                      </td>
                    ))}
                    <td style={{ padding: '10px 12px', textAlign: 'center', color: 'var(--text-secondary)' }}>
                      {m.support}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {/* Dataset info */}
      <div className="alert alert-info animate-fade-in">
        <Activity size={16} style={{ flexShrink: 0 }} />
        <span>
          Dataset: <strong>{metrics.evaluation_dataset}</strong> | Architecture: <strong>{metrics.model_architecture}</strong>
        </span>
      </div>
    </div>
  );
};

export default MetricsPage;
