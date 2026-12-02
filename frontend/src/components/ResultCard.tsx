import React, { useState } from 'react';
import {
  CheckCircle2, Activity, Target, Clock,
  ChevronDown, ChevronUp, TrendingUp, Shield, FileText, RotateCcw, Stethoscope
} from 'lucide-react';
import type { AnalysisResult } from '../types';
import AnalysisReportModal from './AnalysisReportModal';

interface ResultCardProps {
  result: AnalysisResult;
  imageUrl: string;
  onReset?: () => void;
}

const RISK_CONFIG: Record<string, { color: string; bg: string; label: string; badge: string }> = {
  mel: { color: '#ef4444', bg: 'rgba(239,68,68,0.08)', label: 'High Risk', badge: 'badge-red' },
  bcc: { color: '#ea580c', bg: 'rgba(251,146,60,0.08)', label: 'Moderate Risk', badge: 'badge-yellow' },
  akiec: { color: '#d97706', bg: 'rgba(245,158,11,0.08)', label: 'Moderate Risk', badge: 'badge-yellow' },
  bkl: { color: '#059669', bg: 'rgba(16,185,129,0.08)', label: 'Lower Risk', badge: 'badge-green' },
  df: { color: '#059669', bg: 'rgba(16,185,129,0.08)', label: 'Lower Risk', badge: 'badge-green' },
  nv: { color: '#059669', bg: 'rgba(16,185,129,0.08)', label: 'Lower Risk', badge: 'badge-green' },
  vasc: { color: '#2563eb', bg: 'rgba(59,130,246,0.08)', label: 'Variable', badge: 'badge-blue' },
  pending: { color: '#64748b', bg: 'rgba(148,163,184,0.1)', label: 'Pending', badge: 'badge-blue' },
};

const formatImageSrc = (raw?: string | null): string => {
  if (!raw) return '';
  if (raw.startsWith('data:') || raw.startsWith('blob:') || raw.startsWith('http')) {
    return raw;
  }
  return `data:image/jpeg;base64,${raw}`;
};

const ResultCard: React.FC<ResultCardProps> = ({ result, imageUrl, onReset }) => {
  const [showImageAnalysis, setShowImageAnalysis] = useState(true);
  const [showReportModal, setShowReportModal] = useState(false);

  const risk = RISK_CONFIG[result.predicted_class] || RISK_CONFIG.pending;
  const confidencePct = (result.confidence_score * 100).toFixed(1);
  const confidenceBarPct = Math.min(100, Math.max(0, Math.round(result.confidence_score * 100)));
  const isPending = result.predicted_class === 'pending';

  const qualityStatus = result.image_quality?.quality_status || 'Good';
  const qualityDotColor =
    qualityStatus === 'Good' ? '#10b981' : qualityStatus === 'Poor' ? '#dc2626' : '#f59e0b';

  // Clinical review fallback if an older backend record doesn't include clinical_review
  const isFlagged =
    result.clinical_review?.flagged ??
    ['mel', 'bcc', 'akiec'].includes(result.predicted_class);
  const clinicalReviewTitle = isFlagged
    ? 'Clinical review: flagged'
    : 'Clinical review: not flagged';
  const clinicalReviewSummary =
    result.clinical_review?.summary ||
    (isFlagged
      ? 'A higher-risk pattern or screening trigger fired. Please schedule a clinical evaluation with a qualified dermatologist. This is a screening rule, not a diagnosis.'
      : 'None of our screening triggers fired. If the spot changes, bleeds, itches or worries you, please see a doctor anyway. This is a screening rule, not a diagnosis.');

  const secondaryPossibilities = (result.top_predictions || []).slice(1, 3);

  const lesionLookedAtSrc = formatImageSrc(
    result.explainability?.lesion_overlay_base64 ||
      result.explainability?.overlay_base64 ||
      imageUrl
  );
  const preprocessedSrc = formatImageSrc(
    result.explainability?.preprocessed_base64 || imageUrl
  );
  const lesionMaskSrc = formatImageSrc(result.explainability?.lesion_mask_base64);
  const gradcamOverlaySrc = formatImageSrc(result.explainability?.overlay_base64);

  // Normalize brightness (backend returns 0..255 luminance)
  const rawBrightness = result.image_quality?.brightness_score ?? 0;
  const normalizedBrightness =
    rawBrightness > 1 ? Math.min(1, rawBrightness / 255) : rawBrightness;

  return (
    <div className="glass-card-elevated" style={{ padding: '1.75rem' }}>
      {/* Header + Photo Quality Indicator */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: '10px',
          marginBottom: '1.25rem',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <div
            style={{
              width: 40,
              height: 40,
              borderRadius: '10px',
              background: risk.bg,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
            }}
          >
            <Activity size={20} style={{ color: risk.color }} />
          </div>
          <div>
            <h2
              style={{
                fontFamily: 'var(--font-display)',
                fontSize: '1.15rem',
                fontWeight: 700,
                color: '#0f172a',
              }}
            >
              Analysis Results
            </h2>
            <p style={{ fontSize: '0.76rem', color: '#64748b' }}>
              ID: {result.analysis_id.slice(0, 8)}… ·{' '}
              {new Date(result.timestamp).toLocaleString()}
            </p>
          </div>
        </div>

        {/* Photo Quality Tag */}
        <div
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '6px',
            fontSize: '0.8rem',
            fontWeight: 600,
            color: '#475569',
            background: '#f8fafc',
            border: '1px solid #e2e8f0',
            padding: '5px 11px',
            borderRadius: '9999px',
          }}
        >
          <span
            style={{
              width: 8,
              height: 8,
              borderRadius: '50%',
              background: qualityDotColor,
              display: 'inline-block',
            }}
          />
          <span>Photo quality: {qualityStatus.toLowerCase()}</span>
        </div>
      </div>

      {/* Primary Prediction */}
      <div
        style={{
          background: risk.bg,
          border: `1px solid ${risk.color}33`,
          borderRadius: '12px',
          padding: '1.1rem 1.25rem',
          marginBottom: '1rem',
        }}
      >
        {isPending ? (
          <div style={{ textAlign: 'center' }}>
            <p style={{ color: '#64748b', fontWeight: 600, fontSize: '1rem' }}>
              ⏳ Model checkpoint not found
            </p>
            <p style={{ color: '#94a3b8', fontSize: '0.85rem', marginTop: '4px' }}>
              Train the model or provide a checkpoint to enable classification.
            </p>
          </div>
        ) : (
          <>
            <div
              style={{
                display: 'flex',
                alignItems: 'flex-start',
                justifyContent: 'space-between',
                gap: '8px',
                marginBottom: '0.65rem',
              }}
            >
              <div>
                <span
                  style={{
                    fontSize: '0.72rem',
                    color: '#64748b',
                    textTransform: 'uppercase',
                    letterSpacing: '0.06em',
                  }}
                >
                  Predicted Diagnosis
                </span>
                <h3
                  style={{
                    fontFamily: 'var(--font-display)',
                    fontWeight: 700,
                    fontSize: '1.08rem',
                    color: '#0f172a',
                    marginTop: '2px',
                  }}
                >
                  {result.predicted_class_name}
                </h3>
              </div>
              <span className={`badge ${risk.badge}`}>{risk.label}</span>
            </div>

            {/* Confidence Bar */}
            <div>
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  marginBottom: '5px',
                }}
              >
                <span style={{ fontSize: '0.8rem', color: '#334155' }}>
                  Confidence
                </span>
                <span
                  style={{
                    fontSize: '0.88rem',
                    fontWeight: 700,
                    color: risk.color,
                  }}
                >
                  {confidencePct}%
                </span>
              </div>
              <div className="progress-bar">
                <div
                  className="progress-bar-fill"
                  style={{
                    width: `${confidenceBarPct}%`,
                    background: `linear-gradient(90deg, ${risk.color}99, ${risk.color})`,
                  }}
                />
              </div>
            </div>
          </>
        )}
      </div>

      {/* Clinical Review Screening Box */}
      {!isPending && (
        <div
          style={{
            background: isFlagged ? '#fffbeb' : '#f0fdf4',
            border: `1px solid ${isFlagged ? '#fcd34d' : '#86efac'}`,
            borderRadius: '12px',
            padding: '0.95rem 1.15rem',
            marginBottom: '0.85rem',
          }}
        >
          <p
            style={{
              fontFamily: 'var(--font-display)',
              fontWeight: 700,
              fontSize: '0.95rem',
              color: isFlagged ? '#92400e' : '#14532d',
              marginBottom: '3px',
            }}
          >
            {clinicalReviewTitle}
          </p>
          <p
            style={{
              fontSize: '0.78rem',
              color: isFlagged ? '#78350f' : '#166534',
              lineHeight: 1.45,
            }}
          >
            {clinicalReviewSummary}
          </p>
        </div>
      )}

      {/* Doctor Referral & Verification Status */}
      {!isPending && result.doctor_verification && (
        <div
          style={{
            background: result.doctor_verification.verification_status === 'verified' ? '#ecfdf5' : '#eff6ff',
            border: `1px solid ${result.doctor_verification.verification_status === 'verified' ? '#6ee7b7' : '#bfdbfe'}`,
            borderRadius: '12px',
            padding: '0.85rem 1.1rem',
            marginBottom: '0.95rem',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '6px' }}>
            <span
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '6px',
                fontSize: '0.84rem',
                fontWeight: 700,
                color: result.doctor_verification.verification_status === 'verified' ? '#065f46' : '#1e40af',
              }}
            >
              <Stethoscope size={15} />
              {result.doctor_verification.verification_status === 'verified'
                ? `Doctor Verified by ${result.doctor_verification.verified_by_doctor_name || 'Dermatologist'}`
                : `Reported to ${result.doctor_verification.assigned_doctor_name || 'Dermatology Queue'}`}
            </span>
            <span
              style={{
                fontSize: '0.72rem',
                fontWeight: 700,
                padding: '2px 8px',
                borderRadius: '9999px',
                background: result.doctor_verification.verification_status === 'verified' ? '#d1fae5' : '#dbeafe',
                color: result.doctor_verification.verification_status === 'verified' ? '#047857' : '#1d4ed8',
              }}
            >
              {result.doctor_verification.verification_status === 'verified' ? 'Verified' : 'Pending Verification'}
            </span>
          </div>
          {result.doctor_verification.verification_status === 'verified' ? (
            <div style={{ marginTop: '6px', fontSize: '0.8rem', color: '#065f46', lineHeight: 1.45 }}>
              <div><strong>Doctor Verdict:</strong> {result.doctor_verification.doctor_verdict}</div>
              {result.doctor_verification.doctor_notes && (
                <div><strong>Notes:</strong> {result.doctor_verification.doctor_notes}</div>
              )}
            </div>
          ) : (
            <p style={{ marginTop: '4px', fontSize: '0.78rem', color: '#1e40af', lineHeight: 1.4 }}>
              This scan has been automatically sent to the doctor portal. Once verified by the dermatologist, the signed clinical verdict will appear in your report.
            </p>
          )}
        </div>
      )}

      {/* "Also possible" Differential Lines */}
      {!isPending && secondaryPossibilities.length > 0 && (
        <div style={{ marginBottom: '1.15rem', paddingLeft: '2px' }}>
          {secondaryPossibilities.map((pred) => (
            <p
              key={pred.class_code}
              style={{
                fontSize: '0.82rem',
                color: '#475569',
                lineHeight: 1.5,
              }}
            >
              Also possible: <strong style={{ color: '#334155', fontWeight: 600 }}>{pred.class_name.split('(')[0].trim()}</strong> ({Math.round(pred.percentage)}%)
            </p>
          ))}
        </div>
      )}

      {/* 2-Panel Comparison: "Your photo" vs "Area our system looked at" */}
      {!isPending && (
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: '1fr 1fr',
            gap: '0.875rem',
            marginBottom: '1rem',
          }}
        >
          <div>
            <p
              style={{
                fontSize: '0.8rem',
                fontWeight: 600,
                color: '#334155',
                marginBottom: '6px',
              }}
            >
              Your photo
            </p>
            <div
              style={{
                borderRadius: '12px',
                overflow: 'hidden',
                border: '1px solid #e2e8f0',
                background: '#f8fafc',
                aspectRatio: '4 / 3',
              }}
            >
              <img
                src={imageUrl}
                alt="Your uploaded skin photo"
                style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }}
              />
            </div>
          </div>

          <div>
            <p
              style={{
                fontSize: '0.8rem',
                fontWeight: 600,
                color: '#334155',
                marginBottom: '6px',
              }}
            >
              Area our system looked at
            </p>
            <div
              style={{
                borderRadius: '12px',
                overflow: 'hidden',
                border: '1px solid #c7d2fe',
                background: '#f8fafc',
                aspectRatio: '4 / 3',
              }}
            >
              <img
                src={lesionLookedAtSrc}
                alt="Segmented lesion contour and region of interest"
                style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }}
              />
            </div>
          </div>
        </div>
      )}

      {/* Expandable 4-Panel Image Analysis Pipeline */}
      {!isPending && (
        <div style={{ marginBottom: '1.25rem' }}>
          <button
            type="button"
            onClick={() => setShowImageAnalysis(!showImageAnalysis)}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '6px',
              background: '#ffffff',
              border: '1px solid #cbd5e1',
              borderRadius: '10px',
              padding: '6px 12px',
              cursor: 'pointer',
              color: '#334155',
              fontSize: '0.78rem',
              fontWeight: 600,
              marginBottom: showImageAnalysis ? '0.85rem' : 0,
            }}
          >
            <span>{showImageAnalysis ? 'Hide image analysis' : 'Show image analysis'}</span>
            {showImageAnalysis ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
          </button>

          {showImageAnalysis && (
            <div className="animate-fade-in">
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(4, 1fr)',
                  gap: '0.65rem',
                  marginBottom: '0.65rem',
                }}
              >
                {/* 1. Original */}
                <div>
                  <p style={{ fontSize: '0.72rem', color: '#475569', fontWeight: 600, marginBottom: '4px' }}>
                    Original
                  </p>
                  <div
                    style={{
                      borderRadius: '8px',
                      overflow: 'hidden',
                      border: '1px solid #e2e8f0',
                      aspectRatio: '1 / 1',
                      background: '#000',
                    }}
                  >
                    <img
                      src={imageUrl}
                      alt="Original"
                      style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }}
                    />
                  </div>
                </div>

                {/* 2. Preprocessed */}
                <div>
                  <p style={{ fontSize: '0.72rem', color: '#475569', fontWeight: 600, marginBottom: '4px' }}>
                    Preprocessed
                  </p>
                  <div
                    style={{
                      borderRadius: '8px',
                      overflow: 'hidden',
                      border: '1px solid #e2e8f0',
                      aspectRatio: '1 / 1',
                      background: '#000',
                    }}
                  >
                    <img
                      src={preprocessedSrc}
                      alt="Preprocessed 224x224 input"
                      style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }}
                    />
                  </div>
                </div>

                {/* 3. Lesion mask */}
                <div>
                  <p style={{ fontSize: '0.72rem', color: '#475569', fontWeight: 600, marginBottom: '4px' }}>
                    Lesion mask
                  </p>
                  <div
                    style={{
                      borderRadius: '8px',
                      overflow: 'hidden',
                      border: '1px solid #e2e8f0',
                      aspectRatio: '1 / 1',
                      background: '#000',
                    }}
                  >
                    {lesionMaskSrc ? (
                      <img
                        src={lesionMaskSrc}
                        alt="Binary lesion segmentation mask"
                        style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }}
                      />
                    ) : (
                      <div
                        style={{
                          width: '100%',
                          height: '100%',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                          color: '#64748b',
                          fontSize: '0.68rem',
                        }}
                      >
                        N/A
                      </div>
                    )}
                  </div>
                </div>

                {/* 4. Grad-CAM */}
                <div>
                  <p style={{ fontSize: '0.72rem', color: '#475569', fontWeight: 600, marginBottom: '4px' }}>
                    Grad-CAM
                  </p>
                  <div
                    style={{
                      borderRadius: '8px',
                      overflow: 'hidden',
                      border: '1px solid #e2e8f0',
                      aspectRatio: '1 / 1',
                      background: '#000',
                    }}
                  >
                    {gradcamOverlaySrc ? (
                      <img
                        src={gradcamOverlaySrc}
                        alt="Grad-CAM heatmap overlay"
                        style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }}
                      />
                    ) : (
                      <div
                        style={{
                          width: '100%',
                          height: '100%',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                          color: '#64748b',
                          fontSize: '0.68rem',
                        }}
                      >
                        N/A
                      </div>
                    )}
                  </div>
                </div>
              </div>

              <p style={{ fontSize: '0.72rem', color: '#64748b', lineHeight: 1.45 }}>
                Grad-CAM highlights image regions that influenced the AI prediction. It does not prove clinical correctness.
              </p>
              <p style={{ fontSize: '0.72rem', color: '#94a3b8', marginTop: '2px' }}>
                AI-assisted analysis. Not a standalone medical diagnosis.
              </p>
            </div>
          )}
        </div>
      )}

      {/* Action Buttons Row: Full Report Modal + Start Another Check */}
      {!isPending && (
        <div
          style={{
            display: 'flex',
            gap: '0.75rem',
            flexWrap: 'wrap',
            marginBottom: '1.25rem',
          }}
        >
          <button
            type="button"
            onClick={() => setShowReportModal(true)}
            style={{
              flex: 1,
              minWidth: '210px',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              gap: '8px',
              padding: '11px 16px',
              background: 'linear-gradient(135deg, #0284c7 0%, #2563eb 100%)',
              color: '#ffffff',
              border: 'none',
              borderRadius: '11px',
              fontSize: '0.86rem',
              fontWeight: 700,
              cursor: 'pointer',
              boxShadow: '0 4px 14px rgba(2, 132, 199, 0.25)',
            }}
          >
            <FileText size={16} />
            <span>View Full Analysis Report (PDF / JSON / CSV)</span>
          </button>

          {onReset && (
            <button
              type="button"
              onClick={onReset}
              className="btn-secondary"
              style={{
                padding: '11px 16px',
                borderRadius: '11px',
                fontSize: '0.84rem',
                fontWeight: 600,
              }}
            >
              <RotateCcw size={14} />
              <span>Start another check</span>
            </button>
          )}
        </div>
      )}

      {/* Stats Row */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '0.75rem', marginBottom: '1.25rem' }}>
        {[
          { icon: Clock, label: 'Inference', value: `${result.inference_time_ms.toFixed(0)} ms`, color: '#0284c7' },
          { icon: Shield, label: 'Quality', value: qualityStatus, color: qualityStatus === 'Good' ? '#059669' : '#d97706' },
          { icon: Target, label: 'Model', value: result.model_version.split('-')[0] || 'DL Model', color: '#4f46e5' },
        ].map(({ icon: Icon, label, value, color }) => (
          <div
            key={label}
            style={{
              padding: '0.8rem',
              background: '#f8fafc',
              borderRadius: '10px',
              border: '1px solid #e2e8f0',
              textAlign: 'center',
            }}
          >
            <Icon size={15} style={{ color, margin: '0 auto 4px' }} />
            <p style={{ fontSize: '0.68rem', color: '#64748b', marginBottom: '2px', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              {label}
            </p>
            <p style={{ fontSize: '0.84rem', fontWeight: 600, color: '#0f172a' }}>{value}</p>
          </div>
        ))}
      </div>

      {/* Top 3 Predictions */}
      {result.top_predictions.length > 0 && (
        <div style={{ marginBottom: '1.25rem' }}>
          <p
            style={{
              fontSize: '0.76rem',
              color: '#64748b',
              textTransform: 'uppercase',
              letterSpacing: '0.06em',
              marginBottom: '0.65rem',
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
            }}
          >
            <TrendingUp size={12} />
            Top Predictions
          </p>
          {result.top_predictions.map((pred, i) => {
            const predRisk = RISK_CONFIG[pred.class_code] || RISK_CONFIG.pending;
            return (
              <div
                key={pred.class_code}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '10px',
                  padding: '7px 0',
                  borderBottom: i < 2 ? '1px solid #f1f5f9' : 'none',
                }}
              >
                <span
                  style={{
                    width: 20,
                    height: 20,
                    borderRadius: '50%',
                    fontSize: '0.7rem',
                    fontWeight: 700,
                    background: i === 0 ? 'linear-gradient(135deg,#2563eb,#0284c7)' : '#e2e8f0',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    color: i === 0 ? 'white' : '#64748b',
                    flexShrink: 0,
                  }}
                >
                  {i + 1}
                </span>
                <div style={{ flex: 1 }}>
                  <p style={{ fontSize: '0.82rem', color: '#0f172a', fontWeight: 500 }}>
                    {pred.class_name}
                  </p>
                  <div style={{ height: 4, background: '#e2e8f0', borderRadius: '2px', marginTop: '4px', overflow: 'hidden' }}>
                    <div
                      style={{
                        height: '100%',
                        width: `${pred.percentage}%`,
                        background: predRisk.color,
                        borderRadius: '2px',
                        transition: 'width 0.5s ease',
                      }}
                    />
                  </div>
                </div>
                <span style={{ fontSize: '0.82rem', fontWeight: 600, color: predRisk.color, minWidth: '46px', textAlign: 'right' }}>
                  {pred.percentage.toFixed(1)}%
                </span>
              </div>
            );
          })}
        </div>
      )}

      {/* Image Quality Assessment */}
      {result.image_quality && (
        <div
          style={{
            padding: '0.875rem',
            background: '#f8fafc',
            borderRadius: '10px',
            border: '1px solid #e2e8f0',
            marginBottom: '1rem',
          }}
        >
          <p style={{ fontSize: '0.76rem', color: '#64748b', textTransform: 'uppercase', letterSpacing: '0.06em', marginBottom: '0.7rem' }}>
            Image Quality Assessment
          </p>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.5rem 0.85rem' }}>
            {[
              { label: 'Sharpness', value: result.image_quality.sharpness_score ?? 0 },
              { label: 'Brightness', value: normalizedBrightness },
              { label: 'Contrast', value: result.image_quality.contrast_score ?? 0 },
              { label: 'Color Diversity', value: result.image_quality.color_diversity_score ?? 0 },
            ].map(({ label, value }) => {
              const pct = Math.min(100, Math.max(0, Math.round(value * 100)));
              return (
                <div key={label}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '3px' }}>
                    <span style={{ fontSize: '0.75rem', color: '#64748b' }}>{label}</span>
                    <span style={{ fontSize: '0.75rem', color: '#334155', fontWeight: 600 }}>{pct}%</span>
                  </div>
                  <div className="progress-bar" style={{ height: 5 }}>
                    <div className="progress-bar-fill" style={{ width: `${pct}%` }} />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Quality Messages */}
      {result.image_quality?.quality_messages?.length > 0 && (
        <div>
          {result.image_quality.quality_messages.map((msg, i) => (
            <div
              key={i}
              style={{
                display: 'flex',
                gap: '8px',
                alignItems: 'flex-start',
                padding: '6px 0',
                borderBottom: i < result.image_quality.quality_messages.length - 1 ? '1px solid #f1f5f9' : 'none',
              }}
            >
              <CheckCircle2 size={13} style={{ color: '#059669', flexShrink: 0, marginTop: '2px' }} />
              <span style={{ fontSize: '0.78rem', color: '#334155' }}>{msg}</span>
            </div>
          ))}
        </div>
      )}

      {/* Analysis Report Modal */}
      <AnalysisReportModal
        isOpen={showReportModal}
        onClose={() => setShowReportModal(false)}
        result={result}
        imageUrl={imageUrl}
      />
    </div>
  );
};

export default ResultCard;
