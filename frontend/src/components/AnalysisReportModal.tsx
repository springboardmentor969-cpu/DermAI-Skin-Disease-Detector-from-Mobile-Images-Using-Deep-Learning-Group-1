import React from 'react';
import {
  X, CheckCircle2, Download, FileText, AlertCircle, Stethoscope, Clock
} from 'lucide-react';
import type { AnalysisResult } from '../types';

interface AnalysisReportModalProps {
  isOpen: boolean;
  onClose: () => void;
  result: AnalysisResult;
  imageUrl?: string;
}

const formatImageSrc = (raw?: string | null): string => {
  if (!raw) return '';
  if (raw.startsWith('data:') || raw.startsWith('blob:') || raw.startsWith('http')) {
    return raw;
  }
  return `data:image/jpeg;base64,${raw}`;
};

const AnalysisReportModal: React.FC<AnalysisReportModalProps> = ({
  isOpen,
  onClose,
  result,
  imageUrl,
}) => {
  if (!isOpen) return null;

  const topPrediction = result.top_predictions?.[0];
  const classCode = (topPrediction?.class_code || result.predicted_class || 'LESION').toUpperCase();
  const confidenceScore = topPrediction
    ? (topPrediction.percentage).toFixed(2)
    : (result.confidence_score * 100).toFixed(2);

  const originalSrc =
    imageUrl ||
    formatImageSrc(result.original_image_base64 || result.explainability?.preprocessed_base64 || result.explainability?.overlay_base64);
  const overlaySrc = formatImageSrc(result.explainability?.overlay_base64);
  const heatmapSrc = formatImageSrc(result.explainability?.heatmap_base64 || result.explainability?.overlay_base64);

  const docVerification = result.doctor_verification;
  const isVerified = docVerification?.verification_status === 'verified';
  const patientName = result.patient_info?.patient_name;
  const patientMedicalId = result.patient_info?.patient_medical_id;

  // 1. Export JSON
  const handleDownloadJSON = () => {
    const jsonStr = JSON.stringify(result, null, 2);
    const blob = new Blob([jsonStr], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `dermai-analysis-${result.analysis_id.slice(0, 8)}.json`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  // 2. Export CSV
  const handleDownloadCSV = () => {
    const csvCell = (val: unknown) => `"${String(val ?? '').replace(/"/g, '""')}"`;
    const rows = [
      ['Metric', 'Value'],
      ['Analysis ID', result.analysis_id],
      ['Timestamp', result.timestamp],
      ['Patient Name', csvCell(patientName || 'Guest / Outpatient')],
      ['Patient ID', csvCell(patientMedicalId || 'N/A')],
      ['Primary Diagnosis Code', result.predicted_class],
      ['Primary Diagnosis Name', csvCell(result.predicted_class_name)],
      ['Primary Confidence (%)', (result.confidence_score * 100).toFixed(2)],
      ['Inference Time (ms)', result.inference_time_ms],
      ['Model Architecture', result.model_version],
      ['Quality Status', result.image_quality?.quality_status || 'N/A'],
      ['Clinical Screening Review', csvCell(result.clinical_review?.status_label || 'N/A')],
      ['Reported to Doctor', docVerification?.reported_to_doctor ? 'Yes' : 'No'],
      ['Assigned Doctor', csvCell(docVerification?.assigned_doctor_name || 'Clinic Triage Queue')],
      ['Doctor Verification Status', isVerified ? 'Verified' : 'Pending Doctor Verification'],
      ['Verified By Doctor', csvCell(docVerification?.verified_by_doctor_name || 'Pending')],
      ['Doctor License ID', csvCell(docVerification?.verified_by_medical_id || 'N/A')],
      ['Doctor Clinical Verdict', csvCell(docVerification?.doctor_verdict || 'Pending')],
      ['Doctor Notes', csvCell(docVerification?.doctor_notes || 'None')],
      ['Verified At', csvCell(docVerification?.verified_at || 'Pending')],
      [],
      ['Top Predictions', 'Probability (%)'],
      ...(result.top_predictions || []).map((p) => [
        csvCell(`${p.class_name} (${p.class_code})`),
        p.percentage.toFixed(2),
      ]),
      [],
      ['All Class Probabilities', 'Probability (%)'],
      ...Object.entries(result.class_probabilities || {}).map(([cls, prob]) => [
        cls,
        (prob * 100).toFixed(2),
      ]),
    ];

    const csvContent = rows.map((r) => r.join(',')).join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `dermai-analysis-${result.analysis_id.slice(0, 8)}.csv`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  // 3. Export PDF via Printable Report
  const handleExportPDF = () => {
    const printWindow = window.open('', '_blank');
    if (!printWindow) {
      alert('Please allow popups to export the PDF report.');
      return;
    }

    const reportHtml = `
      <!DOCTYPE html>
      <html>
        <head>
          <title>DermAI Analysis Report - ${result.analysis_id.slice(0, 8)}</title>
          <style>
            @page { size: A4; margin: 15mm; }
            body {
              font-family: 'Helvetica Neue', Arial, sans-serif;
              color: #0f172a;
              margin: 0;
              padding: 20px;
              line-height: 1.5;
            }
            .header {
              border-bottom: 2px solid #2563eb;
              padding-bottom: 12px;
              margin-bottom: 20px;
              display: flex;
              justify-content: space-between;
              align-items: flex-end;
            }
            .title {
              font-size: 24px;
              font-weight: 800;
              color: #1e3a8a;
              margin: 0;
            }
            .badge {
              display: inline-block;
              background: #ecfdf5;
              color: #059669;
              border: 1px solid #a7f3d0;
              padding: 4px 10px;
              border-radius: 12px;
              font-size: 12px;
              font-weight: 600;
            }
            .meta-grid {
              display: grid;
              grid-template-columns: repeat(4, 1fr);
              gap: 12px;
              margin-bottom: 24px;
              background: #f8fafc;
              padding: 12px;
              border-radius: 8px;
              border: 1px solid #e2e8f0;
            }
            .meta-item p { margin: 0; }
            .meta-label { font-size: 11px; color: #64748b; text-transform: uppercase; font-weight: 600; }
            .meta-val { font-size: 13px; font-weight: 700; color: #0f172a; }
            .images-grid {
              display: grid;
              grid-template-columns: repeat(3, 1fr);
              gap: 16px;
              margin-bottom: 24px;
            }
            .img-card {
              border: 1px solid #e2e8f0;
              border-radius: 10px;
              overflow: hidden;
              background: #ffffff;
            }
            .img-header {
              padding: 8px 10px;
              background: #f1f5f9;
              border-bottom: 1px solid #e2e8f0;
            }
            .img-title { font-size: 12px; font-weight: 700; margin: 0; }
            .img-subtitle { font-size: 10px; color: #64748b; margin: 2px 0 0; }
            .img-container {
              width: 100%;
              height: 200px;
              background: #000;
              display: flex;
              align-items: center;
              justify-content: center;
              position: relative;
            }
            .img-container img {
              width: 100%;
              height: 100%;
              object-fit: cover;
            }
            .pred-overlay-badge {
              position: absolute;
              top: 8px;
              right: 8px;
              background: rgba(15, 23, 42, 0.85);
              color: white;
              padding: 3px 8px;
              border-radius: 8px;
              font-size: 11px;
              font-weight: 700;
            }
            .pred-table {
              width: 100%;
              border-collapse: collapse;
              margin-bottom: 24px;
            }
            .pred-table th {
              background: #f1f5f9;
              text-align: left;
              padding: 8px 10px;
              font-size: 11px;
              border: 1px solid #e2e8f0;
            }
            .pred-table td {
              padding: 8px 10px;
              font-size: 12px;
              border: 1px solid #e2e8f0;
            }
            .disclaimer {
              background: #fffbeb;
              border: 1px solid #fef3c7;
              color: #92400e;
              padding: 12px;
              border-radius: 8px;
              font-size: 11px;
            }
          </style>
        </head>
        <body>
          <div class="header">
            <div>
              <p style="margin: 0; font-size: 11px; font-weight: 700; color: #2563eb; text-transform: uppercase;">DermAI Report</p>
              <h1 class="title">Analysis Report</h1>
            </div>
            <div>
              <span class="badge">✔ Analysis Completed</span>
            </div>
          </div>

          <div class="meta-grid">
            <div class="meta-item">
              <p class="meta-label">Analysis ID</p>
              <p class="meta-val">${result.analysis_id.slice(0, 8)}</p>
            </div>
            <div class="meta-item">
              <p class="meta-label">Patient</p>
              <p class="meta-val">${patientName ? `${patientName}${patientMedicalId ? ` (${patientMedicalId})` : ''}` : 'Outpatient Scan'}</p>
            </div>
            <div class="meta-item">
              <p class="meta-label">Primary AI Finding</p>
              <p class="meta-val">${result.predicted_class_name} (${result.predicted_class}) · ${(result.confidence_score * 100).toFixed(2)}%</p>
            </div>
            <div class="meta-item">
              <p class="meta-label">Date</p>
              <p class="meta-val">${new Date(result.timestamp).toLocaleDateString()}</p>
            </div>
          </div>

          <div class="images-grid">
            <div class="img-card">
              <div class="img-header">
                <p class="img-title">1. Original Image</p>
                <p class="img-subtitle">Uploaded skin lesion photograph</p>
              </div>
              <div class="img-container">
                <img src="${originalSrc}" alt="Original Image" />
              </div>
            </div>

            <div class="img-card">
              <div class="img-header">
                <p class="img-title">2. Grad-CAM Heatmap</p>
                <p class="img-subtitle">Pure jet colormap on black background</p>
              </div>
              <div class="img-container">
                <img src="${heatmapSrc || originalSrc}" alt="Grad-CAM Heatmap" />
              </div>
            </div>

            <div class="img-card">
              <div class="img-header">
                <p class="img-title">3. Grad-CAM Overlay</p>
                <p class="img-subtitle">Heatmap blended on original photo</p>
              </div>
              <div class="img-container">
                <img src="${overlaySrc || originalSrc}" alt="Grad-CAM Overlay" />
                <div class="pred-overlay-badge">${classCode} ${confidenceScore}%</div>
              </div>
            </div>
          </div>

          <h3 style="font-size: 14px; margin-bottom: 8px;">Differential Predictions</h3>
          <table class="pred-table">
            <thead>
              <tr>
                <th>Rank</th>
                <th>Diagnostic Class</th>
                <th>Code</th>
                <th>Probability</th>
              </tr>
            </thead>
            <tbody>
              ${(result.top_predictions || []).map((p, idx) => `
                <tr>
                  <td>${idx + 1}</td>
                  <td><strong>${p.class_name}</strong></td>
                  <td>${p.class_code.toUpperCase()}</td>
                  <td>${p.percentage.toFixed(2)}%</td>
                </tr>
              `).join('')}
            </tbody>
          </table>

          <div class="disclaimer" style="margin-bottom: 12px; background: ${result.clinical_review?.flagged ? '#fffbeb' : '#f0fdf4'}; border-color: ${result.clinical_review?.flagged ? '#fcd34d' : '#86efac'}; color: ${result.clinical_review?.flagged ? '#92400e' : '#166534'};">
            <strong>Automated Clinical Screening: ${result.clinical_review?.status_label || (['mel', 'bcc', 'akiec'].includes(result.predicted_class) ? 'flagged' : 'not flagged')}</strong> — ${result.clinical_review?.summary || 'Screening rule evaluation completed.'}
          </div>

          <div class="disclaimer" style="margin-bottom: 12px; background: ${isVerified ? '#ecfdf5' : '#eff6ff'}; border-color: ${isVerified ? '#6ee7b7' : '#bfdbfe'}; color: ${isVerified ? '#065f46' : '#1e40af'};">
            <strong>Physician Verification Status: ${isVerified ? 'VERIFIED' : 'PENDING REVIEW'}</strong><br />
            ${
              isVerified
                ? `<strong>Reviewed By:</strong> ${docVerification?.verified_by_doctor_name || 'Attending Dermatologist'}${docVerification?.verified_by_medical_id ? ` (${docVerification.verified_by_medical_id})` : ''} on ${docVerification?.verified_at ? new Date(docVerification.verified_at).toLocaleString() : 'N/A'}<br />
                   <strong>Clinical Verdict:</strong> ${docVerification?.doctor_verdict || 'Reviewed'}<br />
                   <strong>Doctor Notes:</strong> ${docVerification?.doctor_notes || 'No additional notes.'}`
                : `Reported to ${docVerification?.assigned_doctor_name || 'dermatology clinical queue'} — awaiting physician verification and sign-off.`
            }
          </div>

          <div class="disclaimer">
            <strong>Medical Notice:</strong> DermAI is an educational & screening decision-support tool, NOT a medical diagnosis. Clinical assessment by a licensed physician or dermatologist is required.
          </div>

          <script>
            window.onload = function() {
              window.print();
            };
          </script>
        </body>
      </html>
    `;

    printWindow.document.open();
    printWindow.document.write(reportHtml);
    printWindow.document.close();
  };

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 9999,
        background: 'rgba(15, 23, 42, 0.65)',
        backdropFilter: 'blur(8px)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: '1.5rem',
        animation: 'fadeIn 0.2s ease-out',
      }}
      onClick={onClose}
    >
      <div
        style={{
          background: '#ffffff',
          borderRadius: '24px',
          width: '100%',
          maxWidth: '920px',
          maxHeight: '92vh',
          boxShadow: '0 25px 60px -15px rgba(0, 0, 0, 0.25)',
          overflowY: 'auto',
          display: 'flex',
          flexDirection: 'column',
          position: 'relative',
        }}
        onClick={(e) => e.stopPropagation()}
      >
        {/* Top Header */}
        <div
          style={{
            padding: '1.75rem 2rem 1.25rem',
            borderBottom: '1px solid #f1f5f9',
            display: 'flex',
            alignItems: 'flex-start',
            justifyContent: 'space-between',
          }}
        >
          <div>
            <p
              style={{
                fontFamily: 'var(--font-display)',
                fontSize: '0.78rem',
                fontWeight: 800,
                color: '#0284c7',
                letterSpacing: '0.08em',
                textTransform: 'uppercase',
                marginBottom: '4px',
              }}
            >
              DERM AI REPORT
            </p>
            <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
              <h2
                style={{
                  fontFamily: 'var(--font-display)',
                  fontSize: '1.65rem',
                  fontWeight: 800,
                  color: '#0f172a',
                  margin: 0,
                }}
              >
                Analysis Report
              </h2>
              <span
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '5px',
                  background: '#ecfdf5',
                  color: '#059669',
                  border: '1px solid #a7f3d0',
                  padding: '4px 10px',
                  borderRadius: '20px',
                  fontSize: '0.78rem',
                  fontWeight: 600,
                }}
              >
                <CheckCircle2 size={13} color="#059669" />
                Analysis Completed
              </span>
            </div>
          </div>

          <button
            onClick={onClose}
            style={{
              background: '#f8fafc',
              border: '1px solid #e2e8f0',
              borderRadius: '50%',
              width: '36px',
              height: '36px',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              cursor: 'pointer',
              color: '#64748b',
              transition: 'all 0.2s ease',
            }}
            title="Close Report"
          >
            <X size={18} />
          </button>
        </div>

        {/* 3-Panel Visual Comparison */}
        <div style={{ padding: '1.75rem 2rem 1.5rem' }}>
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(3, 1fr)',
              gap: '1.25rem',
            }}
          >
            {/* 1. Original Image */}
            <div
              style={{
                background: '#f8fafc',
                border: '1px solid #e2e8f0',
                borderRadius: '16px',
                padding: '12px',
                display: 'flex',
                flexDirection: 'column',
              }}
            >
              <div style={{ marginBottom: '10px' }}>
                <h4
                  style={{
                    fontSize: '0.88rem',
                    fontWeight: 700,
                    color: '#0f172a',
                    margin: '0 0 2px 0',
                  }}
                >
                  1. Original Image
                </h4>
                <p
                  style={{
                    fontSize: '0.74rem',
                    color: '#64748b',
                    margin: 0,
                  }}
                >
                  Uploaded skin lesion photograph
                </p>
              </div>
              <div
                style={{
                  width: '100%',
                  aspectRatio: '1 / 1',
                  borderRadius: '12px',
                  overflow: 'hidden',
                  background: '#000000',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                }}
              >
                <img
                  src={originalSrc}
                  alt="Original skin lesion"
                  style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                />
              </div>
            </div>

            {/* 2. Grad-CAM Heatmap */}
            <div
              style={{
                background: '#f8fafc',
                border: '1px solid #e2e8f0',
                borderRadius: '16px',
                padding: '12px',
                display: 'flex',
                flexDirection: 'column',
              }}
            >
              <div style={{ marginBottom: '10px' }}>
                <h4
                  style={{
                    fontSize: '0.88rem',
                    fontWeight: 700,
                    color: '#0f172a',
                    margin: '0 0 2px 0',
                  }}
                >
                  2. Grad-CAM Heatmap
                </h4>
                <p
                  style={{
                    fontSize: '0.74rem',
                    color: '#64748b',
                    margin: 0,
                  }}
                >
                  Pure jet colormap on black background
                </p>
              </div>
              <div
                style={{
                  width: '100%',
                  aspectRatio: '1 / 1',
                  borderRadius: '12px',
                  overflow: 'hidden',
                  background: '#000000',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                }}
              >
                <img
                  src={heatmapSrc || originalSrc}
                  alt="Pure Grad-CAM Jet Heatmap"
                  style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                />
              </div>
            </div>

            {/* 3. Grad-CAM Overlay */}
            <div
              style={{
                background: '#f8fafc',
                border: '1px solid #e2e8f0',
                borderRadius: '16px',
                padding: '12px',
                display: 'flex',
                flexDirection: 'column',
              }}
            >
              <div style={{ marginBottom: '10px' }}>
                <h4
                  style={{
                    fontSize: '0.88rem',
                    fontWeight: 700,
                    color: '#0f172a',
                    margin: '0 0 2px 0',
                  }}
                >
                  3. Grad-CAM Overlay
                </h4>
                <p
                  style={{
                    fontSize: '0.74rem',
                    color: '#64748b',
                    margin: 0,
                  }}
                >
                  Heatmap blended on original photo
                </p>
              </div>
              <div
                style={{
                  width: '100%',
                  aspectRatio: '1 / 1',
                  borderRadius: '12px',
                  overflow: 'hidden',
                  background: '#000000',
                  position: 'relative',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                }}
              >
                <img
                  src={overlaySrc || originalSrc}
                  alt="Heatmap blended on original lesion"
                  style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                />
                {/* Confidence Pill Badge */}
                <div
                  style={{
                    position: 'absolute',
                    top: '10px',
                    right: '10px',
                    background: 'rgba(15, 23, 42, 0.88)',
                    color: '#ffffff',
                    padding: '4px 9px',
                    borderRadius: '8px',
                    fontSize: '0.75rem',
                    fontWeight: 700,
                    letterSpacing: '0.03em',
                    boxShadow: '0 2px 8px rgba(0,0,0,0.3)',
                    backdropFilter: 'blur(4px)',
                  }}
                >
                  {classCode} {confidenceScore}%
                </div>
              </div>
            </div>
          </div>

          {/* Patient & Doctor Verification Summary */}
          <div
            style={{
              marginTop: '1.25rem',
              padding: '12px 16px',
              borderRadius: '12px',
              background: isVerified ? '#ecfdf5' : '#eff6ff',
              border: `1px solid ${isVerified ? '#a7f3d0' : '#bfdbfe'}`,
              display: 'flex',
              flexDirection: 'column',
              gap: '4px',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '8px' }}>
              <span
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '6px',
                  fontSize: '0.84rem',
                  fontWeight: 700,
                  color: isVerified ? '#065f46' : '#1e40af',
                }}
              >
                {isVerified ? <Stethoscope size={15} color="#059669" /> : <Clock size={15} color="#2563eb" />}
                {isVerified
                  ? `Doctor Verified by ${docVerification?.verified_by_doctor_name || 'Attending Dermatologist'}`
                  : `Reported to ${docVerification?.assigned_doctor_name || 'Dermatology Queue'} · Awaiting Verification`}
              </span>
              {patientName && (
                <span style={{ fontSize: '0.76rem', color: '#475569', fontWeight: 600 }}>
                  Patient: {patientName}{patientMedicalId ? ` (${patientMedicalId})` : ''}
                </span>
              )}
            </div>
            {isVerified ? (
              <div style={{ fontSize: '0.8rem', color: '#065f46', lineHeight: 1.45 }}>
                <div><strong>Verdict:</strong> {docVerification?.doctor_verdict || 'Clinically Verified'}</div>
                {docVerification?.doctor_notes && (
                  <div><strong>Doctor Notes:</strong> {docVerification.doctor_notes}</div>
                )}
              </div>
            ) : (
              <div style={{ fontSize: '0.78rem', color: '#1e40af' }}>
                Once verified by the dermatologist, the signed clinical verdict and notes appear automatically in this report.
              </div>
            )}
          </div>

          {/* Export Actions Section */}
          <div style={{ marginTop: '1.75rem' }}>
            <p
              style={{
                fontSize: '0.72rem',
                fontWeight: 700,
                color: '#64748b',
                textTransform: 'uppercase',
                letterSpacing: '0.07em',
                marginBottom: '10px',
              }}
            >
              AVAILABLE EXPORT FORMATS: PDF · JSON · CSV
            </p>

            <div
              style={{
                display: 'grid',
                gridTemplateColumns: '1.2fr 1fr 1fr',
                gap: '12px',
              }}
            >
              {/* Export PDF */}
              <button
                type="button"
                onClick={handleExportPDF}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  gap: '8px',
                  background: '#0284c7',
                  color: '#ffffff',
                  border: 'none',
                  borderRadius: '12px',
                  padding: '12px 18px',
                  fontSize: '0.88rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                  boxShadow: '0 4px 14px rgba(2, 132, 199, 0.25)',
                  transition: 'all 0.2s ease',
                }}
              >
                <FileText size={16} />
                <span>Export PDF Report</span>
              </button>

              {/* Download JSON */}
              <button
                type="button"
                onClick={handleDownloadJSON}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  gap: '8px',
                  background: '#f8fafc',
                  color: '#334155',
                  border: '1px solid #cbd5e1',
                  borderRadius: '12px',
                  padding: '12px 16px',
                  fontSize: '0.88rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                  transition: 'all 0.2s ease',
                }}
              >
                <Download size={15} />
                <span>Download JSON</span>
              </button>

              {/* Download CSV */}
              <button
                type="button"
                onClick={handleDownloadCSV}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  gap: '8px',
                  background: '#f8fafc',
                  color: '#334155',
                  border: '1px solid #cbd5e1',
                  borderRadius: '12px',
                  padding: '12px 16px',
                  fontSize: '0.88rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                  transition: 'all 0.2s ease',
                }}
              >
                <Download size={15} />
                <span>Download CSV</span>
              </button>
            </div>
          </div>

          {/* Medical Notice Banner */}
          <div
            style={{
              marginTop: '1.5rem',
              background: '#fffbeb',
              border: '1px solid #fef3c7',
              borderRadius: '12px',
              padding: '12px 16px',
              display: 'flex',
              alignItems: 'center',
              gap: '10px',
            }}
          >
            <AlertCircle size={16} color="#d97706" style={{ flexShrink: 0 }} />
            <p
              style={{
                fontSize: '0.78rem',
                color: '#92400e',
                margin: 0,
                lineHeight: 1.45,
              }}
            >
              <strong>Medical Notice:</strong> DermAI is an educational & screening decision-support tool, NOT a medical diagnosis.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};

export default AnalysisReportModal;
