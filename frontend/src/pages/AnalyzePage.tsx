import React, { useState, useRef, useCallback, useEffect } from 'react';
import {
  Upload, Camera, X, Microscope, AlertTriangle,
  CheckCircle, Clock, Zap, Eye, RotateCcw, Stethoscope
} from 'lucide-react';
import { api } from '../services/api';
import { useAuth } from '../context/AuthContext';
import type { AnalysisResult, DoctorInfo } from '../types';
import ResultCard from '../components/ResultCard';

const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/webp'];
const MAX_SIZE_MB = 16;

const AnalyzePage: React.FC = () => {
  const { user, role } = useAuth();
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [doctors, setDoctors] = useState<DoctorInfo[]>([]);
  const [selectedDoctorId, setSelectedDoctorId] = useState<string>('');
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    api.getDoctors()
      .then(res => {
        setDoctors(res.doctors || []);
        if (res.doctors && res.doctors.length > 0) {
          setSelectedDoctorId(res.doctors[0].id);
        }
      })
      .catch(() => {});
  }, []);

  const handleFile = (file: File) => {
    setError(null);
    setResult(null);

    if (!ACCEPTED_TYPES.includes(file.type)) {
      setError('Please upload a JPG, PNG, or WebP image.');
      return;
    }
    if (file.size > MAX_SIZE_MB * 1024 * 1024) {
      setError(`Image must be smaller than ${MAX_SIZE_MB}MB.`);
      return;
    }

    setSelectedFile(file);
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
  };

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  }, []);

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  }, []);

  const handleDragLeave = useCallback(() => setIsDragging(false), []);

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
  };

  const handleReset = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setIsAnalyzing(true);
    setError(null);
    setResult(null);

    const chosenDoctor = doctors.find(d => d.id === selectedDoctorId);

    try {
      const res = await api.analyzeImage(selectedFile, {
        patient_id: role === 'patient' ? user?.id : undefined,
        patient_name: role === 'patient' ? user?.full_name : undefined,
        patient_medical_id: role === 'patient' ? user?.medical_id : undefined,
        assigned_doctor_id: chosenDoctor?.id,
        assigned_doctor_name: chosenDoctor?.name,
        report_to_doctor: true,
      });
      setResult(res);
    } catch (e: any) {
      setError(e.message || 'Analysis failed. Please try again.');
    } finally {
      setIsAnalyzing(false);
    }
  };

  return (
    <div className="container" style={{ padding: '2.5rem 1.5rem' }}>
      {/* Hero Header */}
      <div className="animate-fade-in" style={{ textAlign: 'center', marginBottom: '2.5rem' }}>
        <div style={{ display: 'flex', justifyContent: 'center', marginBottom: '1rem' }}>
          <div style={{
            width: 60, height: 60,
            background: 'linear-gradient(135deg, #2563eb 0%, #0284c7 100%)',
            borderRadius: '16px',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
            boxShadow: '0 8px 24px rgba(37, 99, 235, 0.25)',
            animation: 'float 4s ease-in-out infinite',
          }}>
            <Microscope size={30} color="white" />
          </div>
        </div>
        <h1 style={{
          fontFamily: 'var(--font-display)', fontSize: '2.1rem', fontWeight: 800,
          lineHeight: 1.25, marginBottom: '0.75rem',
          color: '#1d4ed8',
        }}>
          DermAI: Skin Disease Detector from Mobile Images Using Deep Learning
        </h1>
        <p style={{ color: '#475569', maxWidth: '640px', margin: '0 auto', fontSize: '0.95rem' }}>
          Upload a mobile or clinical skin image for deep transfer learning classification and Grad-CAM interpretability across 7 diagnostic categories.
        </p>
      </div>

      <div style={{
        display: 'grid',
        gridTemplateColumns: result ? '1fr 1fr' : '1fr',
        gap: '2rem',
        maxWidth: result ? '1200px' : '700px',
        margin: '0 auto',
        transition: 'all 0.4s ease',
      }}>
        {/* Upload Panel */}
        <div className="glass-card-elevated animate-fade-in delay-2" style={{ padding: '2rem' }}>
          <h2 style={{
            fontFamily: 'var(--font-display)', fontSize: '1.1rem', fontWeight: 700,
            color: '#0f172a', marginBottom: '1.25rem', display: 'flex', alignItems: 'center', gap: '8px',
          }}>
            <Upload size={18} style={{ color: '#2563eb' }} />
            Upload Image
          </h2>

          {/* Dropzone */}
          {!previewUrl ? (
            <div
              onDrop={handleDrop}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onClick={() => fileInputRef.current?.click()}
              style={{
                border: `2px dashed ${isDragging ? '#2563eb' : '#cbd5e1'}`,
                borderRadius: '16px',
                padding: '3rem 2rem',
                textAlign: 'center',
                cursor: 'pointer',
                background: isDragging ? '#eff6ff' : '#f8fafc',
                transition: 'all 0.3s ease',
              }}
            >
              <div style={{
                width: 56, height: 56,
                background: '#eff6ff',
                borderRadius: '14px',
                display: 'flex', alignItems: 'center', justifyContent: 'center',
                margin: '0 auto 1rem',
              }}>
                <Camera size={26} color="#2563eb" />
              </div>
              <p style={{ color: '#0f172a', fontWeight: 600, marginBottom: '0.5rem' }}>
                Drop your image here
              </p>
              <p style={{ color: '#64748b', fontSize: '0.875rem', marginBottom: '1.25rem' }}>
                or click to browse files
              </p>
              <div style={{ display: 'flex', justifyContent: 'center', gap: '8px', flexWrap: 'wrap' }}>
                <span className="badge badge-blue">JPG</span>
                <span className="badge badge-blue">PNG</span>
                <span className="badge badge-blue">WebP</span>
                <span className="badge badge-cyan">Max 16 MB</span>
              </div>
            </div>
          ) : (
            /* Preview */
            <div style={{ position: 'relative' }}>
              <img
                src={previewUrl}
                alt="Selected skin lesion image"
                style={{
                  width: '100%', maxHeight: '320px', objectFit: 'contain',
                  borderRadius: '12px', background: '#f8fafc',
                  border: '1px solid #e2e8f0',
                }}
              />
              <button
                onClick={handleReset}
                style={{
                  position: 'absolute', top: '10px', right: '10px',
                  background: 'rgba(15, 23, 42, 0.75)', border: 'none',
                  borderRadius: '50%', width: '32px', height: '32px',
                  display: 'flex', alignItems: 'center', justifyContent: 'center',
                  cursor: 'pointer', color: 'white',
                }}
              >
                <X size={16} />
              </button>
              <div style={{
                marginTop: '0.75rem', padding: '0.75rem 1rem',
                background: '#ecfdf5', borderRadius: '8px',
                border: '1px solid #a7f3d0',
                display: 'flex', alignItems: 'center', gap: '8px',
              }}>
                <CheckCircle size={15} color="#059669" />
                <span style={{ fontSize: '0.85rem', color: '#065f46', fontWeight: 500 }}>
                  {selectedFile?.name} ({(selectedFile!.size / 1024).toFixed(0)} KB)
                </span>
              </div>
            </div>
          )}

          <input
            ref={fileInputRef}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            onChange={handleInputChange}
            style={{ display: 'none' }}
            id="image-upload-input"
          />

          {/* Error */}
          {error && (
            <div className="alert alert-danger" style={{ marginTop: '1rem' }}>
              <AlertTriangle size={16} style={{ flexShrink: 0 }} />
              <span>{error}</span>
            </div>
          )}

          {/* Doctor Reporting Selection */}
          {doctors.length > 0 && (
            <div
              style={{
                marginTop: '1rem',
                padding: '0.85rem 1rem',
                background: '#eff6ff',
                border: '1px solid #bfdbfe',
                borderRadius: '10px',
              }}
            >
              <label
                htmlFor="doctor-assign-select"
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '6px',
                  fontSize: '0.78rem',
                  fontWeight: 700,
                  color: '#1e40af',
                  marginBottom: '6px',
                }}
              >
                <Stethoscope size={14} />
                <span>Report Scan to Dermatologist for Verification</span>
              </label>
              <select
                id="doctor-assign-select"
                value={selectedDoctorId}
                onChange={e => setSelectedDoctorId(e.target.value)}
                style={{
                  width: '100%',
                  padding: '7px 10px',
                  background: '#ffffff',
                  border: '1px solid #93c5fd',
                  borderRadius: '8px',
                  color: '#0f172a',
                  fontSize: '0.82rem',
                  outline: 'none',
                }}
              >
                {doctors.map(doc => (
                  <option key={doc.id} value={doc.id}>
                    {doc.name} — {doc.specialization}
                  </option>
                ))}
              </select>
            </div>
          )}

          {/* Action Buttons */}
          <div style={{ marginTop: '1.5rem', display: 'flex', gap: '0.75rem' }}>
            <button
              id="analyze-btn"
              className="btn-primary"
              onClick={handleAnalyze}
              disabled={!selectedFile || isAnalyzing}
              style={{ flex: 1 }}
            >
              {isAnalyzing ? (
                <>
                  <div className="animate-spin" style={{ width: 16, height: 16, border: '2px solid white', borderTopColor: 'transparent', borderRadius: '50%' }} />
                  Analyzing...
                </>
              ) : (
                <>
                  <Zap size={16} />
                  Run Analysis
                </>
              )}
            </button>
            {selectedFile && (
              <button className="btn-secondary" onClick={handleReset}>
                <RotateCcw size={15} />
                Reset
              </button>
            )}
          </div>

          {/* Tips */}
          {!previewUrl && (
            <div style={{ marginTop: '1.5rem' }}>
              <p style={{ color: '#64748b', fontSize: '0.78rem', marginBottom: '0.75rem', textTransform: 'uppercase', letterSpacing: '0.06em' }}>
                Tips for best results
              </p>
              {[
                'Use a clear, well-focused dermoscopic or clinical image',
                'Ensure good lighting with minimal shadows',
                'Center the lesion in the frame',
                'Minimum recommended resolution: 200 × 200 px',
              ].map((tip, i) => (
                <div key={i} style={{ display: 'flex', gap: '8px', marginBottom: '6px' }}>
                  <Eye size={13} style={{ color: '#2563eb', flexShrink: 0, marginTop: '2px' }} />
                  <span style={{ fontSize: '0.8rem', color: '#475569' }}>{tip}</span>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Results Panel */}
        {(isAnalyzing || result) && (
          <div className="animate-fade-in">
            {isAnalyzing ? (
              <div className="glass-card-elevated" style={{ padding: '2rem', textAlign: 'center', minHeight: '300px', display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: '1rem' }}>
                <div style={{
                  width: 72, height: 72, border: '3px solid rgba(37,99,235,0.15)',
                  borderTopColor: '#2563eb', borderRadius: '50%',
                  animation: 'spin 1s linear infinite',
                }} />
                <div>
                  <p style={{ fontWeight: 600, fontSize: '1rem', color: '#0f172a' }}>Running AI Analysis...</p>
                  <p style={{ color: '#475569', fontSize: '0.875rem', marginTop: '4px' }}>
                    Quality check → Feature extraction → Classification
                  </p>
                </div>
                <div style={{ display: 'flex', gap: '8px', marginTop: '0.5rem' }}>
                  <Clock size={14} style={{ color: '#94a3b8' }} />
                  <span style={{ fontSize: '0.8rem', color: '#64748b' }}>This may take a few seconds on CPU</span>
                </div>
              </div>
            ) : result ? (
              <ResultCard result={result} imageUrl={previewUrl!} onReset={handleReset} />
            ) : null}
          </div>
        )}
      </div>

      <style>{`
        @media (max-width: 768px) {
          .analyze-grid { grid-template-columns: 1fr !important; }
        }
      `}</style>
    </div>
  );
};

export default AnalyzePage;
