import React from 'react';
import {
  FlaskConical, Brain, Database, Layers,
  Github, BookOpen, Shield, Microscope,
  Cpu, FileCode, Star
} from 'lucide-react';

const HAM10000_CLASSES = [
  { code: 'nv', name: 'Melanocytic nevi', risk: 'Low', color: '#34d399' },
  { code: 'mel', name: 'Melanoma', risk: 'High', color: '#f87171' },
  { code: 'bkl', name: 'Benign keratosis-like lesions', risk: 'Low', color: '#34d399' },
  { code: 'bcc', name: 'Basal cell carcinoma', risk: 'Moderate', color: '#fb923c' },
  { code: 'akiec', name: 'Actinic keratoses / Bowen\'s disease', risk: 'Moderate', color: '#fbbf24' },
  { code: 'vasc', name: 'Vascular lesions', risk: 'Variable', color: '#60a5fa' },
  { code: 'df', name: 'Dermatofibroma', risk: 'Low', color: '#34d399' },
];

const techStack = [
  { icon: Brain, label: 'Deep Learning', detail: 'PyTorch 2.x + MobileNetV3', color: '#8b5cf6' },
  { icon: Layers, label: 'Transfer Learning', detail: 'ImageNet pre-trained backbone', color: '#3b82f6' },
  { icon: Microscope, label: 'Explainability', detail: 'Grad-CAM visualizations', color: '#06b6d4' },
  { icon: Database, label: 'Dataset', detail: 'HAM10000 (10,015 images)', color: '#10b981' },
  { icon: FileCode, label: 'Backend API', detail: 'FastAPI + SQLAlchemy + SQLite', color: '#f59e0b' },
  { icon: Cpu, label: 'Inference', detail: 'CPU + CUDA compatible', color: '#ec4899' },
];

const AboutPage: React.FC = () => {
  return (
    <div className="container" style={{ padding: '2.5rem 1.5rem', maxWidth: '900px', margin: '0 auto' }}>

      {/* Hero */}
      <div className="animate-fade-in" style={{ textAlign: 'center', marginBottom: '3rem' }}>
        <div style={{
          width: 80, height: 80,
          background: 'linear-gradient(135deg, #3b82f6, #8b5cf6)',
          borderRadius: '20px',
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          margin: '0 auto 1.5rem',
          boxShadow: '0 12px 40px rgba(59,130,246,0.4)',
        }}>
          <FlaskConical size={40} color="white" />
        </div>
        <h1 style={{
          fontFamily: 'var(--font-display)', fontSize: '2.5rem', fontWeight: 800,
          marginBottom: '1rem', lineHeight: 1.2,
        }}>
          About <span className="gradient-text">DermAI</span>
        </h1>
        <p style={{ color: 'var(--text-secondary)', maxWidth: '560px', margin: '0 auto', fontSize: '1rem', lineHeight: 1.7 }}>
          An end-to-end AI-powered dermatology research prototype for skin lesion classification
          using deep learning on the HAM10000 dataset.
        </p>
      </div>

      {/* Project Overview */}
      <div className="glass-card-elevated animate-fade-in delay-2" style={{ padding: '2rem', marginBottom: '1.5rem' }}>
        <h2 style={{ fontFamily: 'var(--font-display)', fontWeight: 700, fontSize: '1.2rem', color: '#0f172a', marginBottom: '1rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
          <BookOpen size={18} style={{ color: 'var(--accent-primary)' }} />
          Project Overview
        </h2>
        <p style={{ color: 'var(--text-secondary)', lineHeight: 1.8, marginBottom: '1rem' }}>
          DermAI uses <strong style={{ color: 'white' }}>MobileNetV3-Large</strong> with transfer learning
          to classify dermoscopic skin lesion images into 7 diagnostic categories from the
          <strong style={{ color: 'white' }}> HAM10000 Human Against Machine dataset</strong>, which
          contains 10,015 labelled dermatoscopic images collected from diverse populations.
        </p>
        <p style={{ color: 'var(--text-secondary)', lineHeight: 1.8 }}>
          The system provides <strong style={{ color: 'white' }}>Grad-CAM explainability heatmaps</strong>
          that highlight image regions influencing model predictions, along with image quality assessment,
          prediction history, and evaluation metrics visualization.
        </p>
      </div>

      {/* Technology Stack */}
      <div className="glass-card-elevated animate-fade-in delay-3" style={{ padding: '2rem', marginBottom: '1.5rem' }}>
        <h2 style={{ fontFamily: 'var(--font-display)', fontWeight: 700, fontSize: '1.2rem', color: '#0f172a', marginBottom: '1.25rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
          <Layers size={18} style={{ color: 'var(--accent-secondary)' }} />
          Technology Stack
        </h2>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '0.875rem' }}>
          {techStack.map(({ icon: Icon, label, detail, color }) => (
            <div key={label} style={{
              display: 'flex', alignItems: 'center', gap: '12px',
              padding: '0.875rem', background: '#f8fafc',
              borderRadius: '10px', border: '1px solid #e2e8f0',
            }}>
              <div style={{
                width: 38, height: 38, borderRadius: '9px',
                background: `${color}15`, display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0,
              }}>
                <Icon size={18} style={{ color }} />
              </div>
              <div>
                <p style={{ fontWeight: 600, color: '#0f172a', fontSize: '0.88rem' }}>{label}</p>
                <p style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: '2px' }}>{detail}</p>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* HAM10000 Classes */}
      <div className="glass-card-elevated animate-fade-in" style={{ padding: '2rem', marginBottom: '1.5rem' }}>
        <h2 style={{ fontFamily: 'var(--font-display)', fontWeight: 700, fontSize: '1.2rem', color: '#0f172a', marginBottom: '1.25rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
          <Microscope size={18} style={{ color: 'var(--accent-tertiary)' }} />
          HAM10000 Diagnostic Classes
        </h2>
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
          {HAM10000_CLASSES.map(({ code, name, risk, color }) => (
            <div key={code} style={{
              display: 'flex', alignItems: 'center', gap: '12px',
              padding: '0.75rem 1rem', background: '#f8fafc',
              borderRadius: '8px', borderLeft: `3px solid ${color}`,
            }}>
              <span style={{
                minWidth: 52, padding: '3px 8px', borderRadius: '5px', fontSize: '0.72rem',
                fontWeight: 700, textAlign: 'center', background: `${color}18`, color, textTransform: 'uppercase',
              }}>
                {code}
              </span>
              <span style={{ flex: 1, fontSize: '0.875rem', color: '#0f172a' }}>{name}</span>
              <span style={{
                fontSize: '0.75rem', fontWeight: 600, color,
                background: `${color}15`, padding: '2px 8px', borderRadius: '4px',
              }}>
                {risk} Risk
              </span>
            </div>
          ))}
        </div>
      </div>

      {/* Pipeline */}
      <div className="glass-card-elevated animate-fade-in" style={{ padding: '2rem', marginBottom: '1.5rem' }}>
        <h2 style={{ fontFamily: 'var(--font-display)', fontWeight: 700, fontSize: '1.2rem', color: '#0f172a', marginBottom: '1.25rem' }}>
          Analysis Pipeline
        </h2>
        {[
          { step: '01', title: 'Image Upload & Validation', detail: 'Format check (JPG/PNG/WebP), size limit, dimension validation' },
          { step: '02', title: 'Quality Assessment', detail: 'Sharpness, brightness, contrast, and color diversity scoring' },
          { step: '03', title: 'Preprocessing', detail: 'Resize to 224×224, normalize with ImageNet mean/std, tensor conversion' },
          { step: '04', title: 'Deep Learning Inference', detail: 'MobileNetV3-Large forward pass, softmax probability distribution' },
          { step: '05', title: 'Grad-CAM Explainability', detail: 'Class-discriminative heatmap overlaid on original image' },
          { step: '06', title: 'Result Storage', detail: 'Analysis record saved to SQLite database for history tracking' },
        ].map(({ step, title, detail }, i) => (
          <div key={step} style={{
            display: 'flex', gap: '1rem', alignItems: 'flex-start',
            paddingBottom: i < 5 ? '1rem' : 0,
            borderBottom: i < 5 ? '1px solid rgba(255,255,255,0.05)' : 'none',
            marginBottom: i < 5 ? '1rem' : 0,
          }}>
            <span style={{
              minWidth: 32, height: 32, borderRadius: '8px', fontSize: '0.72rem', fontWeight: 700,
              background: 'linear-gradient(135deg,#3b82f6,#06b6d4)',
              display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'white', flexShrink: 0,
            }}>
              {step}
            </span>
            <div>
              <p style={{ fontWeight: 600, color: 'white', fontSize: '0.9rem' }}>{title}</p>
              <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: '2px' }}>{detail}</p>
            </div>
          </div>
        ))}
      </div>

      {/* Footer note */}
      <div style={{ textAlign: 'center', padding: '1rem', color: 'var(--text-muted)', fontSize: '0.8rem' }}>
        <Star size={12} style={{ display: 'inline', marginRight: '6px', color: '#fbbf24' }} />
        DermAI — Student Research Project · Built with PyTorch, FastAPI, and React
      </div>
    </div>
  );
};

export default AboutPage;
