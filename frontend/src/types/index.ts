// TypeScript types for DermAI

export interface TopPrediction {
  class_code: string;
  class_name: string;
  probability: number;
  percentage: number;
}

export interface ImageQuality {
  quality_status: 'Good' | 'Review' | 'Acceptable' | 'Poor';
  quality_score?: number;
  accepted_for_analysis: boolean;
  quality_messages: string[];
  blur_score?: number;
  brightness_score: number;
  resolution?: number[];
  sharpness_score?: number;
  contrast_score?: number;
  color_diversity_score?: number;
}

export interface ExplainabilityData {
  overlay_base64: string;
  heatmap_base64?: string;
  preprocessed_base64?: string;
  lesion_mask_base64?: string;
  lesion_overlay_base64?: string;
  target_layer: string;
  explanation_note: string;
}

export interface ClinicalReview {
  flagged: boolean;
  status_label: 'flagged' | 'not flagged' | string;
  summary: string;
  triggers: string[];
  morphology?: {
    area_ratio: number;
    circularity: number;
    asymmetry_score: number;
    color_variance: number;
    bbox: number[];
  };
}

export interface PatientInfo {
  patient_id?: string | null;
  patient_name?: string | null;
  patient_medical_id?: string | null;
}

export interface DoctorVerification {
  reported_to_doctor: boolean;
  assigned_doctor_id?: string | null;
  assigned_doctor_name?: string | null;
  verification_status: 'pending' | 'verified' | string;
  doctor_verdict?: string | null;
  doctor_notes?: string | null;
  verified_by_doctor_id?: string | null;
  verified_by_doctor_name?: string | null;
  verified_by_medical_id?: string | null;
  verified_at?: string | null;
}

export interface AnalysisResult {
  analysis_id: string;
  timestamp: string;
  predicted_class: string;
  predicted_class_name: string;
  confidence_score: number;
  top_predictions: TopPrediction[];
  class_probabilities: Record<string, number>;
  image_quality: ImageQuality;
  inference_time_ms: number;
  model_version: string;
  original_image_base64?: string | null;
  explainability: ExplainabilityData | null;
  clinical_review?: ClinicalReview | null;
  patient_info?: PatientInfo | null;
  doctor_verification?: DoctorVerification | null;
  disclaimer: string;
}

export interface HistoryItem {
  analysis_id: string;
  timestamp: string;
  predicted_class: string;
  predicted_class_name: string;
  confidence_score: number;
  quality_status: string;
  inference_time_ms: number;
  model_version: string;
  patient_id?: string | null;
  patient_name?: string | null;
  patient_medical_id?: string | null;
  reported_to_doctor?: boolean;
  assigned_doctor_id?: string | null;
  assigned_doctor_name?: string | null;
  verification_status?: 'pending' | 'verified' | string;
  doctor_verdict?: string | null;
  doctor_notes?: string | null;
  verified_by_doctor_id?: string | null;
  verified_by_doctor_name?: string | null;
  verified_by_medical_id?: string | null;
  verified_at?: string | null;
  clinical_review_status?: string | null;
  clinical_review_flagged?: boolean | null;
}

export interface HistoryResponse {
  total: number;
  limit: number;
  offset: number;
  items: HistoryItem[];
}

export interface ModelStatus {
  is_loaded: boolean;
  model_name: string;
  model_version: string;
  checkpoint_path: string;
  device: string;
  num_classes: number;
  supported_classes: string[];
  message: string;
}

export interface DiagnosticClass {
  code: string;
  name: string;
  description: string;
}

export interface ClassesResponse {
  dataset: string;
  total_classes: number;
  classes: DiagnosticClass[];
}

export interface PerClassMetric {
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface EvaluationMetrics {
  is_available: boolean;
  evaluation_dataset: string;
  model_architecture: string;
  overall_accuracy?: number;
  balanced_accuracy?: number;
  macro_f1?: number;
  weighted_f1?: number;
  per_class_metrics?: Record<string, PerClassMetric>;
  confusion_matrix?: number[][];
  classes?: string[];
  message: string;
}

// Authentication & Role Types
export type UserRole = 'patient' | 'doctor';

export interface User {
  id: string;
  username: string;
  email: string;
  role: UserRole;
  full_name: string;
  medical_id?: string;
  specialization?: string;
  hospital?: string;
  created_at?: string;
}

export interface AuthResponse {
  token: string;
  user: User;
  message: string;
}

export interface LoginPayload {
  identifier: string;
  password: string;
  role?: UserRole;
}

export interface RegisterPayload {
  username: string;
  email: string;
  password: string;
  role: UserRole;
  full_name: string;
  medical_id?: string;
  specialization?: string;
  hospital?: string;
}

export interface DemoAccount {
  role: UserRole;
  email: string;
  password: string;
  full_name: string;
  medical_id?: string;
  specialization?: string;
  description: string;
}

export interface DoctorInfo {
  id: string;
  name: string;
  medical_id?: string;
  specialization: string;
  hospital: string;
  available: boolean;
}

