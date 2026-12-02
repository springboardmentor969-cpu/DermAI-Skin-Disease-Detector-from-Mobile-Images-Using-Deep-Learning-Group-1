// API service for DermAI backend communication
import type {
  AnalysisResult,
  HistoryResponse,
  ModelStatus,
  ClassesResponse,
  EvaluationMetrics,
  AuthResponse,
  LoginPayload,
  RegisterPayload,
  DemoAccount,
  DoctorInfo,
} from '../types';

const API_BASE = ((import.meta as any).env?.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/$/, '') + '/api';

function getAuthHeaders(): Record<string, string> {
  try {
    const token = localStorage.getItem('dermai_auth_token');
    return token ? { Authorization: `Bearer ${token}` } : {};
  } catch {
    return {};
  }
}

export interface AnalyzeOptions {
  patient_id?: string;
  patient_name?: string;
  patient_medical_id?: string;
  assigned_doctor_id?: string;
  assigned_doctor_name?: string;
  report_to_doctor?: boolean;
}

export interface HistoryFilters {
  classFilter?: string;
  patientId?: string;
  doctorId?: string;
  verificationStatus?: string;
  reportedOnly?: boolean;
}

export interface VerifyCasePayload {
  verdict: string;
  notes?: string;
  doctor_id?: string;
  doctor_name?: string;
  doctor_medical_id?: string;
}

export interface ReportCasePayload {
  doctor_id?: string;
  doctor_name?: string;
  patient_id?: string;
  patient_name?: string;
  patient_medical_id?: string;
}

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let errMsg = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      errMsg = body.detail || body.error || errMsg;
    } catch {}
    throw new Error(errMsg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  async healthCheck(): Promise<{ status: string }> {
    const res = await fetch(`${API_BASE}/health`);
    return handleResponse(res);
  },

  async getModelStatus(): Promise<ModelStatus> {
    const res = await fetch(`${API_BASE}/model/status`);
    return handleResponse<ModelStatus>(res);
  },

  async getClasses(): Promise<ClassesResponse> {
    const res = await fetch(`${API_BASE}/classes`);
    return handleResponse<ClassesResponse>(res);
  },

  async analyzeImage(file: File, options?: AnalyzeOptions): Promise<AnalysisResult> {
    const formData = new FormData();
    formData.append('image', file);
    if (options?.patient_id) formData.append('patient_id', options.patient_id);
    if (options?.patient_name) formData.append('patient_name', options.patient_name);
    if (options?.patient_medical_id) formData.append('patient_medical_id', options.patient_medical_id);
    if (options?.assigned_doctor_id) formData.append('assigned_doctor_id', options.assigned_doctor_id);
    if (options?.assigned_doctor_name) formData.append('assigned_doctor_name', options.assigned_doctor_name);
    formData.append('report_to_doctor', String(options?.report_to_doctor ?? true));

    const res = await fetch(`${API_BASE}/analyze`, {
      method: 'POST',
      headers: getAuthHeaders(),
      body: formData,
    });
    return handleResponse<AnalysisResult>(res);
  },

  async getHistory(
    limit = 20,
    offset = 0,
    classFilter?: string,
    filters?: HistoryFilters
  ): Promise<HistoryResponse> {
    const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
    const effectiveClass = classFilter || filters?.classFilter;
    if (effectiveClass) params.append('class_filter', effectiveClass);
    if (filters?.patientId) params.append('patient_id', filters.patientId);
    if (filters?.doctorId) params.append('doctor_id', filters.doctorId);
    if (filters?.verificationStatus) params.append('verification_status', filters.verificationStatus);
    if (filters?.reportedOnly) params.append('reported_only', 'true');
    const res = await fetch(`${API_BASE}/history?${params}`);
    return handleResponse<HistoryResponse>(res);
  },

  async verifyCase(analysisId: string, payload: VerifyCasePayload): Promise<AnalysisResult> {
    const res = await fetch(`${API_BASE}/cases/${analysisId}/verify`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify(payload),
    });
    return handleResponse<AnalysisResult>(res);
  },

  async reportCaseToDoctor(analysisId: string, payload: ReportCasePayload): Promise<AnalysisResult> {
    const res = await fetch(`${API_BASE}/cases/${analysisId}/report`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify(payload),
    });
    return handleResponse<AnalysisResult>(res);
  },

  async getAnalysisById(id: string): Promise<AnalysisResult> {
    const res = await fetch(`${API_BASE}/history/${id}`);
    return handleResponse<AnalysisResult>(res);
  },

  async deleteAnalysis(id: string): Promise<{ message: string }> {
    const res = await fetch(`${API_BASE}/history/${id}`, { method: 'DELETE' });
    return handleResponse(res);
  },

  async getEvaluationMetrics(): Promise<EvaluationMetrics> {
    const res = await fetch(`${API_BASE}/reports/evaluation`);
    return handleResponse<EvaluationMetrics>(res);
  },

  async login(payload: LoginPayload): Promise<AuthResponse> {
    const res = await fetch(`${API_BASE}/auth/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    return handleResponse<AuthResponse>(res);
  },

  async register(payload: RegisterPayload): Promise<AuthResponse> {
    const res = await fetch(`${API_BASE}/auth/register`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    return handleResponse<AuthResponse>(res);
  },

  async getDemoUsers(): Promise<{ accounts: DemoAccount[] }> {
    const res = await fetch(`${API_BASE}/auth/demo-users`);
    return handleResponse<{ accounts: DemoAccount[] }>(res);
  },

  async getDoctors(): Promise<{ total: number; doctors: DoctorInfo[] }> {
    const res = await fetch(`${API_BASE}/doctors`);
    return handleResponse<{ total: number; doctors: DoctorInfo[] }>(res);
  },
};
