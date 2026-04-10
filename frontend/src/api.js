import axios from 'axios';

const BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

export const api = axios.create({
  baseURL: BASE_URL,
});

export const trainModel = (payload = {}) => api.post('/train', payload);
export const getPredictionOptions = (params = {}) => api.get('/predict/options', { params });
export const predictRisk = (params = {}) => api.get('/predict', { params });
