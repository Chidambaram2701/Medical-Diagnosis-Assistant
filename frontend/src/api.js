import axios from 'axios';

// Use environment variable or default to empty string for relative paths (handled by Vercel rewrite)
// In development (local), Vite proxy or strict localhost can still be used if configured, 
// but for now we default to empty string so requests go to /predict which Vercel rewrites to backend.
// Sanitize API_URL: remove trailing slash if present
const API_URL = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '');

export const predictImage = async (file, module) => {
    console.log(`Targeting Backend: ${API_URL}/api/predict`);
    const formData = new FormData();
    formData.append('file', file);
    formData.append('module', module);

    // If API_URL is empty, this requests '/predict' relative to domain
    // We need to ensure Vercel routes '/predict' to the backend
    const response = await axios.post(`${API_URL}/api/predict`, formData, {
        headers: {
            'Content-Type': 'multipart/form-data',
        },
    });
    return response.data;
};

export const generateReport = async (reportData) => {
    const response = await axios.post(`${API_URL}/api/report`, reportData, {
        responseType: 'blob',
    });
    return response.data;
};
