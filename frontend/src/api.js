import axios from 'axios';

const API_URL = 'http://localhost:8000';

export const predictImage = async (file, module) => {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('module', module);

    const response = await axios.post(`${API_URL}/predict`, formData, {
        headers: {
            'Content-Type': 'multipart/form-data',
        },
    });
    return response.data;
};

export const generateReport = async (reportData) => {
    // reportData should be { module, diagnosis, confidence, advice: {...} }
    const response = await axios.post(`${API_URL}/report`, reportData, {
        responseType: 'blob', // Important for PDF download
    });
    return response.data;
};
