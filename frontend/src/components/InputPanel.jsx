import React, { useState, useRef } from 'react';
import { Upload, Activity } from 'lucide-react';
import clsx from 'clsx';

export default function InputPanel({ module, setModule, file, setFile, onAnalyze, loading }) {
    const inputRef = useRef(null);
    const [dragActive, setDragActive] = useState(false);

    const handleDrag = (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (e.type === "dragenter" || e.type === "dragover") {
            setDragActive(true);
        } else if (e.type === "dragleave") {
            setDragActive(false);
        }
    };

    const handleDrop = (e) => {
        e.preventDefault();
        e.stopPropagation();
        setDragActive(false);
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            setFile(e.dataTransfer.files[0]);
        }
    };

    const handleChange = (e) => {
        if (e.target.files && e.target.files[0]) {
            setFile(e.target.files[0]);
        }
    };

    const preview = file ? URL.createObjectURL(file) : null;

    return (
        <div className="flex flex-col h-full animate-fade-in-up">
            <div className="flex items-center gap-2.5 text-lg font-bold text-slate-900 mb-6">
                <span className="text-secondary"><Activity /></span> Imaging Parameters
            </div>

            <label className="text-xs font-bold text-slate-400 tracking-widest uppercase mb-2 block">Diagnostic Module</label>
            <select
                value={module}
                onChange={(e) => setModule(e.target.value)}
                className="w-full p-4 rounded-xl border-2 border-secondary bg-white font-semibold text-slate-700 focus:outline-none focus:ring-2 focus:ring-primary mb-6 appearance-none cursor-pointer hover:bg-slate-50 transition-colors"
            >
                <option value="Bone Fracture Detection">Bone Fracture Detection</option>
                <option value="Chest Pathology Screening">Chest Pathology Screening</option>
            </select>

            <label className="text-xs font-bold text-slate-400 tracking-widest uppercase mb-2 block">Radiograph Source</label>

            <div
                className={clsx(
                    "relative border-2 border-dashed border-secondary rounded-2xl flex flex-col justify-center items-center bg-teal-50 min-h-[250px] mb-6 transition-all cursor-pointer overflow-hidden",
                    dragActive ? "bg-teal-100 border-primary scale-[1.02]" : "hover:bg-teal-100/50"
                )}
                onDragEnter={handleDrag}
                onDragLeave={handleDrag}
                onDragOver={handleDrag}
                onDrop={handleDrop}
                onClick={() => inputRef.current?.click()}
            >
                <input
                    ref={inputRef}
                    type="file"
                    className="hidden"
                    onChange={handleChange}
                    accept="image/*"
                />
                {preview ? (
                    <img src={preview} alt="Upload Preview" className="max-h-[300px] w-auto object-contain p-2 rounded-xl" />
                ) : (
                    <div className="text-center p-6 opacity-50">
                        <Upload size={48} className="mx-auto mb-4 text-secondary" />
                        <p className="font-bold text-secondary">Click or Drag X-Ray here</p>
                    </div>
                )}
            </div>

            {file && (
                <button
                    onClick={onAnalyze}
                    disabled={loading}
                    className="w-full bg-primary hover:bg-teal-800 text-white font-bold py-4 rounded-xl shadow-[0_4px_12px_rgba(15,118,110,0.2)] transition-all flex justify-center items-center gap-2 disabled:opacity-75 disabled:cursor-not-allowed hover:shadow-[0_6px_16px_rgba(15,118,110,0.3)] transform hover:translate-y-[-2px]"
                >
                    {loading ? "PROCESSING..." : "ANALYZE CLINICAL DATA"}
                </button>
            )}

            {!file && (
                <div className="text-center text-xs text-slate-400 mt-2">
                    Upload an image to proceed
                </div>
            )}
        </div>
    )
}
