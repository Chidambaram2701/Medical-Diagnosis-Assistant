import React from 'react';
import clsx from 'clsx';
import { generateReport } from '../api';
import { Download, RefreshCcw, Globe, AlertTriangle } from 'lucide-react';
import { motion } from 'framer-motion';

export default function ResultsPanel({ result, module, onReset }) {
    if (!result) return null;

    const { diagnosis, confidence, advice, is_normal } = result;
    const barColor = is_normal ? "#10B981" : "#0F766E";
    const titleClass = is_normal
        ? "bg-gradient-to-r from-emerald-600 to-emerald-400 bg-clip-text text-transparent"
        : "bg-gradient-to-r from-rose-600 to-rose-400 bg-clip-text text-transparent";

    const handleDownload = async () => {
        try {
            const blob = await generateReport({ module, diagnosis, confidence, advice });
            const url = window.URL.createObjectURL(new Blob([blob]));
            const link = document.createElement('a');
            link.href = url;
            link.setAttribute('download', `Clinical_Report_${new Date().toISOString().split('T')[0]}.pdf`);
            document.body.appendChild(link);
            link.click();
            link.parentNode.removeChild(link);
        } catch (e) {
            console.error("PDF Download failed", e);
            alert("Failed to download PDF");
        }
    };

    return (
        <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="bg-white rounded-3xl p-10 shadow-[0_20px_40px_-10px_rgba(0,0,0,0.05)] h-full"
        >
            <div className="flex justify-between items-start mb-2.5">
                <div className="text-xs font-extrabold text-secondary tracking-[0.2em] uppercase">CLASSIFICATION FINDINGS</div>
                <div className="bg-primary text-white px-4 py-1.5 rounded-full text-xs font-bold tracking-wider">✓ VALIDATED MATCH</div>
            </div>

            <div className={clsx("text-6xl font-extrabold tracking-tight leading-tight mb-8", titleClass)}>
                {diagnosis}
            </div>

            <div className="flex justify-between items-end mb-2">
                <div className="text-xs font-extrabold text-slate-400 tracking-widest">CONFIDENCE INDEX</div>
                <div className="text-2xl font-extrabold text-slate-800">{confidence.toFixed(1)}%</div>
            </div>

            <div className="h-2.5 bg-slate-200 rounded-full overflow-hidden mb-10">
                <motion.div
                    initial={{ width: 0 }}
                    animate={{ width: `${confidence}%` }}
                    transition={{ duration: 1, ease: "easeOut" }}
                    className="h-full rounded-full"
                    style={{ backgroundColor: barColor }}
                />
            </div>

            <div className="grid grid-cols-[1.2fr_1fr] gap-10 mb-10">
                <div>
                    <div className="text-xs font-extrabold text-slate-300 tracking-widest uppercase mb-3">DIAGNOSTIC INTERPRETATION</div>
                    <div className="text-[0.95rem] text-slate-800 font-medium leading-relaxed mb-6">
                        {advice.meaning}
                    </div>

                    <div className="text-xs font-extrabold text-slate-300 tracking-widest uppercase mb-3 mt-6">DIRECT CONSULTATION</div>
                    <div className="bg-primary text-white rounded-xl px-6 py-4 flex items-center gap-3 font-bold text-sm w-fit shadow-md hover:bg-teal-800 transition-colors cursor-pointer">
                        <Globe size={18} />
                        {advice.specialist.split('/')[0]}
                    </div>
                </div>

                <div>
                    <div className="text-xs font-extrabold text-slate-300 tracking-widest uppercase mb-3">CLINICAL PROTOCOLS</div>
                    <ul className="text-[0.95rem] text-slate-800 font-medium leading-relaxed list-none pl-0">
                        {advice.next_steps.split(',').map((step, i) => (
                            <li key={i} className="mb-2 relative pl-4 before:content-['•'] before:absolute before:left-0 before:text-slate-400">
                                {step.trim()}
                            </li>
                        ))}
                    </ul>

                    {!is_normal && (
                        <div className="bg-rose-500 text-white rounded-2xl p-5 mt-4 shadow-lg shadow-rose-200 animate-pulse">
                            <div className="text-[0.7rem] font-extrabold opacity-90 tracking-wider mb-1.5 flex items-center gap-2">
                                <AlertTriangle size={12} /> EMERGENCY TRIGGER
                            </div>
                            <div className="text-[0.85rem] font-medium leading-normal italic opacity-95">
                                {advice.emergency_signs}
                            </div>
                        </div>
                    )}
                </div>
            </div>

            <div className="grid grid-cols-2 gap-4">
                <button
                    onClick={handleDownload}
                    className="bg-black hover:bg-slate-800 text-white rounded-lg font-bold text-xs tracking-widest py-3.5 transition-colors flex justify-center items-center gap-2 uppercase shadow-lg hover:shadow-xl hover:translate-y-[-1px]"
                >
                    <Download size={16} /> Print Clinical Summary
                </button>
                <button
                    onClick={onReset}
                    className="bg-white hover:bg-teal-50 text-primary border border-primary rounded-lg font-bold text-xs tracking-widest py-3.5 transition-colors flex justify-center items-center gap-2 uppercase hover:shadow-md"
                >
                    <RefreshCcw size={16} /> Reset Analysis
                </button>
            </div>

        </motion.div>
    )
}
