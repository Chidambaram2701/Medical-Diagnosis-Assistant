import React from 'react';
import clsx from 'clsx';

const steps = [
    { id: "01", title: "Calibration", desc: "Define diagnostic modality" },
    { id: "02", title: "Data Ingestion", desc: "Upload DICOM/Radiograph source" },
    { id: "03", title: "Neural Compute", desc: "DenseNet pattern matching" },
    { id: "04", title: "Clinical Review", desc: "Specialist consultation output" },
];

export default function Workflow({ step = 0 }) {
    return (
        <div className="bg-white rounded-3xl p-8 h-full shadow-sm flex flex-col justify-between">
            <div>
                <div className="text-xs font-extrabold text-primary tracking-[0.15em] uppercase mb-8 flex items-center gap-2.5 before:content-[''] before:block before:w-5 before:h-0.5 before:bg-primary">
                    WORKFLOW EXECUTION
                </div>
                <div className="relative">
                    {steps.map((s, idx) => {
                        const isActive = idx === step;
                        // If step passed, maybe mark as done? For now just highlight active.
                        return (
                            <div key={idx} className={clsx("flex gap-5 mb-6 relative group", isActive && "active")}>
                                {idx !== steps.length - 1 && (
                                    <div className="absolute left-[15px] top-9 w-0.5 h-[calc(100%-10px)] bg-slate-200 -z-0"></div>
                                )}

                                <div className={clsx(
                                    "z-10 w-8 h-8 rounded-full border-2 flex items-center justify-center font-bold text-xs shrink-0 transition-all",
                                    isActive
                                        ? "bg-primary border-primary text-white shadow-[0_0_0_4px_rgba(15,118,110,0.15)]"
                                        : "bg-slate-100 border-slate-100 text-slate-400"
                                )}>
                                    {s.id}
                                </div>
                                <div>
                                    <h4 className={clsx("m-0 text-sm font-bold mb-1 transition-colors", isActive ? "text-slate-900" : "text-slate-600")}>
                                        {s.title}
                                    </h4>
                                    <p className="m-0 text-xs text-slate-400 font-medium leading-relaxed">
                                        {s.desc}
                                    </p>
                                </div>
                            </div>
                        )
                    })}
                </div>
            </div>

            <div className="bg-rose-50 border border-rose-200 rounded-2xl p-6 mt-10">
                <div className="text-rose-600 font-extrabold text-xs tracking-widest uppercase mb-3 flex items-center gap-2">
                    <span>⚠</span> PROTOCOL 402-A
                </div>
                <div className="text-rose-900 text-xs font-medium leading-relaxed opacity-90">
                    Automated findings are for screening purposes only. Licensed physician sign-off is mandatory for diagnosis.
                </div>
            </div>
        </div>
    )
}
