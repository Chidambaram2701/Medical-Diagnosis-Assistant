import React from 'react';
import { PlusCircle } from 'lucide-react';

export default function Navbar() {
    return (
        <nav className="flex justify-between items-center bg-white px-6 py-5 mb-8 rounded-xl shadow-sm border-b border-slate-200">
            <div className="flex items-center gap-2.5 font-extrabold text-xl text-primary">
                <div className="bg-primary text-white p-1 rounded-md">
                    <PlusCircle size={20} />
                </div>
                Medical Diagnosis Assistant
            </div>


        </nav>
    );
}
