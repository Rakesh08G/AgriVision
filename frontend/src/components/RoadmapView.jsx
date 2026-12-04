import { CheckCircle2, Clock, Rocket } from "lucide-react";

export default function RoadmapView() {
  const phases = [
    {
      title: "Phase 1 — Proposal & Dataset Collection",
      status: "Completed",
      icon: CheckCircle2,
      color: "border-emerald-200 bg-emerald-50/40",
      badge: "bg-emerald-100 text-emerald-800",
      items: [
        "Downloaded and extracted PlantVillage color dataset (54,305 images across 38 classes).",
        "Defined AgriVision research objectives: detection, segmentation, severity, explainability & reliability.",
      ],
    },
    {
      title: "Phase 2 — Core Implementation & Baseline Research (Current Demo)",
      status: "Implemented",
      icon: Rocket,
      color: "border-sky-200 bg-sky-50/40",
      badge: "bg-sky-100 text-sky-800",
      items: [
        "Curated a balanced 4-crop, 15-class subset (Apple, Corn, Grape, Potato — 13,237 validated images) suited for laptop GPU training.",
        "Verified image integrity and built stratified 70/15/15 train/val/test splits with class-weighted loss.",
        "Trained & benchmarked MobileNetV2 vs ResNet18 with MC-Dropout uncertainty estimation and ECE calibration.",
        "Evaluated model generalization under synthetic low-light, overexposure, color shift, and defocus blur.",
        "Implemented Grad-CAM explainability overlays, HSV/CIE-LAB lesion segmentation & severity %, and agricultural management guidance.",
        "Built production-style FastAPI backend + React & Tailwind CSS interactive dashboard.",
      ],
    },
    {
      title: "Phase 3 — Advanced Segmentation, Field Validation & Assistant",
      status: "Planned Next",
      icon: Clock,
      color: "border-slate-200 bg-white",
      badge: "bg-slate-100 text-slate-700",
      items: [
        "Train U-Net / DeepLabV3+ on pixel-annotated leaf lesion datasets (e.g., PlantSeg) to benchmark against the Phase 2 color+saliency baseline.",
        "Evaluate and improve real-world field-image generalization (diverse backgrounds, temperature scaling / domain augmentation).",
        "Integrate live weather-based disease risk scoring (Open-Meteo), MySQL crop-health history tracking, and RAG agricultural chatbot.",
      ],
    },
  ];

  return (
    <div className="space-y-5">
      <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6">
        <h2 className="text-lg font-bold text-slate-900">AgriVision Project Execution Scope</h2>
        <p className="text-sm text-slate-600 mt-1">
          Structured progression from dataset curation to explainable diagnosis and empirical reliability evaluation.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-4">
        {phases.map((p) => {
          const Icon = p.icon;
          return (
            <div key={p.title} className={`rounded-2xl border shadow-sm p-5 ${p.color}`}>
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                <h3 className="text-base font-semibold text-slate-900 flex items-center gap-2">
                  <Icon className="h-5 w-5 text-emerald-700" />
                  {p.title}
                </h3>
                <span className={`text-xs font-semibold px-3 py-1 rounded-full ${p.badge}`}>{p.status}</span>
              </div>
              <ul className="list-disc pl-5 space-y-1.5 text-sm text-slate-700">
                {p.items.map((item, idx) => (
                  <li key={idx}>{item}</li>
                ))}
              </ul>
            </div>
          );
        })}
      </div>
    </div>
  );
}
