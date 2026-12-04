import { useEffect, useState } from "react";
import { Activity, BarChart3, Cpu, Leaf, Map, Microscope } from "lucide-react";
import AnalyzerView from "./components/AnalyzerView.jsx";
import InsightsView from "./components/InsightsView.jsx";
import RoadmapView from "./components/RoadmapView.jsx";

export default function App() {
  const [activeTab, setActiveTab] = useState("analyzer");
  const [health, setHealth] = useState(null);
  const [insights, setInsights] = useState(null);
  const [samples, setSamples] = useState([]);

  useEffect(() => {
    fetch("/api/health")
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => setHealth(data))
      .catch(() => setHealth(null));

    fetch("/api/insights")
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => setInsights(data))
      .catch(() => setInsights(null));

    fetch("/api/samples")
      .then((r) => (r.ok ? r.json() : { samples: [] }))
      .then((data) => setSamples(data.samples || []))
      .catch(() => setSamples([]));
  }, []);

  const tabs = [
    { id: "analyzer", label: "Live Diagnostic Lab", icon: Microscope },
    { id: "insights", label: "Model & Reliability Insights", icon: BarChart3 },
    { id: "roadmap", label: "Phase 1–3 Scope", icon: Map },
  ];

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      <header className="bg-gradient-to-r from-emerald-950 via-emerald-900 to-teal-900 text-white shadow-md">
        <div className="max-w-[1400px] mx-auto px-4 sm:px-8 py-4 flex flex-col md:flex-row md:items-center md:justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="h-11 w-11 rounded-xl bg-emerald-500/20 border border-emerald-400/30 flex items-center justify-center">
              <Leaf className="h-6 w-6 text-emerald-300" />
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-tight">AgriVision</h1>
              <p className="text-xs text-emerald-200/90">
                Explainable Multi-Crop Disease Detection, Segmentation & Severity Estimation
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 text-xs">
            <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-white/10 border border-white/15">
              <Activity className={`h-3.5 w-3.5 ${health?.status === "ok" ? "text-emerald-300" : "text-amber-300"}`} />
              {health?.status === "ok" ? "API Online" : "API Connecting..."}
            </span>
            {health && (
              <>
                <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-white/10 border border-white/15">
                  <Cpu className="h-3.5 w-3.5 text-sky-300" />
                  Device: {health.device.toUpperCase()}
                </span>
                <span className="px-3 py-1.5 rounded-full bg-emerald-500/20 border border-emerald-400/30 text-emerald-100 font-medium">
                  4 Crops · {health.num_classes} Classes · Best: {health.best_model}
                </span>
              </>
            )}
          </div>
        </div>

        <nav className="max-w-[1400px] mx-auto px-4 sm:px-8 flex gap-2 border-t border-white/10">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`flex items-center gap-2 px-4 py-3 text-sm font-medium border-b-2 transition cursor-pointer ${
                  active
                    ? "border-emerald-300 text-white bg-white/10"
                    : "border-transparent text-emerald-100/75 hover:text-white hover:bg-white/5"
                }`}
              >
                <Icon className="h-4 w-4" />
                {tab.label}
              </button>
            );
          })}
        </nav>
      </header>

      <main className="flex-1 max-w-[1400px] w-full mx-auto px-4 sm:px-8 py-7">
        {activeTab === "analyzer" && (
          <AnalyzerView health={health} samples={samples} />
        )}
        {activeTab === "insights" && <InsightsView insights={insights} />}
        {activeTab === "roadmap" && <RoadmapView />}
      </main>

      <footer className="border-t border-slate-200 bg-white py-3 text-center text-xs text-slate-500">
        AgriVision Phase 2 Prototype — Apple, Corn, Grape & Potato (PlantVillage 13,237-image curated subset)
      </footer>
    </div>
  );
}
