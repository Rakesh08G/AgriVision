import { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Eye,
  Flame,
  Layers,
  Loader2,
  ShieldAlert,
  ShieldCheck,
  Sprout,
  Upload,
} from "lucide-react";

const PERTURBATIONS = [
  { id: "clean", label: "Clean Capture" },
  { id: "low_light", label: "Low Light (45%)" },
  { id: "overexposed", label: "Overexposed (155%)" },
  { id: "gaussian_blur", label: "Camera Defocus Blur" },
];

function reliabilityBadgeStyle(status) {
  if (!status) return "bg-slate-100 text-slate-700 border-slate-200";
  if (status.startsWith("High")) return "bg-emerald-50 text-emerald-800 border-emerald-200";
  if (status.startsWith("Moderate")) return "bg-amber-50 text-amber-800 border-amber-200";
  return "bg-rose-50 text-rose-800 border-rose-200";
}

function severityColor(grade) {
  switch (grade) {
    case "Healthy":
      return "bg-emerald-500";
    case "Trace / Minimal":
      return "bg-lime-500";
    case "Mild":
      return "bg-amber-400";
    case "Moderate":
      return "bg-orange-500";
    default:
      return "bg-rose-600";
  }
}

export default function AnalyzerView({ health, samples }) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [activeSample, setActiveSample] = useState(null);
  const [arch, setArch] = useState("best");
  const [perturbation, setPerturbation] = useState("clean");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [zoomedVisual, setZoomedVisual] = useState(null);

  const models = health?.available_models || ["mobilenet_v2", "resnet18"];

  async function runUploadInference(file, chosenArch = arch, chosenPert = perturbation) {
    setLoading(true);
    setError("");
    try {
      const form = new FormData();
      form.append("file", file);
      form.append("arch", chosenArch);
      form.append("perturbation", chosenPert);
      const res = await fetch("/api/predict", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Prediction failed");
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function runSampleInference(sampleFilename, chosenArch = arch, chosenPert = perturbation) {
    setLoading(true);
    setError("");
    try {
      const res = await fetch("/api/predict-sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filename: sampleFilename,
          arch: chosenArch,
          perturbation: chosenPert,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Sample inference failed");
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  function handleFileChange(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    setSelectedFile(file);
    setActiveSample(null);
    runUploadInference(file);
  }

  function handleSampleClick(sample) {
    setSelectedFile(null);
    setActiveSample(sample);
    runSampleInference(sample.filename);
  }

  function handleRerun(newArch, newPert) {
    setArch(newArch);
    setPerturbation(newPert);
    if (selectedFile) {
      runUploadInference(selectedFile, newArch, newPert);
    } else if (activeSample) {
      runSampleInference(activeSample.filename, newArch, newPert);
    }
  }

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
      {/* Left Control Panel */}
      <div className="lg:col-span-4 space-y-5">
        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 space-y-4">
          <h2 className="text-base font-semibold text-slate-900 flex items-center gap-2">
            <Upload className="h-4 w-4 text-emerald-600" />
            1. Upload Leaf Image
          </h2>

          <label className="block border-2 border-dashed border-emerald-300 hover:border-emerald-500 bg-emerald-50/40 rounded-xl p-6 text-center cursor-pointer transition">
            <input type="file" accept="image/*" onChange={handleFileChange} className="hidden" />
            <Sprout className="h-8 w-8 text-emerald-600 mx-auto mb-2" />
            <p className="text-sm font-medium text-slate-800">
              {selectedFile ? selectedFile.name : "Click to choose a leaf photo"}
            </p>
            <p className="text-xs text-slate-500 mt-1">
              Supports Apple, Corn, Grape, or Potato leaf images (JPG/PNG)
            </p>
          </label>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-1 gap-3 pt-1">
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">
                Model Architecture
              </label>
              <select
                value={arch}
                onChange={(e) => handleRerun(e.target.value, perturbation)}
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-emerald-500"
              >
                <option value="best">Best Model ({health?.best_model || "auto"})</option>
                {models.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">
                Field Stress Simulator (Reliability Demo)
              </label>
              <select
                value={perturbation}
                onChange={(e) => handleRerun(arch, e.target.value)}
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-emerald-500"
              >
                {PERTURBATIONS.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                  </option>
                ))}
              </select>
            </div>
          </div>
        </div>

        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5">
          <h2 className="text-base font-semibold text-slate-900 mb-1">
            2. Or Try Held-Out Test Samples
          </h2>
          <p className="text-xs text-slate-500 mb-3">
            Unseen test-split leaves across all 4 crops. Click any sample to run live MC-Dropout + Grad-CAM + Segmentation.
          </p>
          <div className="grid grid-cols-2 gap-2.5 max-h-[420px] overflow-y-auto pr-1">
            {samples.map((s) => {
              const isSelected = activeSample?.filename === s.filename;
              return (
                <button
                  key={s.filename}
                  onClick={() => handleSampleClick(s)}
                  className={`text-left rounded-xl border p-2 transition cursor-pointer ${
                    isSelected
                      ? "border-emerald-600 bg-emerald-50 ring-2 ring-emerald-500/20"
                      : "border-slate-200 hover:border-emerald-300 bg-slate-50/50"
                  }`}
                >
                  <img
                    src={s.url}
                    alt={s.disease}
                    className="w-full h-20 object-cover rounded-lg mb-1.5"
                  />
                  <div className="text-[11px] font-semibold text-emerald-700 truncate">{s.crop}</div>
                  <div className="text-xs text-slate-700 font-medium truncate">{s.disease}</div>
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* Right Results Panel */}
      <div className="lg:col-span-8 space-y-5">
        {error && (
          <div className="bg-rose-50 border border-rose-200 text-rose-800 rounded-xl p-4 text-sm flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            {error}
          </div>
        )}

        {loading && (
          <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-12 text-center">
            <Loader2 className="h-8 w-8 animate-spin text-emerald-600 mx-auto mb-3" />
            <p className="text-sm font-medium text-slate-700">
              Running MC-Dropout Uncertainty (10 passes), Grad-CAM & Lesion Segmentation...
            </p>
          </div>
        )}

        {!loading && !result && (
          <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-12 text-center">
            <Sprout className="h-12 w-12 text-emerald-600/70 mx-auto mb-3" />
            <h3 className="text-lg font-semibold text-slate-800">Ready for Leaf Diagnosis</h3>
            <p className="text-sm text-slate-500 max-w-md mx-auto mt-1">
              Upload a leaf image or click any held-out test sample on the left to inspect disease
              classification, Grad-CAM explainability, lesion severity %, and reliability metrics.
            </p>
          </div>
        )}

        {!loading && result && (
          <>
            {/* Top Summary Card */}
            <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 space-y-4">
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div>
                  <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-emerald-700">
                    <span>{result.prediction.crop}</span>
                    <span>·</span>
                    <span>Model: {result.model_used}</span>
                    {result.perturbation_applied !== "clean" && (
                      <span className="px-2 py-0.5 rounded bg-amber-100 text-amber-800">
                        Simulated: {result.perturbation_applied.replace("_", " ")}
                      </span>
                    )}
                  </div>
                  <h2 className="text-2xl font-bold text-slate-900 mt-1 flex items-center gap-2">
                    {result.prediction.is_healthy ? (
                      <CheckCircle2 className="h-6 w-6 text-emerald-600" />
                    ) : (
                      <Flame className="h-6 w-6 text-rose-500" />
                    )}
                    {result.prediction.disease}
                  </h2>
                </div>

                <div className="flex flex-col items-end gap-1.5">
                  <span
                    className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold border ${reliabilityBadgeStyle(
                      result.prediction.reliability_status
                    )}`}
                  >
                    {result.prediction.reliability_status.startsWith("High") ? (
                      <ShieldCheck className="h-3.5 w-3.5" />
                    ) : (
                      <ShieldAlert className="h-3.5 w-3.5" />
                    )}
                    {result.prediction.reliability_status}
                  </span>
                  <div className="text-xs text-slate-500">
                    Confidence: <strong className="text-slate-800">{(result.prediction.confidence * 100).toFixed(1)}%</strong>{" "}
                    (±{(result.prediction.confidence_std * 100).toFixed(1)}%) · Entropy:{" "}
                    <strong className="text-slate-800">{result.prediction.uncertainty_entropy.toFixed(3)}</strong>
                  </div>
                </div>
              </div>

              {activeSample && (
                <div className="text-xs bg-slate-50 border border-slate-200 rounded-lg px-3 py-2 text-slate-600">
                  Ground Truth Label: <strong>{activeSample.crop} — {activeSample.disease}</strong>
                </div>
              )}

              {/* 3-Panel Explainability & Segmentation */}
              <div className="grid grid-cols-1 md:grid-cols-3 gap-5 pt-2">
                {[
                  { title: "Input Leaf (224×224)", src: result.visuals.input_image, icon: Eye, color: "text-slate-500" },
                  { title: "Grad-CAM Explainability", src: result.visuals.gradcam_overlay, icon: Flame, color: "text-amber-600" },
                  { title: "Diseased-Region Mask", src: result.visuals.segmentation_overlay, icon: Layers, color: "text-rose-600" },
                ].map((panel) => {
                  const Icon = panel.icon;
                  return (
                    <div
                      key={panel.title}
                      onClick={() => setZoomedVisual(panel)}
                      className="border border-slate-200 rounded-xl overflow-hidden bg-slate-50 cursor-zoom-in hover:border-emerald-400 transition shadow-xs"
                    >
                      <div className="px-3.5 py-2.5 bg-white border-b border-slate-200 text-sm font-semibold text-slate-800 flex items-center justify-between">
                        <span className="flex items-center gap-1.5">
                          <Icon className={`h-4 w-4 ${panel.color}`} />
                          {panel.title}
                        </span>
                        <span className="text-[11px] font-normal text-slate-400">Click to zoom</span>
                      </div>
                      <img src={panel.src} alt={panel.title} className="w-full aspect-square object-cover" />
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Severity + Top-3 Predictions */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
              <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 space-y-3">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-semibold text-slate-900">Disease Severity Estimation</h3>
                  <span className="text-xs font-semibold px-2.5 py-1 rounded-full bg-slate-100 text-slate-800">
                    {result.severity.severity_grade}
                  </span>
                </div>

                <div className="flex items-baseline gap-2">
                  <span className="text-3xl font-bold text-slate-900">
                    {result.severity.severity_percent.toFixed(1)}%
                  </span>
                  <span className="text-xs text-slate-500">estimated leaf area affected</span>
                </div>

                <div className="w-full h-3 bg-slate-100 rounded-full overflow-hidden">
                  <div
                    className={`h-full transition-all ${severityColor(result.severity.severity_grade)}`}
                    style={{ width: `${Math.min(Math.max(result.severity.severity_percent, 2), 100)}%` }}
                  />
                </div>

                <div className="flex justify-between text-xs text-slate-500">
                  <span>Leaf area: {result.severity.leaf_area_px.toLocaleString()} px</span>
                  <span>Diseased: {result.severity.diseased_area_px.toLocaleString()} px</span>
                </div>
                <p className="text-[11px] text-slate-400 leading-relaxed">
                  {result.severity.methodology_note}
                </p>
              </div>

              <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 space-y-3">
                <h3 className="text-sm font-semibold text-slate-900">Top-3 Differential Predictions</h3>
                <div className="space-y-2.5">
                  {result.prediction.top_3.map((item) => (
                    <div key={item.class_name} className="space-y-1">
                      <div className="flex justify-between text-xs">
                        <span className="font-medium text-slate-700">
                          {item.crop} — {item.disease}
                        </span>
                        <span className="font-semibold text-slate-900">
                          {(item.probability * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden">
                        <div
                          className="h-full bg-emerald-600 rounded-full"
                          style={{ width: `${Math.max(item.probability * 100, 1)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* Agricultural Management Guidance */}
            {result.guidance && (
              <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
                  <h3 className="text-base font-semibold text-slate-900">
                    Agricultural Disease Management Guidance
                  </h3>
                  <span className="text-xs px-2.5 py-1 rounded-md bg-emerald-50 text-emerald-800 font-medium">
                    Pathogen: {result.guidance.pathogen}
                  </span>
                </div>

                <p className="text-sm text-slate-700">
                  <strong className="text-slate-900">Observed Symptoms: </strong>
                  {result.guidance.symptoms}
                </p>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-sm">
                  <div className="bg-slate-50 rounded-xl p-4 border border-slate-200/70">
                    <h4 className="font-semibold text-slate-900 mb-2">Prevention Practices</h4>
                    <ul className="list-disc pl-4 space-y-1.5 text-slate-700 text-xs leading-relaxed">
                      {(result.guidance.prevention || []).map((tip, i) => (
                        <li key={i}>{tip}</li>
                      ))}
                    </ul>
                  </div>

                  <div className="bg-emerald-50/50 rounded-xl p-4 border border-emerald-200/70">
                    <h4 className="font-semibold text-emerald-950 mb-2">Recommended Management</h4>
                    <ul className="list-disc pl-4 space-y-1.5 text-slate-700 text-xs leading-relaxed">
                      {(result.guidance.management || []).map((tip, i) => (
                        <li key={i}>{tip}</li>
                      ))}
                    </ul>
                  </div>
                </div>
              </div>
            )}
          </>
        )}
      </div>

      {zoomedVisual && (
        <div
          onClick={() => setZoomedVisual(null)}
          className="fixed inset-0 z-50 bg-slate-950/80 backdrop-blur-xs flex items-center justify-center p-4"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="bg-white rounded-2xl max-w-2xl w-full overflow-hidden shadow-2xl"
          >
            <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
              <h3 className="text-base font-semibold text-slate-900">{zoomedVisual.title}</h3>
              <button
                onClick={() => setZoomedVisual(null)}
                className="text-xs px-2.5 py-1 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-700 cursor-pointer"
              >
                Close
              </button>
            </div>
            <div className="p-4 bg-slate-50 flex justify-center">
              <img src={zoomedVisual.src} alt={zoomedVisual.title} className="w-full max-w-lg aspect-square object-contain rounded-lg" />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
