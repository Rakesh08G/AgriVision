import { useState } from "react";
import { Info, Maximize2, X } from "lucide-react";

export default function InsightsView({ insights }) {
  const [zoomedPlot, setZoomedPlot] = useState(null);

  if (!insights || !insights.eda) {
    return (
      <div className="bg-white rounded-2xl border border-slate-200 p-12 text-center text-base text-slate-600">
        Dataset EDA & evaluation reports are not available yet. Run the ML pipeline scripts first.
      </div>
    );
  }

  const { eda, training, evaluation, plots } = insights;
  const models = evaluation?.models || {};
  const trainModels = training?.models || {};
  const bestModel = evaluation?.best_model;
  const bestStats = bestModel ? models[bestModel] : null;
  const robustness = evaluation?.robustness || {};
  const conditions = Object.keys(Object.values(robustness)[0] || {});

  // Fallback to best validation accuracy from training_history.json if test evaluation hasn't run yet
  let bestValArch = null;
  let bestValAcc = null;
  let bestValF1 = null;
  if (!bestStats && Object.keys(trainModels).length > 0) {
    for (const [arch, info] of Object.entries(trainModels)) {
      const valAccs = info.history?.val_acc || [];
      const valF1s = info.history?.val_macro_f1 || [];
      const peakAcc = valAccs.length ? Math.max(...valAccs) : 0;
      const peakF1 = valF1s.length ? Math.max(...valF1s) : 0;
      if (bestValAcc === null || peakAcc > bestValAcc) {
        bestValArch = arch;
        bestValAcc = peakAcc;
        bestValF1 = peakF1;
      }
    }
  }

  const plotCards = [
    {
      title: "Training & Validation Curves (MobileNetV2 vs ResNet18)",
      subtitle: "Cross-entropy loss and classification accuracy across 5 epochs on CUDA GPU.",
      src: plots?.training_curves,
    },
    {
      title: "Class Distribution (4 Crops / 15 Classes)",
      subtitle: "Image counts across Apple, Corn (Maize), Grape, and Potato classes.",
      src: plots?.class_distribution,
    },
    {
      title: "Stratified Split Breakdown (70% Train / 15% Val / 15% Test)",
      subtitle: "Proportional class representation preserved across all splits.",
      src: plots?.split_distribution,
    },
    {
      title: "Generalization Under Lighting & Blur Perturbations",
      subtitle: "Held-out test accuracy comparison under clean, low-light, overexposed, blur, and color-shift conditions.",
      src: plots?.robustness_comparison,
    },
    {
      title: "ResNet18 Test Confusion Matrix",
      subtitle: "Normalized per-class classification accuracy on unseen test samples.",
      src: plots?.confusion_matrix_resnet18,
    },
    {
      title: "MobileNetV2 Test Confusion Matrix",
      subtitle: "Normalized per-class classification accuracy on unseen test samples.",
      src: plots?.confusion_matrix_mobilenet_v2,
    },
  ];

  const availablePlots = plotCards.filter((p) => Boolean(p.src));
  const missingEvalPlots = plotCards.some((p) => !p.src);

  return (
    <div className="space-y-7">
      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
        <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm">
          <div className="text-sm font-medium text-slate-500">Validated Images (4 Crops)</div>
          <div className="text-3xl font-bold text-slate-900 mt-1.5">{eda.total_images.toLocaleString()}</div>
          <div className="text-sm text-emerald-700 mt-1.5 font-medium">
            {eda.num_classes} classes · {eda.corrupt_images} corrupt files
          </div>
        </div>

        <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm">
          <div className="text-sm font-medium text-slate-500">Stratified Split</div>
          <div className="text-3xl font-bold text-slate-900 mt-1.5">70 / 15 / 15</div>
          <div className="text-sm text-slate-600 mt-1.5">
            {eda.splits.train.toLocaleString()} train · {eda.splits.val.toLocaleString()} val · {eda.splits.test.toLocaleString()} test
          </div>
        </div>

        <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm">
          <div className="text-sm font-medium text-slate-500">
            {bestStats ? `Best Test Accuracy (${bestModel})` : `Peak Val Accuracy (${bestValArch || "-"})`}
          </div>
          <div className="text-3xl font-bold text-emerald-700 mt-1.5">
            {bestStats
              ? `${(bestStats.test_accuracy * 100).toFixed(2)}%`
              : bestValAcc !== null
              ? `${(bestValAcc * 100).toFixed(2)}%`
              : "Pending"}
          </div>
          <div className="text-sm text-slate-600 mt-1.5">
            Macro-F1:{" "}
            {bestStats
              ? bestStats.test_macro_f1.toFixed(4)
              : bestValF1 !== null
              ? bestValF1.toFixed(4)
              : "-"}
          </div>
        </div>

        <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm">
          <div className="text-sm font-medium text-slate-500">
            {bestStats ? "Calibration Error (ECE)" : "Trained Models"}
          </div>
          <div className="text-3xl font-bold text-slate-900 mt-1.5">
            {bestStats ? bestStats.ece.toFixed(4) : `${Object.keys(trainModels).length} Ready`}
          </div>
          <div className="text-sm text-slate-600 mt-1.5">
            {bestStats
              ? `Entropy (OK / Err): ${bestStats.mean_entropy_correct} / ${bestStats.mean_entropy_incorrect}`
              : "Run ml.evaluate for test ECE & stress-tests"}
          </div>
        </div>
      </div>

      {/* Training Summary Table when evaluation hasn't run yet */}
      {Object.keys(models).length === 0 && Object.keys(trainModels).length > 0 && (
        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6">
          <h2 className="text-lg font-semibold text-slate-900 mb-3">
            Trained Baseline Models (Validation Summary)
          </h2>
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="bg-slate-50 text-xs uppercase text-slate-600">
                <tr>
                  <th className="px-4 py-3">Architecture</th>
                  <th className="px-4 py-3">Parameters</th>
                  <th className="px-4 py-3">Train Time</th>
                  <th className="px-4 py-3">Best Epoch</th>
                  <th className="px-4 py-3">Best Val Accuracy</th>
                  <th className="px-4 py-3">Best Val Macro-F1</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {Object.entries(trainModels).map(([arch, m]) => {
                  const peakAcc = m.history?.val_acc?.length ? Math.max(...m.history.val_acc) : 0;
                  return (
                    <tr key={arch} className={arch === bestValArch ? "bg-emerald-50/40" : ""}>
                      <td className="px-4 py-3.5 font-semibold text-slate-900">{arch}</td>
                      <td className="px-4 py-3.5 text-slate-700">{(m.params / 1e6).toFixed(2)}M</td>
                      <td className="px-4 py-3.5 text-slate-700">{m.training_seconds}s</td>
                      <td className="px-4 py-3.5 text-slate-700">Epoch {m.best_epoch} / 5</td>
                      <td className="px-4 py-3.5 font-semibold text-emerald-700">{(peakAcc * 100).toFixed(2)}%</td>
                      <td className="px-4 py-3.5 font-medium text-slate-800">{m.best_val_macro_f1.toFixed(4)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Full Evaluation Model Architecture Comparison */}
      {Object.keys(models).length > 0 && (
        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6">
          <h2 className="text-lg font-semibold text-slate-900 mb-3">
            Architecture Benchmark Comparison (Held-Out Test Set: {evaluation.test_samples.toLocaleString()} Images)
          </h2>
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="bg-slate-50 text-xs uppercase text-slate-600">
                <tr>
                  <th className="px-4 py-3">Architecture</th>
                  <th className="px-4 py-3">Parameters</th>
                  <th className="px-4 py-3">Train Time</th>
                  <th className="px-4 py-3">Test Accuracy</th>
                  <th className="px-4 py-3">Macro-F1</th>
                  <th className="px-4 py-3">ECE ↓</th>
                  <th className="px-4 py-3">Mean Entropy (OK / Err)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {Object.entries(models).map(([arch, m]) => (
                  <tr key={arch} className={arch === bestModel ? "bg-emerald-50/40" : ""}>
                    <td className="px-4 py-3.5 font-semibold text-slate-900">
                      {arch}
                      {arch === bestModel && (
                        <span className="ml-2 text-xs px-2.5 py-0.5 rounded-full bg-emerald-100 text-emerald-800">
                          Selected
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-3.5 text-slate-700">{(m.params / 1e6).toFixed(2)}M</td>
                    <td className="px-4 py-3.5 text-slate-700">{m.training_seconds ? `${m.training_seconds}s` : "-"}</td>
                    <td className="px-4 py-3.5 font-semibold text-emerald-700">{(m.test_accuracy * 100).toFixed(2)}%</td>
                    <td className="px-4 py-3.5 font-medium text-slate-800">{m.test_macro_f1.toFixed(4)}</td>
                    <td className="px-4 py-3.5 text-slate-700">{m.ece.toFixed(4)}</td>
                    <td className="px-4 py-3.5 text-slate-700">
                      {m.mean_entropy_correct.toFixed(3)} / {m.mean_entropy_incorrect.toFixed(3)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Robustness Table */}
      {conditions.length > 0 && (
        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6">
          <h2 className="text-lg font-semibold text-slate-900 mb-1">
            Model Reliability & Generalization Stress-Test
          </h2>
          <p className="text-sm text-slate-500 mb-4">
            Accuracy and Macro-F1 evaluated on the held-out test set under synthetic lighting, exposure, color shift, and camera blur degradations.
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="bg-slate-50 text-xs uppercase text-slate-600">
                <tr>
                  <th className="px-4 py-3">Condition</th>
                  {Object.keys(robustness).map((arch) => (
                    <th key={arch} className="px-4 py-3">{arch} (Acc / F1)</th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {conditions.map((cond) => (
                  <tr key={cond}>
                    <td className="px-4 py-3 font-medium text-slate-800 capitalize">
                      {cond.replace("_", " ")}
                    </td>
                    {Object.keys(robustness).map((arch) => {
                      const entry = robustness[arch][cond];
                      return (
                        <td key={arch} className="px-4 py-3 text-slate-700">
                          <strong>{(entry.accuracy * 100).toFixed(2)}%</strong>{" "}
                          <span className="text-xs text-slate-500">({entry.macro_f1.toFixed(3)})</span>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {missingEvalPlots && (
        <div className="bg-amber-50/70 border border-amber-200 rounded-2xl px-5 py-4 flex items-start gap-3 text-sm text-amber-900">
          <Info className="h-5 w-5 text-amber-600 shrink-0 mt-0.5" />
          <div>
            <strong>Test-set charts pending:</strong> Run{" "}
            <code className="px-1.5 py-0.5 rounded bg-amber-100 font-mono text-xs">
              .venv\Scripts\python.exe -u -m ml.evaluate
            </code>{" "}
            to generate the robustness stress-test chart, ECE calibration metrics, and confusion matrices.
          </div>
        </div>
      )}

      {/* Large Single-Column Plots Gallery */}
      <div className="space-y-6">
        {availablePlots.map((item) => (
          <div key={item.title} className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6">
            <div className="flex flex-wrap items-start justify-between gap-3 mb-4">
              <div>
                <h3 className="text-lg font-semibold text-slate-900">{item.title}</h3>
                <p className="text-sm text-slate-500 mt-0.5">{item.subtitle}</p>
              </div>
              <button
                onClick={() => setZoomedPlot(item)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-200 hover:border-emerald-400 hover:bg-emerald-50/50 text-xs font-medium text-slate-700 transition cursor-pointer"
              >
                <Maximize2 className="h-3.5 w-3.5" />
                Expand Fullscreen
              </button>
            </div>
            <div
              onClick={() => setZoomedPlot(item)}
              className="cursor-zoom-in rounded-xl border border-slate-100 bg-white overflow-hidden flex justify-center p-2"
            >
              <img
                src={item.src}
                alt={item.title}
                className="w-full max-w-5xl max-h-[680px] object-contain"
              />
            </div>
          </div>
        ))}
      </div>

      {/* Fullscreen Lightbox Modal */}
      {zoomedPlot && (
        <div
          onClick={() => setZoomedPlot(null)}
          className="fixed inset-0 z-50 bg-slate-950/80 backdrop-blur-xs flex items-center justify-center p-4 sm:p-8"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="bg-white rounded-2xl max-w-6xl w-full max-h-[92vh] flex flex-col shadow-2xl overflow-hidden"
          >
            <div className="px-6 py-4 border-b border-slate-200 flex items-center justify-between gap-4">
              <div>
                <h3 className="text-lg font-semibold text-slate-900">{zoomedPlot.title}</h3>
                <p className="text-xs text-slate-500">{zoomedPlot.subtitle}</p>
              </div>
              <button
                onClick={() => setZoomedPlot(null)}
                className="p-2 rounded-lg hover:bg-slate-100 text-slate-600 cursor-pointer"
                aria-label="Close expanded chart"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            <div className="p-4 overflow-auto flex justify-center bg-slate-50">
              <img
                src={zoomedPlot.src}
                alt={zoomedPlot.title}
                className="max-w-full max-h-[78vh] object-contain"
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
