"use client";

import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  Box,
  CheckCircle2,
  Download,
  FolderOpen,
  Layers,
  RotateCcw,
  ShieldAlert,
  Sparkles,
  Sun,
  Upload,
} from "lucide-react";
import {
  api,
  AvatarRecordOut,
  mediaUrl,
  MGNExportManifest,
  MGNSubject,
  MultiViewValidationResponse,
} from "@/services/api";
import { AvatarCanvas, CameraPreset, LightingPreset } from "@/components/AvatarCanvas";
import { useAuth } from "@/components/AuthProvider";

type ViewKey = "front" | "side" | "back";

export default function AvatarStudioPage() {
  const { user } = useAuth();
  const [studioTab, setStudioTab] = useState<"generator" | "mgn">("generator");

  // Multi-view files & previews
  const [files, setFiles] = useState<Record<ViewKey, File | null>>({
    front: null,
    side: null,
    back: null,
  });
  const [previews, setPreviews] = useState<Record<ViewKey, string | null>>({
    front: null,
    side: null,
    back: null,
  });
  const [avatarName, setAvatarName] = useState("My Studio Avatar");
  const [targetHeightCm, setTargetHeightCm] = useState<string>("");

  const [validation, setValidation] = useState<MultiViewValidationResponse | null>(null);
  const [validating, setValidating] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Saved avatars & active 3D scene state
  const [savedAvatars, setSavedAvatars] = useState<AvatarRecordOut[]>([]);
  const [activeAvatar, setActiveAvatar] = useState<AvatarRecordOut | null>(null);

  // MGN Inspector state
  const [mgnSubjects, setMgnSubjects] = useState<MGNSubject[]>([]);
  const [activeMgn, setActiveMgn] = useState<MGNExportManifest | null>(null);
  const [enabledGarments, setEnabledGarments] = useState<Record<string, boolean>>({});
  const [mgnLoading, setMgnLoading] = useState(false);

  // 3D Viewer controls
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>("reset");
  const [cameraTriggerId, setCameraTriggerId] = useState(0);
  const [lightingPreset, setLightingPreset] = useState<LightingPreset>("studio");

  const triggerCamera = (preset: CameraPreset) => {
    setCameraPreset(preset);
    setCameraTriggerId((n) => n + 1);
  };

  const loadSavedAndMgn = useCallback(async () => {
    try {
      const [avs, subs] = await Promise.all([api.listAvatars(), api.listMgnSubjects(10)]);
      setSavedAvatars(avs);
      if (avs.length > 0 && !activeAvatar && !activeMgn) {
        setActiveAvatar(avs[0]);
      }
      setMgnSubjects(subs);
    } catch {
      // ignore initial offline error
    }
  }, [activeAvatar, activeMgn]);

  useEffect(() => {
    void loadSavedAndMgn();
  }, [user, loadSavedAndMgn]);

  const handleFileChange = (view: ViewKey, file: File | null) => {
    setFiles((prev) => ({ ...prev, [view]: file }));
    setPreviews((prev) => ({ ...prev, [view]: file ? URL.createObjectURL(file) : null }));
    setValidation(null);
    setError(null);
  };

  const handleValidate = async () => {
    if (!files.front || !files.side || !files.back) {
      setError("Please upload Front, Side, and Back full-body photographs first.");
      return;
    }
    setValidating(true);
    setError(null);
    try {
      const res = await api.validateAvatarViews(files.front, files.side, files.back);
      setValidation(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Validation failed");
    } finally {
      setValidating(false);
    }
  };

  const handleGenerate = async () => {
    if (!files.front || !files.side || !files.back) {
      setError("Please upload Front, Side, and Back full-body photographs first.");
      return;
    }
    setGenerating(true);
    setError(null);
    try {
      const hVal = targetHeightCm.trim() ? Number(targetHeightCm) : undefined;
      const created = await api.generateAvatar(
        files.front,
        files.side,
        files.back,
        avatarName,
        hVal,
        true
      );
      setActiveMgn(null);
      setActiveAvatar(created);
      setSavedAvatars((prev) => [created, ...prev]);
      triggerCamera("front");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Avatar generation failed");
    } finally {
      setGenerating(false);
    }
  };

  const handleLoadMgnSubject = async (sub: MGNSubject) => {
    setMgnLoading(true);
    setError(null);
    try {
      const manifest = await api.exportMgnSubject(sub.part, sub.subject_id);
      setActiveAvatar(null);
      setActiveMgn(manifest);
      const flags: Record<string, boolean> = {};
      Object.keys(manifest.garment_glb_urls).forEach((k) => {
        flags[k] = true;
      });
      setEnabledGarments(flags);
      triggerCamera("front");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load MGN 3D subject");
    } finally {
      setMgnLoading(false);
    }
  };

  // Compute active 3D scene URLs (Avatar OR MGN Subject)
  const viewerBodyUrl = activeMgn
    ? activeMgn.body_glb_url
      ? mediaUrl(activeMgn.body_glb_url)
      : null
    : activeAvatar
      ? mediaUrl(activeAvatar.glb_url)
      : null;

  const viewerGarmentUrls = activeMgn
    ? Object.entries(activeMgn.garment_glb_urls)
        .filter(([k]) => enabledGarments[k])
        .map(([, u]) => mediaUrl(u))
    : [];

  return (
    <div className="space-y-8">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold text-white">3D Avatar Studio &amp; Body Reconstruction</h1>
          <p className="text-sm text-gray-400">
            Guided multi-view capture (Front, Side, Back), MediaPipe Pose &amp; Segmentation, Anny 3D body fitting, and MGN 3D garment inspection.
          </p>
        </div>

        <div className="flex gap-2 rounded-xl border border-white/10 bg-[#121620] p-1">
          <button
            type="button"
            onClick={() => setStudioTab("generator")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition ${
              studioTab === "generator" ? "bg-amber-400 text-black" : "text-gray-300 hover:text-white"
            }`}
          >
            <Sparkles className="h-3.5 w-3.5" /> Multi-View Avatar Generator
          </button>
          <button
            type="button"
            onClick={() => setStudioTab("mgn")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition ${
              studioTab === "mgn" ? "bg-amber-400 text-black" : "text-gray-300 hover:text-white"
            }`}
          >
            <Layers className="h-3.5 w-3.5" /> MGN 3D Dataset Inspector
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-200">
          {error}
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Left Panel: Guided Capture OR MGN Browser */}
        <div className="space-y-6 lg:col-span-5">
          {studioTab === "generator" ? (
            <div className="space-y-5 rounded-2xl border border-white/10 bg-[#121620] p-5">
              <div>
                <h2 className="text-base font-semibold text-white">1. Guided 3-View Capture</h2>
                <p className="mt-1 text-xs text-gray-400">
                  Stand in a neutral A-pose ~2.5m from the camera in good lighting with full head-to-toe visibility.
                </p>
              </div>

              <div className="grid grid-cols-3 gap-3">
                {(
                  [
                    { key: "front", label: "Front View", hint: "Face camera" },
                    { key: "side", label: "Side View", hint: "90° profile" },
                    { key: "back", label: "Back View", hint: "Face away" },
                  ] as const
                ).map(({ key, label, hint }) => {
                  const vReport = validation?.views[key];
                  return (
                    <label
                      key={key}
                      className="flex cursor-pointer flex-col items-center justify-between rounded-xl border border-dashed border-white/15 bg-[#0b0d12] p-2.5 text-center transition hover:border-amber-400/60"
                    >
                      <input
                        type="file"
                        accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
                        className="hidden"
                        onChange={(e) => handleFileChange(key, e.target.files?.[0] || null)}
                      />
                      {previews[key] ? (
                        <img
                          src={previews[key]!}
                          alt={label}
                          className="mb-2 h-28 w-full rounded-lg object-cover"
                        />
                      ) : (
                        <div className="mb-2 flex h-28 w-full flex-col items-center justify-center rounded-lg bg-white/5 text-gray-400">
                          <Upload className="mb-1 h-5 w-5" />
                          <span className="text-[11px]">{hint}</span>
                        </div>
                      )}
                      <span className="text-xs font-medium text-white">{label}</span>
                      {vReport && (
                        <span
                          className={`mt-1 inline-flex items-center gap-1 text-[10px] font-medium ${
                            vReport.passed ? "text-emerald-400" : "text-amber-300"
                          }`}
                        >
                          {vReport.passed ? (
                            <CheckCircle2 className="h-3 w-3" />
                          ) : (
                            <AlertTriangle className="h-3 w-3" />
                          )}
                          {Math.round(vReport.score * 100)}%
                        </span>
                      )}
                    </label>
                  );
                })}
              </div>

              {validation && (
                <div className="space-y-2 rounded-xl border border-white/10 bg-[#0b0d12] p-3.5 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-white">Image Quality Validation</span>
                    <span className={validation.all_passed ? "text-emerald-400" : "text-amber-300"}>
                      {validation.all_passed ? "All Views Optimal" : "Warnings Detected"}
                    </span>
                  </div>
                  {Object.values(validation.views).map((v) => (
                    <div key={v.view} className="border-t border-white/5 pt-2">
                      <div className="flex justify-between text-gray-300">
                        <span className="font-medium capitalize">{v.view}</span>
                        <span>
                          {v.resolution[0]}×{v.resolution[1]} • Body: {v.full_body_visible ? "Full" : "Partial"}
                        </span>
                      </div>
                      {v.issues.map((iss, idx) => (
                        <p key={idx} className="mt-0.5 text-amber-300">
                          • {iss}
                        </p>
                      ))}
                      {v.guidance.map((g, idx) => (
                        <p key={idx} className="text-gray-400">
                          Tip: {g}
                        </p>
                      ))}
                    </div>
                  ))}
                </div>
              )}

              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label className="mb-1 block text-xs text-gray-400">Avatar Name</label>
                  <input
                    type="text"
                    value={avatarName}
                    onChange={(e) => setAvatarName(e.target.value)}
                    className="w-full rounded-xl border border-white/10 bg-[#0b0d12] px-3 py-2 text-sm text-white"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs text-gray-400">Height Calibration (cm, optional)</label>
                  <input
                    type="number"
                    min={100}
                    max={230}
                    placeholder="e.g. 175"
                    value={targetHeightCm}
                    onChange={(e) => setTargetHeightCm(e.target.value)}
                    className="w-full rounded-xl border border-white/10 bg-[#0b0d12] px-3 py-2 text-sm text-white"
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <button
                  type="button"
                  disabled={validating || generating}
                  onClick={() => void handleValidate()}
                  className="rounded-xl border border-white/15 bg-white/5 py-2.5 text-xs font-semibold text-white transition hover:bg-white/10 disabled:opacity-50"
                >
                  {validating ? "Validating..." : "Validate Photos"}
                </button>
                <button
                  type="button"
                  disabled={generating || validating}
                  onClick={() => void handleGenerate()}
                  className="rounded-xl bg-amber-400 py-2.5 text-xs font-semibold text-black transition hover:bg-amber-300 disabled:opacity-50"
                >
                  {generating ? "Reconstructing 3D..." : "Generate 3D Avatar"}
                </button>
              </div>
            </div>
          ) : (
            <div className="space-y-4 rounded-2xl border border-white/10 bg-[#121620] p-5">
              <div className="flex items-start gap-2.5 rounded-xl border border-amber-400/30 bg-amber-400/10 p-3 text-xs text-amber-200">
                <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
                <span>
                  <strong>Research License Notice:</strong> Multi-Garment Network assets are non-commercial research datasets. Body and garment meshes remain separate GLB entities.
                </span>
              </div>

              <div className="max-h-96 space-y-2 overflow-y-auto pr-1">
                {mgnSubjects.map((sub) => (
                  <button
                    key={`${sub.part}_${sub.subject_id}`}
                    type="button"
                    disabled={mgnLoading}
                    onClick={() => void handleLoadMgnSubject(sub)}
                    className={`flex w-full items-center justify-between rounded-xl border p-3 text-left transition ${
                      activeMgn?.subject_id === sub.subject_id
                        ? "border-amber-400 bg-amber-400/10"
                        : "border-white/10 bg-[#0b0d12] hover:border-white/25"
                    }`}
                  >
                    <div>
                      <p className="text-xs font-semibold text-white">
                        [{sub.part.toUpperCase()}] {sub.subject_id}
                      </p>
                      <p className="mt-0.5 text-[11px] text-gray-400">
                        Garments: {sub.garments.join(", ") || "None"}
                      </p>
                    </div>
                    <span className="rounded-lg bg-white/5 px-2 py-1 text-[10px] text-gray-300">
                      {sub.has_textures ? "Textured" : "Mesh"}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Saved Avatars List */}
          <div className="rounded-2xl border border-white/10 bg-[#121620] p-5">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
                <FolderOpen className="h-4 w-4 text-amber-400" />
                Saved Avatars ({savedAvatars.length})
              </h3>
            </div>
            {savedAvatars.length === 0 ? (
              <p className="text-xs text-gray-400">No saved avatars yet. Generate one above to store and reload it here.</p>
            ) : (
              <div className="max-h-56 space-y-2 overflow-y-auto pr-1">
                {savedAvatars.map((av) => (
                  <button
                    key={av.id}
                    type="button"
                    onClick={() => {
                      setActiveMgn(null);
                      setActiveAvatar(av);
                      triggerCamera("reset");
                    }}
                    className={`flex w-full items-center justify-between rounded-xl border p-3 text-left transition ${
                      activeAvatar?.id === av.id && !activeMgn
                        ? "border-amber-400 bg-amber-400/10"
                        : "border-white/10 bg-[#0b0d12] hover:border-white/25"
                    }`}
                  >
                    <div>
                      <p className="text-xs font-semibold text-white">{av.name}</p>
                      <p className="text-[11px] text-gray-400">
                        Height: {av.measurements.height_cm ?? "—"} cm • Conf:{" "}
                        {Math.round(av.reconstruction_confidence * 100)}%
                      </p>
                    </div>
                    <Box className="h-4 w-4 text-sky-400" />
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Right Panel: Interactive Three.js 3D Viewer & Measurements */}
        <div className="space-y-4 lg:col-span-7">
          {/* Viewer Toolbar */}
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-white/10 bg-[#121620] p-3">
            <div className="flex flex-wrap items-center gap-1.5">
              {(["front", "side", "back"] as const).map((p) => (
                <button
                  key={p}
                  type="button"
                  onClick={() => triggerCamera(p)}
                  className={`rounded-lg px-3 py-1.5 text-xs font-medium capitalize transition ${
                    cameraPreset === p ? "bg-amber-400 text-black" : "bg-white/5 text-gray-300 hover:bg-white/10"
                  }`}
                >
                  {p}
                </button>
              ))}
              <button
                type="button"
                onClick={() => triggerCamera("reset")}
                className="inline-flex items-center gap-1 rounded-lg bg-white/5 px-3 py-1.5 text-xs font-medium text-gray-300 hover:bg-white/10"
              >
                <RotateCcw className="h-3.5 w-3.5" /> Reset
              </button>
            </div>

            <div className="flex items-center gap-1.5">
              <Sun className="h-3.5 w-3.5 text-amber-300" />
              {(["studio", "warm", "cool", "dramatic"] as const).map((lp) => (
                <button
                  key={lp}
                  type="button"
                  onClick={() => setLightingPreset(lp)}
                  className={`rounded-lg px-2.5 py-1 text-[11px] font-medium capitalize ${
                    lightingPreset === lp ? "bg-amber-400/20 text-amber-300" : "bg-white/5 text-gray-400"
                  }`}
                >
                  {lp}
                </button>
              ))}
            </div>
          </div>

          <AvatarCanvas
            bodyGlbUrl={viewerBodyUrl}
            garmentGlbUrls={viewerGarmentUrls}
            cameraPreset={cameraPreset}
            cameraTriggerId={cameraTriggerId}
            lightingPreset={lightingPreset}
          />

          {/* Active Avatar Measurements & Export OR MGN Garment Layer Toggles */}
          {activeMgn ? (
            <div className="space-y-3 rounded-2xl border border-white/10 bg-[#121620] p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-white">
                    MGN Subject: {activeMgn.part.toUpperCase()} / {activeMgn.subject_id}
                  </h3>
                  <p className="text-xs text-gray-400">{activeMgn.license_notice}</p>
                </div>
              </div>
              <div>
                <p className="mb-2 text-xs font-medium uppercase tracking-wider text-gray-400">
                  Toggle Separate Garment Meshes (Decoupled from Body Mesh)
                </p>
                <div className="flex flex-wrap gap-2">
                  {Object.keys(activeMgn.garment_glb_urls).map((gKey) => (
                    <button
                      key={gKey}
                      type="button"
                      onClick={() =>
                        setEnabledGarments((prev) => ({ ...prev, [gKey]: !prev[gKey] }))
                      }
                      className={`rounded-full px-3.5 py-1.5 text-xs font-medium transition ${
                        enabledGarments[gKey]
                          ? "bg-emerald-500/20 text-emerald-300 border border-emerald-400/40"
                          : "bg-white/5 text-gray-400 border border-white/10"
                      }`}
                    >
                      {enabledGarments[gKey] ? "✓ " : "+ "}
                      {gKey}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          ) : activeAvatar ? (
            <div className="space-y-4 rounded-2xl border border-white/10 bg-[#121620] p-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="text-base font-semibold text-white">{activeAvatar.name}</h3>
                  <p className="text-xs text-gray-400">
                    Backend: {activeAvatar.model_backend} • Confidence:{" "}
                    {Math.round(activeAvatar.reconstruction_confidence * 100)}%
                  </p>
                </div>
                <div className="flex gap-2">
                  <a
                    href={mediaUrl(activeAvatar.glb_url)}
                    download
                    className="inline-flex items-center gap-1.5 rounded-xl bg-white/10 px-3.5 py-2 text-xs font-medium text-white hover:bg-white/20"
                  >
                    <Download className="h-3.5 w-3.5" /> GLB
                  </a>
                  <a
                    href={mediaUrl(activeAvatar.obj_url)}
                    download
                    className="inline-flex items-center gap-1.5 rounded-xl bg-white/10 px-3.5 py-2 text-xs font-medium text-white hover:bg-white/20"
                  >
                    <Download className="h-3.5 w-3.5" /> OBJ
                  </a>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                {Object.entries(activeAvatar.measurements).map(([k, v]) => (
                  <div key={k} className="rounded-xl bg-[#0b0d12] p-3">
                    <span className="text-[11px] uppercase tracking-wider text-gray-400">
                      {k.replace(/_/g, " ")}
                    </span>
                    <p className="mt-1 text-base font-semibold text-white">{v}</p>
                  </div>
                ))}
              </div>

              {typeof activeAvatar.metadata?.transparency_note === "string" && (
                <p className="text-xs text-gray-400">{activeAvatar.metadata.transparency_note}</p>
              )}
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
