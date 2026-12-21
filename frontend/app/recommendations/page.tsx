"use client";

import { Suspense, useCallback, useEffect, useState } from "react";
import { useSearchParams } from "next/navigation";
import { Layers, Sparkles, Upload } from "lucide-react";
import {
  api,
  DetectedAttributes,
  MatchingOutfitResponse,
  mediaUrl,
  SimilarSearchResponse,
} from "@/services/api";
import { ProductCard } from "@/components/ProductCard";

function RecommendationsInner() {
  const searchParams = useSearchParams();
  const initialProductId = searchParams.get("productId");
  const initialTab = searchParams.get("tab") === "outfits" ? "outfits" : "similar";

  const [activeTab, setActiveTab] = useState<"similar" | "outfits">(initialTab);
  const [backend, setBackend] = useState<"hybrid" | "clip" | "resnet">("hybrid");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [similarRes, setSimilarRes] = useState<SimilarSearchResponse | null>(null);
  const [outfitRes, setOutfitRes] = useState<MatchingOutfitResponse | null>(null);

  const runForProductId = useCallback(
    async (pid: number, simBackend: "hybrid" | "clip" | "resnet") => {
      setLoading(true);
      setError(null);
      try {
        const [sim, out] = await Promise.all([
          api.similarByProduct(pid, simBackend, 12),
          api.outfitsByProduct(pid, 4),
        ]);
        setSimilarRes(sim);
        setOutfitRes(out);
        setPreviewUrl(mediaUrl(sim.query_image_url));
      } catch (e) {
        setError(e instanceof Error ? e.message : "Failed to compute recommendations");
      } finally {
        setLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    if (initialProductId && Number(initialProductId) > 0) {
      void runForProductId(Number(initialProductId), backend);
    }
  }, [initialProductId, backend, runForProductId]);

  const handleUpload = async (file: File) => {
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setLoading(true);
    setError(null);
    try {
      const [sim, out] = await Promise.all([
        api.similarByUpload(file, backend, 12),
        api.outfitsByUpload(file, 4),
      ]);
      setSimilarRes(sim);
      setOutfitRes(out);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Upload failed");
    } finally {
      setLoading(false);
    }
  };

  const handleBackendChange = async (newBackend: "hybrid" | "clip" | "resnet") => {
    setBackend(newBackend);
    if (selectedFile) {
      setLoading(true);
      try {
        const sim = await api.similarByUpload(selectedFile, newBackend, 12);
        setSimilarRes(sim);
      } catch (e) {
        setError(e instanceof Error ? e.message : "Failed to switch model");
      } finally {
        setLoading(false);
      }
    }
  };

  const attrs: DetectedAttributes | null =
    similarRes?.query_attributes || outfitRes?.anchor_attributes || null;

  return (
    <div className="space-y-8">
      <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold text-white">AI Fashion Recommendations</h1>
          <p className="text-sm text-gray-400">
            Upload a garment photo (JPG, JPEG, PNG, WEBP) or select any product to get visually similar items and full matching outfits.
          </p>
        </div>
      </div>

      {/* Upload & Extracted Attributes Panel */}
      <div className="grid gap-6 lg:grid-cols-3">
        <label className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-white/15 bg-[#121620] p-6 text-center transition hover:border-amber-400/60">
          <input
            type="file"
            accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleUpload(f);
            }}
          />
          {previewUrl ? (
            <img
              src={previewUrl}
              alt="Query garment"
              className="mb-3 h-48 w-48 rounded-xl bg-white object-contain p-2"
            />
          ) : (
            <div className="mb-3 flex h-14 w-14 items-center justify-center rounded-2xl bg-amber-400/15 text-amber-300">
              <Upload className="h-6 w-6" />
            </div>
          )}
          <span className="text-sm font-semibold text-white">
            {previewUrl ? "Click to upload another garment" : "Upload Clothing Photograph"}
          </span>
          <span className="mt-1 text-xs text-gray-400">Supports JPG, JPEG, PNG, WEBP (max 15 MB)</span>
        </label>

        <div className="rounded-2xl border border-white/10 bg-[#121620] p-6 lg:col-span-2">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-amber-300">
            Extracted Visual &amp; Semantic Attributes
          </h2>
          {!attrs ? (
            <p className="mt-4 text-sm text-gray-400">
              Upload a garment image on the left or click &ldquo;Similar&rdquo; / &ldquo;Match Outfit&rdquo; on any item in Discover Fashion.
            </p>
          ) : (
            <div className="mt-4 grid gap-4 sm:grid-cols-3">
              <div className="rounded-xl bg-[#0b0d12] p-3.5">
                <span className="text-xs text-gray-400">Category</span>
                <p className="mt-1 font-semibold text-white">{attrs.article_type}</p>
                <p className="text-xs text-gray-400">
                  {attrs.master_category} / {attrs.sub_category} ({Math.round(attrs.category_confidence * 100)}%)
                </p>
              </div>
              <div className="rounded-xl bg-[#0b0d12] p-3.5">
                <span className="text-xs text-gray-400">Dominant Colour</span>
                <div className="mt-1 flex items-center gap-2">
                  <span
                    className="h-4 w-4 rounded-full border border-white/30"
                    style={{ backgroundColor: attrs.dominant_hex }}
                  />
                  <p className="font-semibold text-white">{attrs.base_colour}</p>
                </div>
                <div className="mt-2 flex gap-1.5">
                  {attrs.palette_hexes.map((hx, idx) => (
                    <span
                      key={idx}
                      title={hx}
                      className="h-3.5 w-3.5 rounded border border-white/20"
                      style={{ backgroundColor: hx }}
                    />
                  ))}
                </div>
              </div>
              <div className="rounded-xl bg-[#0b0d12] p-3.5">
                <span className="text-xs text-gray-400">Style &amp; Fit</span>
                <p className="mt-1 font-semibold text-white">
                  {attrs.usage} • {attrs.gender}
                </p>
                <p className="text-xs text-gray-400">
                  Season: {attrs.season} • Pattern: {attrs.pattern}
                </p>
              </div>
            </div>
          )}
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-200">
          {error}
        </div>
      )}

      {/* Mode Tabs */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-white/10 pb-3">
        <div className="flex gap-2">
          <button
            type="button"
            onClick={() => setActiveTab("similar")}
            className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-sm font-semibold transition ${
              activeTab === "similar"
                ? "bg-amber-400 text-black"
                : "bg-white/5 text-gray-300 hover:bg-white/10"
            }`}
          >
            <Sparkles className="h-4 w-4" />
            Similar Clothing
          </button>
          <button
            type="button"
            onClick={() => setActiveTab("outfits")}
            className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-sm font-semibold transition ${
              activeTab === "outfits"
                ? "bg-amber-400 text-black"
                : "bg-white/5 text-gray-300 hover:bg-white/10"
            }`}
          >
            <Layers className="h-4 w-4" />
            Matching Outfits
          </button>
        </div>

        {activeTab === "similar" && (
          <div className="flex items-center gap-2 text-xs text-gray-300">
            <span>Embedding Model:</span>
            {(["hybrid", "clip", "resnet"] as const).map((b) => (
              <button
                key={b}
                type="button"
                onClick={() => void handleBackendChange(b)}
                className={`rounded-lg px-2.5 py-1 font-medium uppercase ${
                  backend === b ? "bg-amber-400/20 text-amber-300" : "bg-white/5 text-gray-400"
                }`}
              >
                {b === "resnet" ? "ResNet50" : b === "clip" ? "CLIP" : "Hybrid"}
              </button>
            ))}
          </div>
        )}
      </div>

      {loading ? (
        <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {Array.from({ length: 4 }).map((_, idx) => (
            <div key={idx} className="h-80 animate-pulse rounded-2xl bg-white/5" />
          ))}
        </div>
      ) : activeTab === "similar" ? (
        similarRes ? (
          <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
            {similarRes.results.map((item) => (
              <ProductCard
                key={item.product.id}
                product={item.product}
                scoreLabel={`${Math.round(item.similarity_score * 100)}% match`}
                reasons={item.reasons}
              />
            ))}
          </div>
        ) : (
          <p className="text-sm text-gray-400">Upload a garment image to see visually similar products.</p>
        )
      ) : outfitRes ? (
        <div className="space-y-8">
          <div className="rounded-2xl border border-emerald-400/20 bg-emerald-500/10 p-4 text-sm text-emerald-200">
            {outfitRes.styling_summary}
          </div>
          {Object.entries(outfitRes.outfit_slots).map(([slot, items]) => (
            <div key={slot} className="space-y-3">
              <h3 className="text-lg font-semibold capitalize text-white">
                Complementary {slot} ({items.length})
              </h3>
              {items.length === 0 ? (
                <p className="text-xs text-gray-400">No items indexed for {slot} yet.</p>
              ) : (
                <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
                  {items.map((item) => (
                    <ProductCard
                      key={item.product.id}
                      product={item.product}
                      badge={slot}
                      scoreLabel={`${Math.round(item.compatibility_score * 100)}% fit`}
                      reasons={item.reasons}
                    />
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      ) : (
        <p className="text-sm text-gray-400">Upload a garment image to build a complete matching outfit.</p>
      )}
    </div>
  );
}

export default function RecommendationsPage() {
  return (
    <Suspense fallback={<div className="p-8 text-sm text-gray-400">Loading AI studio...</div>}>
      <RecommendationsInner />
    </Suspense>
  );
}
