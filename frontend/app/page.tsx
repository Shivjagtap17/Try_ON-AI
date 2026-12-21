"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowRight, Box, Compass, Layers, Sparkles, Upload } from "lucide-react";
import { api, SimilarResult } from "@/services/api";
import { ProductCard } from "@/components/ProductCard";
import { useAuth } from "@/components/AuthProvider";

export default function HomePage() {
  const { user } = useAuth();
  const [health, setHealth] = useState<{
    status: string;
    vector_index_ready: boolean;
    indexed_products: number;
  } | null>(null);
  const [feed, setFeed] = useState<SimilarResult[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    Promise.all([api.health(), api.personalizedFeed(8)])
      .then(([h, recs]) => {
        if (!active) return;
        setHealth(h);
        setFeed(recs);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Backend API unavailable");
      });
    return () => {
      active = false;
    };
  }, [user]);

  return (
    <div className="space-y-10">
      {/* Hero Banner */}
      <section className="relative overflow-hidden rounded-3xl border border-white/10 bg-gradient-to-br from-[#141926] via-[#10141e] to-[#0b0d12] p-8 sm:p-12">
        <div className="max-w-3xl space-y-5">
          <div className="inline-flex items-center gap-2 rounded-full border border-amber-400/30 bg-amber-400/10 px-3 py-1 text-xs font-medium text-amber-300">
            <Sparkles className="h-3.5 w-3.5" />
            Phase 1 Active • CLIP ViT-B/32 + ResNet50 + FAISS Engine
          </div>
          <h1 className="text-3xl font-bold tracking-tight text-white sm:text-5xl">
            Your AI Personal Stylist &amp; Virtual Fashion Platform
          </h1>
          <p className="text-base leading-relaxed text-gray-300 sm:text-lg">
            Upload any garment photograph or browse the catalogue to discover visually similar pieces,
            receive colour-harmonized matching outfits, and tailor recommendations to your personal style profile.
          </p>
          <div className="flex flex-wrap gap-3 pt-2">
            <Link
              href="/recommendations"
              className="inline-flex items-center gap-2 rounded-xl bg-amber-400 px-5 py-3 text-sm font-semibold text-black transition hover:bg-amber-300"
            >
              <Upload className="h-4 w-4" />
              Upload Clothing Photo
            </Link>
            <Link
              href="/discover"
              className="inline-flex items-center gap-2 rounded-xl border border-white/15 bg-white/5 px-5 py-3 text-sm font-semibold text-white transition hover:bg-white/10"
            >
              <Compass className="h-4 w-4" />
              Explore Catalogue
            </Link>
          </div>
        </div>
      </section>

      {/* Platform Telemetry & Quick Modules */}
      <section className="grid gap-4 sm:grid-cols-3">
        <div className="rounded-2xl border border-white/10 bg-[#121620] p-5">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-gray-400">
            <span>Indexed Fashion Catalogue</span>
            <Sparkles className="h-4 w-4 text-amber-400" />
          </div>
          <p className="mt-3 text-3xl font-bold text-white">
            {health ? health.indexed_products.toLocaleString() : "—"}
          </p>
          <p className="mt-1 text-xs text-gray-400">
            {health?.vector_index_ready ? "FAISS cosine index online" : "Waiting for index"}
          </p>
        </div>

        <Link
          href="/recommendations?tab=outfits"
          className="rounded-2xl border border-white/10 bg-[#121620] p-5 transition hover:border-amber-400/40"
        >
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-gray-400">
            <span>Outfit Compatibility</span>
            <Layers className="h-4 w-4 text-emerald-400" />
          </div>
          <p className="mt-3 text-lg font-semibold text-white">Complete-the-Look Engine</p>
          <p className="mt-1 text-xs text-gray-400">
            Pairs tops, bottoms, footwear, outerwear &amp; accessories via CIELAB colour harmony + style rules.
          </p>
        </Link>

        <Link
          href="/avatar"
          className="rounded-2xl border border-white/10 bg-[#121620] p-5 transition hover:border-amber-400/40"
        >
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-gray-400">
            <span>3D Avatar Studio</span>
            <Box className="h-4 w-4 text-sky-400" />
          </div>
          <p className="mt-3 text-lg font-semibold text-white">Phase C Pipeline Ready</p>
          <p className="mt-1 text-xs text-gray-400">
            Multi-view human reconstruction &amp; interactive Three.js viewer coming in Phase C.
          </p>
        </Link>
      </section>

      {error && (
        <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-200">
          {error} — Ensure the FastAPI backend is running on port 8000.
        </div>
      )}

      {/* Personalized Fashion Dashboard Feed */}
      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-xl font-semibold text-white">
              {user ? `Curated For @${user.username}` : "Featured Fashion Picks"}
            </h2>
            <p className="text-sm text-gray-400">
              {user
                ? "Ranked using your preferred categories, favourite colours, styles, and likes."
                : "Sign in on My Profile to personalize rankings with your preferences and feedback."}
            </p>
          </div>
          <Link
            href="/discover"
            className="inline-flex items-center gap-1 text-sm font-medium text-amber-300 hover:text-amber-200"
          >
            View all <ArrowRight className="h-4 w-4" />
          </Link>
        </div>

        <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {feed.map((item) => (
            <ProductCard
              key={item.product.id}
              product={item.product}
              reasons={item.reasons}
            />
          ))}
        </div>
      </section>
    </div>
  );
}
