"use client";

import { useState } from "react";
import Link from "next/link";
import { Bookmark, Layers, Sparkles, ThumbsDown, ThumbsUp } from "lucide-react";
import { mediaUrl, Product } from "@/services/api";
import { useAuth } from "@/components/AuthProvider";

interface ProductCardProps {
  product: Product;
  badge?: string;
  scoreLabel?: string;
  reasons?: string[];
  onFindSimilar?: (product: Product) => void;
  onBuildOutfit?: (product: Product) => void;
}

export function ProductCard({
  product,
  badge,
  scoreLabel,
  reasons,
  onFindSimilar,
  onBuildOutfit,
}: ProductCardProps) {
  const { state, toggleSave, setSentiment } = useAuth();
  const [notice, setNotice] = useState<string | null>(null);

  const isSaved = state.saved_ids.includes(product.id);
  const isLiked = state.liked_ids.includes(product.id);
  const isDisliked = state.disliked_ids.includes(product.id);

  const handleAction = async (fn: () => Promise<void>) => {
    try {
      setNotice(null);
      await fn();
    } catch (e) {
      setNotice(e instanceof Error ? e.message : "Action failed");
    }
  };

  return (
    <div className="group flex flex-col overflow-hidden rounded-2xl border border-white/10 bg-[#121620] transition hover:border-amber-400/40">
      <div className="relative aspect-[4/5] w-full overflow-hidden bg-white">
        <img
          src={mediaUrl(product.image_url)}
          alt={product.name}
          className="h-full w-full object-contain p-3 transition duration-300 group-hover:scale-105"
        />
        {badge && (
          <span className="absolute left-2.5 top-2.5 rounded-full bg-black/80 px-2.5 py-1 text-[11px] font-medium text-amber-300 backdrop-blur">
            {badge}
          </span>
        )}
        {scoreLabel && (
          <span className="absolute right-2.5 top-2.5 rounded-full bg-emerald-950/85 px-2.5 py-1 text-[11px] font-semibold text-emerald-300 backdrop-blur">
            {scoreLabel}
          </span>
        )}
      </div>

      <div className="flex flex-1 flex-col justify-between p-4">
        <div>
          <div className="mb-1.5 flex items-center justify-between gap-2">
            <span className="text-[11px] font-medium uppercase tracking-wider text-amber-300/90">
              {product.article_type}
            </span>
            <span className="flex items-center gap-1.5 text-[11px] text-gray-400">
              <span
                className="inline-block h-2.5 w-2.5 rounded-full border border-white/30"
                style={{ backgroundColor: product.dominant_hex || "#444" }}
              />
              {product.base_colour}
            </span>
          </div>

          <h3 className="line-clamp-2 text-sm font-medium text-white">{product.name}</h3>

          <div className="mt-2 flex flex-wrap gap-1.5 text-[11px] text-gray-300">
            <span className="rounded bg-white/5 px-2 py-0.5">{product.gender}</span>
            <span className="rounded bg-white/5 px-2 py-0.5">{product.usage}</span>
            {product.season && <span className="rounded bg-white/5 px-2 py-0.5">{product.season}</span>}
          </div>

          {reasons && reasons.length > 0 && (
            <ul className="mt-2.5 space-y-1 border-t border-white/5 pt-2 text-[11px] text-gray-400">
              {reasons.slice(0, 2).map((r, i) => (
                <li key={i} className="line-clamp-1">
                  • {r}
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="mt-4 space-y-2">
          <div className="flex items-center justify-between gap-1.5">
            <button
              type="button"
              onClick={() => void handleAction(() => toggleSave(product.id))}
              className={`flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
                isSaved
                  ? "bg-amber-400/20 text-amber-300"
                  : "bg-white/5 text-gray-300 hover:bg-white/10"
              }`}
            >
              <Bookmark className="h-3.5 w-3.5" />
              {isSaved ? "Saved" : "Save"}
            </button>

            <div className="flex items-center gap-1">
              <button
                type="button"
                aria-label="Like product"
                onClick={() => void handleAction(() => setSentiment(product.id, "like"))}
                className={`rounded-lg p-1.5 transition ${
                  isLiked ? "bg-emerald-500/20 text-emerald-300" : "bg-white/5 text-gray-400 hover:text-white"
                }`}
              >
                <ThumbsUp className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                aria-label="Dislike product"
                onClick={() => void handleAction(() => setSentiment(product.id, "dislike"))}
                className={`rounded-lg p-1.5 transition ${
                  isDisliked ? "bg-rose-500/20 text-rose-300" : "bg-white/5 text-gray-400 hover:text-white"
                }`}
              >
                <ThumbsDown className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            {onFindSimilar ? (
              <button
                type="button"
                onClick={() => onFindSimilar(product)}
                className="flex items-center justify-center gap-1 rounded-lg border border-white/10 bg-white/5 px-2 py-1.5 text-[11px] font-medium text-gray-200 hover:border-amber-400/50 hover:text-white"
              >
                <Sparkles className="h-3 w-3" /> Similar
              </button>
            ) : (
              <Link
                href={`/recommendations?productId=${product.id}&tab=similar`}
                className="flex items-center justify-center gap-1 rounded-lg border border-white/10 bg-white/5 px-2 py-1.5 text-[11px] font-medium text-gray-200 hover:border-amber-400/50 hover:text-white"
              >
                <Sparkles className="h-3 w-3" /> Similar
              </Link>
            )}

            {onBuildOutfit ? (
              <button
                type="button"
                onClick={() => onBuildOutfit(product)}
                className="flex items-center justify-center gap-1 rounded-lg bg-amber-500/15 px-2 py-1.5 text-[11px] font-medium text-amber-300 hover:bg-amber-500/25"
              >
                <Layers className="h-3 w-3" /> Match Outfit
              </button>
            ) : (
              <Link
                href={`/recommendations?productId=${product.id}&tab=outfits`}
                className="flex items-center justify-center gap-1 rounded-lg bg-amber-500/15 px-2 py-1.5 text-[11px] font-medium text-amber-300 hover:bg-amber-500/25"
              >
                <Layers className="h-3 w-3" /> Match Outfit
              </Link>
            )}
          </div>

          {notice && <p className="text-[11px] text-amber-300">{notice}</p>}
        </div>
      </div>
    </div>
  );
}
