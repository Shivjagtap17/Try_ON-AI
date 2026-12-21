"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { Bookmark } from "lucide-react";
import { api, Product } from "@/services/api";
import { ProductCard } from "@/components/ProductCard";
import { useAuth } from "@/components/AuthProvider";

export default function WardrobePage() {
  const { user, state } = useAuth();
  const [saved, setSaved] = useState<Product[]>([]);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!user) {
      setSaved([]);
      return;
    }
    setLoading(true);
    api
      .getSaved()
      .then(setSaved)
      .finally(() => setLoading(false));
  }, [user, state.saved_ids.length]);

  if (!user) {
    return (
      <div className="rounded-2xl border border-white/10 bg-[#121620] p-10 text-center">
        <Bookmark className="mx-auto mb-3 h-10 w-10 text-amber-400" />
        <h1 className="text-xl font-bold text-white">My Wardrobe</h1>
        <p className="mt-2 text-sm text-gray-400">
          Sign in on My Profile to save garments, rate recommendations, and curate your personal wardrobe.
        </p>
        <Link
          href="/profile"
          className="mt-5 inline-block rounded-xl bg-amber-400 px-5 py-2.5 text-sm font-semibold text-black"
        >
          Go to My Profile
        </Link>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">My Wardrobe &amp; Saved Products</h1>
        <p className="text-sm text-gray-400">
          {saved.length} saved item(s) • Click &ldquo;Match Outfit&rdquo; on any saved item to style it.
        </p>
      </div>

      {loading ? (
        <p className="text-sm text-gray-400">Loading saved wardrobe...</p>
      ) : saved.length === 0 ? (
        <div className="rounded-2xl border border-white/10 bg-[#121620] p-10 text-center">
          <p className="text-sm text-gray-300">Your wardrobe is empty right now.</p>
          <Link
            href="/discover"
            className="mt-4 inline-block rounded-xl bg-amber-400 px-4 py-2 text-sm font-semibold text-black"
          >
            Browse Catalogue
          </Link>
        </div>
      ) : (
        <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {saved.map((p) => (
            <ProductCard key={p.id} product={p} />
          ))}
        </div>
      )}
    </div>
  );
}
