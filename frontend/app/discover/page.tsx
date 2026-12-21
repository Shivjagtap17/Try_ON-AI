"use client";

import { useCallback, useEffect, useState } from "react";
import { ChevronLeft, ChevronRight, Search, SlidersHorizontal } from "lucide-react";
import { api, CatalogPage } from "@/services/api";
import { ProductCard } from "@/components/ProductCard";

export default function DiscoverPage() {
  const [query, setQuery] = useState("");
  const [gender, setGender] = useState("All");
  const [category, setCategory] = useState("All");
  const [colour, setColour] = useState("All");
  const [usage, setUsage] = useState("All");
  const [page, setPage] = useState(1);

  const [data, setData] = useState<CatalogPage | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadCatalog = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.listProducts({
        q: query,
        gender,
        article_type: category,
        base_colour: colour,
        usage,
        page,
        page_size: 20,
      });
      setData(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load catalogue");
    } finally {
      setLoading(false);
    }
  }, [query, gender, category, colour, usage, page]);

  useEffect(() => {
    void loadCatalog();
  }, [loadCatalog]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold text-white">Discover Fashion Catalogue</h1>
          <p className="text-sm text-gray-400">
            Browse real catalogued products, save favourites, or launch AI similarity and outfit styling from any item.
          </p>
        </div>
        {data && (
          <span className="text-xs text-gray-400">
            Showing {data.items.length} of {data.total.toLocaleString()} items
          </span>
        )}
      </div>

      {/* Filters */}
      <div className="grid gap-3 rounded-2xl border border-white/10 bg-[#121620] p-4 sm:grid-cols-2 lg:grid-cols-6">
        <div className="relative lg:col-span-2">
          <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-gray-400" />
          <input
            type="text"
            value={query}
            onChange={(e) => {
              setPage(1);
              setQuery(e.target.value);
            }}
            placeholder="Search shirts, navy, sneakers..."
            className="w-full rounded-xl border border-white/10 bg-[#0b0d12] py-2 pl-9 pr-3 text-sm text-white placeholder-gray-500 focus:border-amber-400 focus:outline-none"
          />
        </div>

        <select
          value={gender}
          onChange={(e) => {
            setPage(1);
            setGender(e.target.value);
          }}
          className="rounded-xl border border-white/10 bg-[#0b0d12] px-3 py-2 text-sm text-white"
        >
          <option value="All">All Genders</option>
          {(data?.facets.genders || []).map((g) => (
            <option key={g} value={g}>
              {g}
            </option>
          ))}
        </select>

        <select
          value={category}
          onChange={(e) => {
            setPage(1);
            setCategory(e.target.value);
          }}
          className="rounded-xl border border-white/10 bg-[#0b0d12] px-3 py-2 text-sm text-white"
        >
          <option value="All">All Categories</option>
          {(data?.facets.article_types || []).map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>

        <select
          value={colour}
          onChange={(e) => {
            setPage(1);
            setColour(e.target.value);
          }}
          className="rounded-xl border border-white/10 bg-[#0b0d12] px-3 py-2 text-sm text-white"
        >
          <option value="All">All Colours</option>
          {(data?.facets.colours || []).map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>

        <select
          value={usage}
          onChange={(e) => {
            setPage(1);
            setUsage(e.target.value);
          }}
          className="rounded-xl border border-white/10 bg-[#0b0d12] px-3 py-2 text-sm text-white"
        >
          <option value="All">All Styles</option>
          {(data?.facets.usages || []).map((u) => (
            <option key={u} value={u}>
              {u}
            </option>
          ))}
        </select>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-200">
          {error}
        </div>
      )}

      {loading ? (
        <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {Array.from({ length: 8 }).map((_, idx) => (
            <div key={idx} className="h-80 animate-pulse rounded-2xl bg-white/5" />
          ))}
        </div>
      ) : data && data.items.length === 0 ? (
        <div className="flex flex-col items-center justify-center rounded-2xl border border-white/10 bg-[#121620] py-16 text-center">
          <SlidersHorizontal className="mb-3 h-8 w-8 text-gray-500" />
          <p className="text-base font-medium text-white">No products match your filters</p>
          <p className="mt-1 text-sm text-gray-400">Try clearing one or more filters.</p>
        </div>
      ) : (
        <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {(data?.items || []).map((product) => (
            <ProductCard key={product.id} product={product} />
          ))}
        </div>
      )}

      {/* Pagination */}
      {data && data.total > data.page_size && (
        <div className="flex items-center justify-center gap-4 pt-2">
          <button
            type="button"
            disabled={page <= 1}
            onClick={() => setPage((p) => Math.max(1, p - 1))}
            className="inline-flex items-center gap-1 rounded-xl border border-white/10 bg-[#121620] px-4 py-2 text-sm text-white disabled:opacity-40"
          >
            <ChevronLeft className="h-4 w-4" /> Prev
          </button>
          <span className="text-sm text-gray-300">
            Page {page} of {Math.ceil(data.total / data.page_size)}
          </span>
          <button
            type="button"
            disabled={page * data.page_size >= data.total}
            onClick={() => setPage((p) => p + 1)}
            className="inline-flex items-center gap-1 rounded-xl border border-white/10 bg-[#121620] px-4 py-2 text-sm text-white disabled:opacity-40"
          >
            Next <ChevronRight className="h-4 w-4" />
          </button>
        </div>
      )}
    </div>
  );
}
