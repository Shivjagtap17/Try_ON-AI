export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export interface User {
  id: number;
  email: string;
  username: string;
  full_name: string;
  created_at: string;
}

export interface UserPreference {
  preferred_categories: string[];
  favourite_colours: string[];
  preferred_styles: string[];
  gender_preference: string;
}

export interface Product {
  id: number;
  external_id: string;
  name: string;
  gender: string;
  master_category: string;
  sub_category: string;
  article_type: string;
  base_colour: string;
  season: string;
  year: number | null;
  usage: string;
  image_url: string;
  dominant_hex: string;
  attributes: Record<string, unknown>;
}

export interface CatalogPage {
  items: Product[];
  total: number;
  page: number;
  page_size: number;
  facets: Record<string, string[]>;
}

export interface DetectedAttributes {
  article_type: string;
  sub_category: string;
  master_category: string;
  category_confidence: number;
  base_colour: string;
  secondary_colour?: string | null;
  dominant_hex: string;
  palette_hexes: string[];
  usage: string;
  usage_confidence: number;
  season: string;
  pattern: string;
  gender: string;
}

export interface SimilarResult {
  product: Product;
  similarity_score: number;
  personalized_score: number;
  reasons: string[];
}

export interface SimilarSearchResponse {
  query_attributes: DetectedAttributes;
  query_image_url?: string | null;
  backend_used: string;
  results: SimilarResult[];
}

export interface OutfitItem {
  product: Product;
  slot: string;
  compatibility_score: number;
  personalized_score: number;
  reasons: string[];
}

export interface MatchingOutfitResponse {
  anchor_attributes: DetectedAttributes;
  anchor_product?: Product | null;
  query_image_url?: string | null;
  outfit_slots: Record<string, OutfitItem[]>;
  styling_summary: string;
}

export interface InteractionState {
  saved_ids: number[];
  liked_ids: number[];
  disliked_ids: number[];
}

export interface ViewValidation {
  view: string;
  passed: boolean;
  score: number;
  resolution: number[];
  brightness: number;
  sharpness: number;
  foreground_ratio: number;
  full_body_visible: boolean;
  issues: string[];
  guidance: string[];
}

export interface MultiViewValidationResponse {
  all_passed: boolean;
  views: Record<string, ViewValidation>;
}

export interface AvatarRecordOut {
  id: number;
  name: string;
  model_backend: string;
  glb_url: string;
  obj_url: string;
  measurements: Record<string, number>;
  reconstruction_confidence: number;
  metadata: Record<string, unknown>;
  created_at: string;
}

export interface MGNSubject {
  part: string;
  subject_id: string;
  gender: string;
  betas: number[];
  garments: string[];
  has_scan: boolean;
  has_smpl_registered: boolean;
  has_textures: boolean;
  has_segmentation: boolean;
  scan_label_counts: Record<string, number>;
  license_notice: string;
}

export interface MGNExportManifest {
  part: string;
  subject_id: string;
  body_glb_url: string | null;
  garment_glb_urls: Record<string, string>;
  registration: Record<string, unknown>;
  license_notice: string;
}

export function mediaUrl(path?: string | null): string {
  if (!path) return "";
  if (path.startsWith("http")) return path;
  return `${API_BASE}${path}`;
}

export function getToken(): string | null {
  if (typeof window === "undefined") return null;
  return localStorage.getItem("tryon_token");
}

export function setToken(token: string | null): void {
  if (typeof window === "undefined") return;
  if (token) localStorage.setItem("tryon_token", token);
  else localStorage.removeItem("tryon_token");
}

async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const token = getToken();
  const headers = new Headers(init.headers);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (!(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const res = await fetch(`${API_BASE}${path}`, { ...init, headers });
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      msg = err.detail || msg;
    } catch {
      // ignore non-json error
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => apiFetch<{ status: string; vector_index_ready: boolean; indexed_products: number }>("/api/health"),

  register: (payload: { email: string; username: string; password: string; full_name?: string }) =>
    apiFetch<{ access_token: string; user: User }>("/api/auth/register", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  login: (payload: { username_or_email: string; password: string }) =>
    apiFetch<{ access_token: string; user: User }>("/api/auth/login", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  me: () => apiFetch<User>("/api/auth/me"),

  getPreferences: () => apiFetch<UserPreference>("/api/users/preferences"),
  updatePreferences: (prefs: UserPreference) =>
    apiFetch<UserPreference>("/api/users/preferences", {
      method: "PUT",
      body: JSON.stringify(prefs),
    }),

  getSaved: () => apiFetch<Product[]>("/api/users/saved"),
  saveProduct: (id: number) => apiFetch<{ saved: boolean }>(`/api/users/saved/${id}`, { method: "POST" }),
  unsaveProduct: (id: number) => apiFetch<{ saved: boolean }>(`/api/users/saved/${id}`, { method: "DELETE" }),
  interact: (product_id: number, sentiment: "like" | "dislike" | "clear") =>
    apiFetch<{ product_id: number; sentiment: string | null }>("/api/users/interactions", {
      method: "POST",
      body: JSON.stringify({ product_id, sentiment }),
    }),
  getUserState: () => apiFetch<InteractionState>("/api/users/state"),

  listProducts: (params: Record<string, string | number | undefined>) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "" && v !== "All") qs.set(k, String(v));
    });
    return apiFetch<CatalogPage>(`/api/products?${qs.toString()}`);
  },

  getProduct: (id: number) => apiFetch<Product>(`/api/products/${id}`),

  similarByUpload: (file: File, backend = "hybrid", top_k = 12) => {
    const form = new FormData();
    form.append("file", file);
    return apiFetch<SimilarSearchResponse>(
      `/api/recommendations/similar/upload?backend=${backend}&top_k=${top_k}`,
      { method: "POST", body: form }
    );
  },

  similarByProduct: (id: number, backend = "hybrid", top_k = 12) =>
    apiFetch<SimilarSearchResponse>(
      `/api/recommendations/similar/${id}?backend=${backend}&top_k=${top_k}`
    ),

  outfitsByUpload: (file: File, items_per_slot = 4) => {
    const form = new FormData();
    form.append("file", file);
    return apiFetch<MatchingOutfitResponse>(
      `/api/recommendations/outfits/upload?items_per_slot=${items_per_slot}`,
      { method: "POST", body: form }
    );
  },

  outfitsByProduct: (id: number, items_per_slot = 4) =>
    apiFetch<MatchingOutfitResponse>(
      `/api/recommendations/outfits/${id}?items_per_slot=${items_per_slot}`
    ),

  personalizedFeed: (limit = 12) =>
    apiFetch<SimilarResult[]>(`/api/recommendations/personalized?limit=${limit}`),

  validateAvatarViews: (front: File, side: File, back: File) => {
    const form = new FormData();
    form.append("front", front);
    form.append("side", side);
    form.append("back", back);
    return apiFetch<MultiViewValidationResponse>("/api/avatar/validate", {
      method: "POST",
      body: form,
    });
  },

  generateAvatar: (
    front: File,
    side: File,
    back: File,
    name: string,
    targetHeightCm?: number,
    allowWarnings = true
  ) => {
    const form = new FormData();
    form.append("front", front);
    form.append("side", side);
    form.append("back", back);
    form.append("name", name);
    if (targetHeightCm && targetHeightCm > 80) {
      form.append("target_height_cm", String(targetHeightCm));
    }
    form.append("allow_warnings", String(allowWarnings));
    return apiFetch<AvatarRecordOut>("/api/avatar/generate", {
      method: "POST",
      body: form,
    });
  },

  listAvatars: () => apiFetch<AvatarRecordOut[]>("/api/avatar/list"),

  listMgnSubjects: (limitPerPart = 12) =>
    apiFetch<MGNSubject[]>(`/api/avatar/mgn/subjects?limit_per_part=${limitPerPart}`),

  exportMgnSubject: (part: string, subjectId: string) =>
    apiFetch<MGNExportManifest>(`/api/avatar/mgn/export/${part}/${subjectId}`, {
      method: "POST",
    }),
};
