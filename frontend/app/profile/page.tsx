"use client";

import { useEffect, useState } from "react";
import { LogOut, Save, UserCheck } from "lucide-react";
import { api, setToken, UserPreference } from "@/services/api";
import { useAuth } from "@/components/AuthProvider";

const CATEGORY_OPTIONS = [
  "Shirts",
  "Tshirts",
  "Jackets",
  "Jeans",
  "Trousers",
  "Dresses",
  "Casual Shoes",
  "Sports Shoes",
  "Formal Shoes",
  "Watches",
];
const COLOUR_OPTIONS = ["Black", "White", "Navy Blue", "Beige", "Grey", "Blue", "Olive", "Brown", "Maroon"];
const STYLE_OPTIONS = ["Casual", "Smart Casual", "Formal", "Sports", "Ethnic", "Party"];

export default function ProfilePage() {
  const { user, refreshAuth, logout } = useAuth();
  const [mode, setMode] = useState<"login" | "register">("login");

  const [email, setEmail] = useState("");
  const [username, setUsername] = useState("");
  const [fullName, setFullName] = useState("");
  const [password, setPassword] = useState("");

  const [prefs, setPrefs] = useState<UserPreference>({
    preferred_categories: [],
    favourite_colours: [],
    preferred_styles: [],
    gender_preference: "All",
  });
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (!user) return;
    api.getPreferences().then(setPrefs).catch(() => {});
  }, [user]);

  const handleAuthSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErr(null);
    setMsg(null);
    try {
      const res =
        mode === "register"
          ? await api.register({ email, username, password, full_name: fullName })
          : await api.login({ username_or_email: username, password });
      setToken(res.access_token);
      await refreshAuth();
      setMsg("Authenticated successfully.");
    } catch (error) {
      setErr(error instanceof Error ? error.message : "Authentication failed");
    }
  };

  const toggleItem = (field: "preferred_categories" | "favourite_colours" | "preferred_styles", val: string) => {
    setPrefs((prev) => {
      const exists = prev[field].includes(val);
      return {
        ...prev,
        [field]: exists ? prev[field].filter((x) => x !== val) : [...prev[field], val],
      };
    });
  };

  const savePrefs = async () => {
    setErr(null);
    setMsg(null);
    try {
      const updated = await api.updatePreferences(prefs);
      setPrefs(updated);
      setMsg("Preferences saved. Future recommendations will reflect your profile.");
    } catch (error) {
      setErr(error instanceof Error ? error.message : "Failed to save preferences");
    }
  };

  if (!user) {
    return (
      <div className="mx-auto max-w-md rounded-2xl border border-white/10 bg-[#121620] p-6 sm:p-8">
        <div className="mb-6 flex gap-2 rounded-xl bg-[#0b0d12] p-1">
          {(["login", "register"] as const).map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => setMode(m)}
              className={`flex-1 rounded-lg py-2 text-sm font-semibold capitalize ${
                mode === m ? "bg-amber-400 text-black" : "text-gray-400"
              }`}
            >
              {m}
            </button>
          ))}
        </div>

        <form onSubmit={handleAuthSubmit} className="space-y-4">
          {mode === "register" && (
            <>
              <div>
                <label className="mb-1 block text-xs text-gray-400">Email</label>
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  className="w-full rounded-xl border border-white/10 bg-[#0b0d12] px-3 py-2 text-sm text-white"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs text-gray-400">Full Name</label>
                <input
                  type="text"
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  className="w-full rounded-xl border border-white/10 bg-[#0b0d12] px-3 py-2 text-sm text-white"
                />
              </div>
            </>
          )}
          <div>
            <label className="mb-1 block text-xs text-gray-400">
              {mode === "login" ? "Username or Email" : "Username"}
            </label>
            <input
              type="text"
              required
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              className="w-full rounded-xl border border-white/10 bg-[#0b0d12] px-3 py-2 text-sm text-white"
            />
          </div>
          <div>
            <label className="mb-1 block text-xs text-gray-400">Password</label>
            <input
              type="password"
              required
              minLength={6}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full rounded-xl border border-white/10 bg-[#0b0d12] px-3 py-2 text-sm text-white"
            />
          </div>
          {err && <p className="text-xs text-rose-400">{err}</p>}
          <button
            type="submit"
            className="w-full rounded-xl bg-amber-400 py-2.5 text-sm font-semibold text-black hover:bg-amber-300"
          >
            {mode === "login" ? "Sign In" : "Create Account"}
          </button>
        </form>
      </div>
    );
  }

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-white/10 bg-[#121620] p-6">
        <div className="flex items-center gap-3">
          <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-amber-400/20 text-amber-300">
            <UserCheck className="h-6 w-6" />
          </div>
          <div>
            <h1 className="text-xl font-bold text-white">{user.full_name || user.username}</h1>
            <p className="text-xs text-gray-400">
              @{user.username} • {user.email}
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={logout}
          className="inline-flex items-center gap-2 rounded-xl border border-white/10 bg-white/5 px-4 py-2 text-sm text-gray-200 hover:bg-white/10"
        >
          <LogOut className="h-4 w-4" /> Sign Out
        </button>
      </div>

      <div className="space-y-6 rounded-2xl border border-white/10 bg-[#121620] p-6">
        <div>
          <h2 className="text-lg font-semibold text-white">Style &amp; Recommendation Preferences</h2>
          <p className="text-sm text-gray-400">
            Select your preferred clothing categories, colours, and occasions to personalize AI rankings.
          </p>
        </div>

        <div>
          <label className="mb-2 block text-xs font-medium uppercase tracking-wider text-gray-400">
            Gender Fit Preference
          </label>
          <select
            value={prefs.gender_preference}
            onChange={(e) => setPrefs((p) => ({ ...p, gender_preference: e.target.value }))}
            className="rounded-xl border border-white/10 bg-[#0b0d12] px-4 py-2 text-sm text-white"
          >
            {["All", "Men", "Women", "Unisex"].map((g) => (
              <option key={g} value={g}>
                {g}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="mb-2 block text-xs font-medium uppercase tracking-wider text-gray-400">
            Preferred Categories
          </label>
          <div className="flex flex-wrap gap-2">
            {CATEGORY_OPTIONS.map((c) => {
              const active = prefs.preferred_categories.includes(c);
              return (
                <button
                  key={c}
                  type="button"
                  onClick={() => toggleItem("preferred_categories", c)}
                  className={`rounded-full px-3 py-1.5 text-xs font-medium transition ${
                    active ? "bg-amber-400 text-black" : "bg-white/5 text-gray-300 hover:bg-white/10"
                  }`}
                >
                  {c}
                </button>
              );
            })}
          </div>
        </div>

        <div>
          <label className="mb-2 block text-xs font-medium uppercase tracking-wider text-gray-400">
            Favourite Colours
          </label>
          <div className="flex flex-wrap gap-2">
            {COLOUR_OPTIONS.map((c) => {
              const active = prefs.favourite_colours.includes(c);
              return (
                <button
                  key={c}
                  type="button"
                  onClick={() => toggleItem("favourite_colours", c)}
                  className={`rounded-full px-3 py-1.5 text-xs font-medium transition ${
                    active ? "bg-amber-400 text-black" : "bg-white/5 text-gray-300 hover:bg-white/10"
                  }`}
                >
                  {c}
                </button>
              );
            })}
          </div>
        </div>

        <div>
          <label className="mb-2 block text-xs font-medium uppercase tracking-wider text-gray-400">
            Preferred Styles / Occasions
          </label>
          <div className="flex flex-wrap gap-2">
            {STYLE_OPTIONS.map((s) => {
              const active = prefs.preferred_styles.includes(s);
              return (
                <button
                  key={s}
                  type="button"
                  onClick={() => toggleItem("preferred_styles", s)}
                  className={`rounded-full px-3 py-1.5 text-xs font-medium transition ${
                    active ? "bg-amber-400 text-black" : "bg-white/5 text-gray-300 hover:bg-white/10"
                  }`}
                >
                  {s}
                </button>
              );
            })}
          </div>
        </div>

        {msg && <p className="text-sm text-emerald-400">{msg}</p>}
        {err && <p className="text-sm text-rose-400">{err}</p>}

        <button
          type="button"
          onClick={() => void savePrefs()}
          className="inline-flex items-center gap-2 rounded-xl bg-amber-400 px-5 py-2.5 text-sm font-semibold text-black hover:bg-amber-300"
        >
          <Save className="h-4 w-4" /> Save Preferences
        </button>
      </div>
    </div>
  );
}
