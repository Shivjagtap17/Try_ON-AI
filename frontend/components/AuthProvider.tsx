"use client";

import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { api, getToken, InteractionState, setToken, User } from "@/services/api";

interface AuthContextValue {
  user: User | null;
  loading: boolean;
  state: InteractionState;
  refreshAuth: () => Promise<void>;
  logout: () => void;
  toggleSave: (productId: number) => Promise<void>;
  setSentiment: (productId: number, sentiment: "like" | "dislike") => Promise<void>;
}

const emptyState: InteractionState = { saved_ids: [], liked_ids: [], disliked_ids: [] };

const AuthContext = createContext<AuthContextValue>({
  user: null,
  loading: true,
  state: emptyState,
  refreshAuth: async () => {},
  logout: () => {},
  toggleSave: async () => {},
  setSentiment: async () => {},
});

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [state, setState] = useState<InteractionState>(emptyState);
  const [loading, setLoading] = useState(true);

  const refreshAuth = useCallback(async () => {
    const token = getToken();
    if (!token) {
      setUser(null);
      setState(emptyState);
      setLoading(false);
      return;
    }
    try {
      const [u, st] = await Promise.all([api.me(), api.getUserState()]);
      setUser(u);
      setState(st);
    } catch {
      setToken(null);
      setUser(null);
      setState(emptyState);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshAuth();
  }, [refreshAuth]);

  const logout = () => {
    setToken(null);
    setUser(null);
    setState(emptyState);
  };

  const toggleSave = async (productId: number) => {
    if (!user) throw new Error("Please log in on My Profile to save items.");
    const isSaved = state.saved_ids.includes(productId);
    if (isSaved) {
      await api.unsaveProduct(productId);
      setState((prev) => ({
        ...prev,
        saved_ids: prev.saved_ids.filter((id) => id !== productId),
      }));
    } else {
      await api.saveProduct(productId);
      setState((prev) => ({ ...prev, saved_ids: [...prev.saved_ids, productId] }));
    }
  };

  const setSentiment = async (productId: number, sentiment: "like" | "dislike") => {
    if (!user) throw new Error("Please log in on My Profile to rate items.");
    const already =
      (sentiment === "like" && state.liked_ids.includes(productId)) ||
      (sentiment === "dislike" && state.disliked_ids.includes(productId));
    await api.interact(productId, already ? "clear" : sentiment);
    const updated = await api.getUserState();
    setState(updated);
  };

  return (
    <AuthContext.Provider value={{ user, loading, state, refreshAuth, logout, toggleSave, setSentiment }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  return useContext(AuthContext);
}
