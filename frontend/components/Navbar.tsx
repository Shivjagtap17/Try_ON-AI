"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Bookmark, Compass, Home, Sparkles, User, Box } from "lucide-react";
import { useAuth } from "@/components/AuthProvider";

const NAV_ITEMS = [
  { href: "/", label: "Home", icon: Home },
  { href: "/discover", label: "Discover Fashion", icon: Compass },
  { href: "/recommendations", label: "AI Recommendations", icon: Sparkles },
  { href: "/avatar", label: "My Avatar", icon: Box },
  { href: "/wardrobe", label: "My Wardrobe", icon: Bookmark },
  { href: "/profile", label: "My Profile", icon: User },
];

export function Navbar() {
  const pathname = usePathname();
  const { user, state } = useAuth();

  return (
    <header className="sticky top-0 z-40 border-b border-white/10 bg-[#0b0d12]/85 backdrop-blur-md">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3 sm:px-6">
        <Link href="/" className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-amber-400 to-amber-600 font-bold text-black shadow-lg shadow-amber-500/20">
            T
          </div>
          <div>
            <span className="text-lg font-semibold tracking-wider text-white">TRY ON</span>
            <span className="ml-2 hidden rounded-full border border-amber-400/30 bg-amber-400/10 px-2 py-0.5 text-[10px] font-medium uppercase tracking-widest text-amber-300 sm:inline-block">
              AI Fashion Studio
            </span>
          </div>
        </Link>

        <nav className="hidden items-center gap-1 lg:flex">
          {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
            const active = href === "/" ? pathname === "/" : pathname.startsWith(href);
            return (
              <Link
                key={href}
                href={href}
                className={`flex items-center gap-1.5 rounded-lg px-3 py-2 text-sm font-medium transition ${
                  active
                    ? "bg-white/10 text-amber-300"
                    : "text-gray-300 hover:bg-white/5 hover:text-white"
                }`}
              >
                <Icon className="h-4 w-4" />
                <span>{label}</span>
                {href === "/wardrobe" && state.saved_ids.length > 0 && (
                  <span className="ml-1 rounded-full bg-amber-500/20 px-1.5 text-[11px] text-amber-300">
                    {state.saved_ids.length}
                  </span>
                )}
              </Link>
            );
          })}
        </nav>

        <div className="flex items-center gap-2">
          <Link
            href="/profile"
            className="rounded-lg border border-white/15 bg-white/5 px-3 py-1.5 text-xs font-medium text-gray-200 transition hover:border-amber-400/50 hover:text-white"
          >
            {user ? `@${user.username}` : "Sign In"}
          </Link>
        </div>
      </div>

      {/* Mobile navigation strip */}
      <div className="flex gap-1 overflow-x-auto border-t border-white/5 px-3 py-2 lg:hidden">
        {NAV_ITEMS.map(({ href, label }) => {
          const active = href === "/" ? pathname === "/" : pathname.startsWith(href);
          return (
            <Link
              key={href}
              href={href}
              className={`whitespace-nowrap rounded-md px-2.5 py-1 text-xs font-medium ${
                active ? "bg-amber-400/15 text-amber-300" : "text-gray-400"
              }`}
            >
              {label}
            </Link>
          );
        })}
      </div>
    </header>
  );
}
