import { useEffect, useState } from "react";

export type AppRoute =
  "landing" | "studio" | "calendar" | "overview" | "calls" | `calls/${string}`;

function routeFromHash(hash: string): AppRoute {
  const normalized = hash.replace(/^#/, "") || "/";
  if (import.meta.env.DEV) {
    if (normalized === "/overview") return "overview";
    if (/^\/calls(\/[a-f0-9]{12})?$/.test(normalized))
      return normalized.slice(1) as AppRoute;
  }
  if (normalized.startsWith("/studio")) return "studio";
  // The console is private: public builds have no calendar page (and drop its code).
  if (import.meta.env.DEV && normalized.startsWith("/calendar"))
    return "calendar";
  return "landing";
}

export function useHashRoute(): AppRoute {
  const [route, setRoute] = useState<AppRoute>(() =>
    typeof window !== "undefined"
      ? routeFromHash(window.location.hash)
      : "landing",
  );

  useEffect(() => {
    const onHash = () => setRoute(routeFromHash(window.location.hash));
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  return route;
}
