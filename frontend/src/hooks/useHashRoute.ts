import { useEffect, useState } from "react";

export type AppRoute = "landing" | "studio" | "calendar";

function routeFromHash(hash: string): AppRoute {
  const normalized = hash.replace(/^#/, "") || "/";
  if (normalized.startsWith("/studio")) return "studio";
  // The console is private: public builds have no calendar page (and drop its code).
  if (import.meta.env.DEV && normalized.startsWith("/calendar")) return "calendar";
  return "landing";
}

export function useHashRoute(): AppRoute {
  const [route, setRoute] = useState<AppRoute>(() =>
    typeof window !== "undefined" ? routeFromHash(window.location.hash) : "landing",
  );

  useEffect(() => {
    const onHash = () => setRoute(routeFromHash(window.location.hash));
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  return route;
}