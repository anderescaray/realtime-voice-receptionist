import type { ComponentProps } from "react";
import { Review, useData } from "./Review";
import type { Lang } from "./i18n";
export function PublicReview({ lang, path }: { lang: Lang; path: string }) {
  const data = useData<{ events: ComponentProps<typeof Review>["events"]; audio: boolean }>(path);
  const es = lang === "es";
  return (
    <main className="page">
      <h1>{es ? "Revisión de llamada" : "Call review"}</h1>
      {data ? (
        <Review lang={lang} events={data.events} audio={data.audio ? path + "/audio" : undefined} />
      ) : (
        <p role="status">
          {data === null
            ? es
              ? "Enlace no disponible"
              : "Link unavailable"
            : es
              ? "Cargando…"
              : "Loading…"}
        </p>
      )}
    </main>
  );
}
