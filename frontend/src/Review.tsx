import { useEffect, useRef, useState } from "react";
import type { Lang } from "./i18n";

type Step = {
  kind: string;
  t: number;
  role?: string;
  text?: string;
  echo?: boolean;
  speech?: number[];
  id?: string;
  name?: string;
  args?: unknown;
  result?: unknown;
  error?: string;
  message?: string;
};
export function useData<T>(url: string) {
  const [data, set] = useState<T | null>();
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    fetch(url, { signal, cache: "no-store" })
      .then((r) => {
        if (!r.ok) throw Error();
        return r.json();
      })
      .then((value) => {
        if (!signal.aborted) set(value);
      })
      .catch(() => {
        if (!signal.aborted) set(null);
      });
    return () => controller.abort();
  }, [url]);
  return data;
}
export function Review({
  events,
  audio,
  lang,
}: {
  events: Step[];
  audio?: string;
  lang: Lang;
}) {
  const player = useRef<HTMLAudioElement>(null);
  const es = lang === "es";
  const results = new Map(
    events.filter((e) => e.kind === "tool_result").map((e) => [e.id, e]),
  );
  return (
    <>
      {audio ? (
        <audio
          controls
          preload="metadata"
          ref={player}
          src={audio}
          aria-label={es ? "Grabación" : "Recording"}
        />
      ) : (
        <p>{es ? "Sin grabación" : "No recording"}</p>
      )}
      {events.map((e, i) => {
        if (e.kind === "tool_call") {
          const r = results.get(e.id);
          return (
            <details key={i} className="review-step">
              <summary>
                {e.t}s · {e.name}
              </summary>
              <strong>{es ? "Entrada" : "Inputs"}</strong>
              <pre>{JSON.stringify(e.args, null, 2)}</pre>
              <strong>{es ? "Resultado" : "Result"}</strong>
              <pre>
                {JSON.stringify(r?.result ?? r?.error ?? "—", null, 2)}{" "}
                {r?.message}
              </pre>
            </details>
          );
        }
        if (e.kind !== "transcript") return null;
        const time = e.speech?.[0] ?? e.t;
        return (
          <button
            type="button"
            className="review-step"
            key={i}
            disabled={!audio}
            onClick={() => {
              if (player.current) player.current.currentTime = time;
            }}
          >
            <strong>
              {time}s ·{" "}
              {e.role === "caller"
                ? es
                  ? "Paciente"
                  : "Caller"
                : es
                  ? "Agente"
                  : "Agent"}{" "}
              {e.echo && (es ? "· Eco" : "· Echo")}
            </strong>
            <br />
            {e.text}
          </button>
        );
      })}
    </>
  );
}
