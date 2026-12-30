import { useState, type ComponentProps } from "react";
import type { Lang } from "../i18n";
import { Review, useData } from "../Review";
import { CONSOLE_API } from "./api";

type Summary = {
  call_id: string;
  started_at: string;
  voice: string;
  flags: string[];
  audio: { available: boolean };
};
type Overview = {
  calls: { total: number; by_flag: Record<string, number> };
  diary: null | { appointments_booked: number };
  latency: {
    answered: number;
    overlap_rate: number | null;
    unanswered?: number | null;
    call_p50_ms: { p50: number | null; p90: number | null; n_calls: number };
  };
};
type Props = { lang: Lang; route: string };
const labels: Record<string, [string, string]> = {
  provider_quota: ["Cuota agotada", "Provider quota"],
  urgent_callback: ["Devolución urgente", "Urgent callback"],
  same_day_urgent: ["Urgencia hoy", "Same-day urgent"],
  voice_unresponsive: ["Voz sin respuesta", "Voice unresponsive"],
  readback_mismatch: ["Confirmación incorrecta", "Readback mismatch"],
  emergency: ["Emergencia", "Emergency"],
  brain_error: ["Error de razonamiento", "Brain error"],
  call_cap: ["Tiempo agotado", "Call limit"],
};
function flag(f: string, lang: Lang) {
  return Object.hasOwn(labels, f) ? labels[f][lang === "es" ? 0 : 1] : f;
}
export function Calls({ lang, route }: Props) {
  const es = lang === "es";
  const [filter, set] = useState("");
  const [offset, page] = useState(0);
  if (route !== "calls") return <Report route={route} lang={lang} />;
  return (
    <main className="page">
      <h1>{es ? "Llamadas" : "Calls"}</h1>
      <label className="calendar__filter">
        {es ? "Filtro" : "Filter"}{" "}
        <select
          value={filter}
          onChange={(e) => {
            set(e.target.value);
            page(0);
          }}
        >
          <option value="">{es ? "Todas" : "All"}</option>
          <option value="view=staff_today">
            {es ? "Requieren atención hoy" : "Needs staff today"}
          </option>
          {Object.keys(labels).map((f) => (
            <option key={f} value={"flag=" + f}>
              {flag(f, lang)}
            </option>
          ))}
        </select>
      </label>
      <Report
        key={filter + offset}
        route={"calls?limit=50&offset=" + offset + "&" + filter}
        lang={lang}
        offset={offset}
        page={page}
      />
    </main>
  );
}
function Report({
  lang,
  route,
  offset = 0,
  page,
}: Props & { offset?: number; page?: (n: number) => void }) {
  const url = CONSOLE_API + "/api/" + route;
  const data = useData<
    | Overview
    | { calls: Summary[]; total: number }
    | { summary: Summary; events: ComponentProps<typeof Review>["events"] }
  >(url);
  const es = lang === "es";
  if (!data)
    return (
      <p role="status">
        {data === null
          ? es
            ? "No se pudo cargar"
            : "Unable to load"
          : es
            ? "Cargando…"
            : "Loading…"}
      </p>
    );
  if ("summary" in data)
    return (
      <main className="page">
        <a href="#/calls">← {es ? "Llamadas" : "Calls"}</a>
        <h1>{data.summary.call_id}</h1>
        <strong>
          {data.summary.flags.map((f) => flag(f, lang)).join(" · ")}
        </strong>
        <Review
          lang={lang}
          audio={data.summary.audio.available ? url + "/audio" : undefined}
          events={data.events}
        />
      </main>
    );
  if ("total" in data)
    return (
      <>
        <p role="status">
          {data.total} {es ? "resultados" : "results"}
        </p>
        {data.calls.map((c) => (
          <a
            key={c.call_id}
            className="review-step"
            href={"#/calls/" + c.call_id}
          >
            {c.started_at} · {c.voice} · {c.call_id}
            <br />
            <strong>{c.flags.map((f) => flag(f, lang)).join(" · ")}</strong>
          </a>
        ))}
        <button
          className="btn"
          disabled={!offset}
          onClick={() => page?.(offset - 50)}
        >
          {es ? "Anterior" : "Previous"}
        </button>{" "}
        <button
          className="btn"
          disabled={offset + 50 >= data.total}
          onClick={() => page?.(offset + 50)}
        >
          {es ? "Siguiente" : "Next"}
        </button>
      </>
    );
  const l = data.latency,
    m = l.call_p50_ms;
  return (
    <main className="page">
      <h1>{es ? "Resumen" : "Overview"}</h1>
      <a href="#/calls">
        {es ? "Llamadas" : "Calls"} · {data.calls.total}
      </a>
      <p>
        {es ? "Citas reservadas" : "Bookings"} ·{" "}
        {data.diary?.appointments_booked ?? "—"}
      </p>
      <strong>
        {flag("provider_quota", lang)} ·{" "}
        {data.calls.by_flag.provider_quota ?? 0}
      </strong>
      <section className="call-panel">
        <h2>
          {es ? "Tiempo de respuesta del servidor" : "Server response gap"}
        </h2>
        <p>
          {es ? "Medianas por llamada" : "Per-call medians"} (n = {m.n_calls}) ·
          p50 {m.p50?.toFixed(0) ?? "—"} / p90 {m.p90?.toFixed(0) ?? "—"} ms
        </p>
        <p>
          n = {l.answered}{" "}
          {es ? "con respuesta · solapamiento" : "answered · overlap"}{" "}
          {l.overlap_rate == null
            ? "—"
            : Math.round(l.overlap_rate * 100) + "%"}{" "}
          · {es ? "sin respuesta" : "unanswered"}{" "}
          {l.unanswered ?? (es ? "desconocido" : "unknown")}
        </p>
      </section>
    </main>
  );
}
