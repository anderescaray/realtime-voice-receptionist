import { useEffect, useState } from "react";
import { fetchWeek, type Absence, type Appointment, type Week } from "../console/api";
import { t, type Lang, type MessageKey } from "../i18n";

type CalendarProps = { lang: Lang };

const LOCALES: Record<Lang, string> = { es: "es-ES", en: "en-GB" };

const REASONS: Record<string, MessageKey> = {
  annual_leave: "calendarAnnualLeave",
  sick_leave: "calendarSickLeave",
  training: "calendarTraining",
};

/** Calendar dates carry no zone, so they are handled at UTC midnight. */
function shiftDate(date: string, days: number): string {
  const day = new Date(`${date}T00:00:00Z`);
  day.setUTCDate(day.getUTCDate() + days);
  return day.toISOString().slice(0, 10);
}

function formatDate(date: string, lang: Lang, options: Intl.DateTimeFormatOptions): string {
  return new Intl.DateTimeFormat(LOCALES[lang], { ...options, timeZone: "UTC" }).format(
    new Date(`${date}T00:00:00Z`),
  );
}

/** The API already gives clinic time; the browser's own zone must not change it. */
const clinicDate = (iso: string) => iso.slice(0, 10);
const clinicTime = (iso: string) => iso.slice(11, 16);

function AbsenceNote({ absence, lang }: { absence: Absence; lang: Lang }) {
  const reason = REASONS[absence.reason];
  return (
    <p className="calendar__absence">
      {reason ? t(lang, reason) : absence.reason}
      {absence.start_local ? ` ${absence.start_local}–${absence.end_local}` : ""}
    </p>
  );
}

function AppointmentItem({ appointment, lang }: { appointment: Appointment; lang: Lang }) {
  const byAgent = appointment.created_by_call !== null;
  return (
    <li className={byAgent ? "appointment appointment--agent" : "appointment"}>
      <span className="appointment__time">
        {clinicTime(appointment.start_local)}–{clinicTime(appointment.end_local)}
      </span>
      {byAgent ? (
        <>
          {" "}
          <span className="appointment__tag">{t(lang, "calendarAgent")}</span>
        </>
      ) : null}
      {appointment.same_day_urgent ? (
        <>
          {" "}
          <span className="appointment__tag appointment__tag--urgent">
            {t(lang, "calendarUrgent")}
          </span>
        </>
      ) : null}
      <span className="appointment__patient">{appointment.patient_name}</span>
      <span className="appointment__treatment">
        {lang === "es" ? appointment.treatment_name_es : appointment.treatment_name_en}
      </span>
    </li>
  );
}

function WeekTable({ week, practitioner, lang }: { week: Week; practitioner: string; lang: Lang }) {
  const booked = week.appointments.filter((a) => a.status === "booked");
  // The clinic does not open on Sundays: show the day only if something is booked.
  const days = week.days.filter(
    (day, index) => index < 6 || booked.some((a) => clinicDate(a.start_local) === day.date),
  );
  const rows = week.practitioners.filter(
    (p) => practitioner === "" || p.practitioner_id === practitioner,
  );

  return (
    <div className="calendar__scroll" tabIndex={0} role="region" aria-label={t(lang, "calendarTitle")}>
      <table className="calendar">
        <thead>
          <tr>
            <th scope="col">{t(lang, "calendarPractitioner")}</th>
            {days.map((day) => (
              <th
                key={day.date}
                scope="col"
                className={day.date === week.today ? "calendar__day--today" : undefined}
                aria-current={day.date === week.today ? "date" : undefined}
              >
                {formatDate(day.date, lang, { weekday: "short", day: "numeric", month: "short" })}
                {day.closure ? (
                  <span className="calendar__closure">
                    {t(lang, "calendarClosed")}: {day.closure}
                  </span>
                ) : null}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((p) => (
            <tr key={p.practitioner_id}>
              <th scope="row">{p.name}</th>
              {days.map((day) => {
                const appointments = booked.filter(
                  (a) =>
                    a.practitioner_id === p.practitioner_id &&
                    clinicDate(a.start_local) === day.date,
                );
                return (
                  <td key={day.date} className={day.closure ? "calendar__cell--closed" : undefined}>
                    {week.absences
                      .filter(
                        (a) =>
                          a.practitioner_id === p.practitioner_id &&
                          a.start_date <= day.date &&
                          a.end_date >= day.date,
                      )
                      .map((a, index) => (
                        <AbsenceNote
                          key={`${a.start_date}-${a.end_date}-${a.start_local}-${a.end_local}-${index}`}
                          absence={a}
                          lang={lang}
                        />
                      ))}
                    {appointments.length ? (
                      <ul className="calendar__list">
                        {appointments.map((a) => (
                          <AppointmentItem key={a.appointment_id} appointment={a} lang={lang} />
                        ))}
                      </ul>
                    ) : null}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Calendar({ lang }: CalendarProps) {
  // A new object on every click, so "This week" and a retry always load again.
  const [request, setRequest] = useState<{ date: string | null }>({ date: null });
  const [week, setWeek] = useState<Week | null>(null);
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [practitioner, setPractitioner] = useState("");

  useEffect(() => {
    const abort = new AbortController();
    setStatus("loading");
    fetchWeek(request.date, abort.signal).then(
      (data) => {
        if (abort.signal.aborted) return;
        setWeek(data);
        setStatus("ready");
      },
      () => {
        if (abort.signal.aborted) return;
        // Never leave another week's diary under an error.
        setWeek(null);
        setStatus("error");
      },
    );
    return () => abort.abort();
  }, [request]);

  const activePractitioner = week?.practitioners.some((p) => p.practitioner_id === practitioner)
    ? practitioner
    : "";
  const first = week?.days[0]?.date;
  const last = week?.days.at(-1)?.date;
  const long = { day: "numeric", month: "long", year: "numeric" } as const;
  const byAgent = week?.appointments.filter(
    (a) =>
      a.status === "booked" &&
      a.created_by_call !== null &&
      (activePractitioner === "" || a.practitioner_id === activePractitioner),
  ).length;

  return (
    <main className="page">
      <h1>{t(lang, "calendarTitle")}</h1>
      <div className="calendar__controls">
        <button
          type="button"
          className="btn btn--plain"
          disabled={!first || status === "loading"}
          onClick={() => first && setRequest({ date: shiftDate(first, -7) })}
        >
          {t(lang, "calendarPrevious")}
        </button>
        <button type="button" className="btn btn--plain" onClick={() => setRequest({ date: null })}>
          {t(lang, "calendarThisWeek")}
        </button>
        <button
          type="button"
          className="btn btn--plain"
          disabled={!first || status === "loading"}
          onClick={() => first && setRequest({ date: shiftDate(first, 7) })}
        >
          {t(lang, "calendarNext")}
        </button>
        <label className="calendar__filter">
          {t(lang, "calendarPractitioner")}
          <select value={activePractitioner} onChange={(e) => setPractitioner(e.target.value)}>
            <option value="">{t(lang, "calendarAll")}</option>
            {week?.practitioners.map((p) => (
              <option key={p.practitioner_id} value={p.practitioner_id}>
                {p.name}
              </option>
            ))}
          </select>
        </label>
      </div>
      <p role="status" className="calendar__status">
        {status === "loading" ? t(lang, "calendarLoading") : null}
        {status === "ready" && first && last
          ? `${formatDate(first, lang, long)} – ${formatDate(last, lang, long)}. ${t(
              lang,
              "calendarByAgent",
            )}: ${byAgent}`
          : null}
      </p>
      {status === "error" ? (
        <p role="alert" className="call-panel__warn">
          {t(lang, "calendarError")}
        </p>
      ) : null}
      {week ? <WeekTable week={week} practitioner={activePractitioner} lang={lang} /> : null}
    </main>
  );
}
