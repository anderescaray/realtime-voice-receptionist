/** Read-only client for the private console API (backend/app/console_api.py). */

export const CONSOLE_API = import.meta.env.DEV
  ? (
      (import.meta.env.VITE_CONSOLE_API as string | undefined) ||
      "http://127.0.0.1:7861"
    ).replace(/\/$/, "")
  : "";

export type Appointment = {
  appointment_id: string;
  status: "booked" | "cancelled";
  start_local: string;
  end_local: string;
  practitioner_id: string;
  treatment_name_es: string;
  treatment_name_en: string;
  patient_name: string;
  same_day_urgent: boolean;
  created_by_call: string | null;
};

export type Absence = {
  practitioner_id: string;
  start_date: string;
  end_date: string;
  reason: string;
  start_local: string | null;
  end_local: string | null;
};

export type Week = {
  today: string;
  days: { date: string; closure: string | null }[];
  absences: Absence[];
  practitioners: { practitioner_id: string; name: string; role: string }[];
  appointments: Appointment[];
};

/** The week that holds `date`; without one, the clinic's current week. */
export async function fetchWeek(
  date: string | null,
  signal: AbortSignal,
): Promise<Week> {
  const query = date ? `?date=${encodeURIComponent(date)}` : "";
  const response = await fetch(`${CONSOLE_API}/api/appointments/week${query}`, {
    signal,
  });
  if (!response.ok) throw new Error(`console API: HTTP ${response.status}`);
  return (await response.json()) as Week;
}
