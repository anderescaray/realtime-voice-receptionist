import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import type { Appointment, Week } from "../console/api";
import { Calendar } from "./Calendar";

function appointment(over: Partial<Appointment>): Appointment {
  return {
    appointment_id: "a1",
    status: "booked",
    start_local: "2026-12-21T09:00:00+01:00",
    end_local: "2026-12-21T09:30:00+01:00",
    practitioner_id: "one",
    treatment_name_es: "Limpieza",
    treatment_name_en: "Cleaning",
    patient_name: "Luis Marín",
    same_day_urgent: false,
    created_by_call: null,
    ...over,
  };
}

const WEEK: Week = {
  today: "2026-12-23",
  days: [21, 22, 23, 24, 25, 26, 27].map((n) => ({
    date: `2026-12-${n}`,
    closure: n === 25 ? "Navidad" : null,
  })),
  absences: [
    {
      practitioner_id: "two",
      start_date: "2026-12-22",
      end_date: "2026-12-23",
      reason: "training",
      start_local: "09:00",
      end_local: "11:00",
    },
  ],
  practitioners: [
    { practitioner_id: "one", name: "Dra. Uno", role: "dentist" },
    { practitioner_id: "two", name: "Dr. Dos", role: "dentist" },
  ],
  appointments: [
    appointment({}),
    appointment({
      appointment_id: "a2",
      patient_name: "Inés Vega",
      practitioner_id: "two",
      start_local: "2026-12-23T16:00:00+01:00",
      end_local: "2026-12-23T16:30:00+01:00",
      created_by_call: "aabbccddeeff",
      same_day_urgent: true,
    }),
    appointment({ appointment_id: "a3", patient_name: "Tomás Rey", status: "cancelled" }),
  ],
};

const fetchMock = vi.fn<(url: string, init?: RequestInit) => Promise<Response>>();

beforeEach(() => {
  fetchMock.mockReset();
  fetchMock.mockImplementation(async () => Response.json(WEEK));
  vi.stubGlobal("fetch", fetchMock);
});

afterEach(() => {
  vi.unstubAllGlobals();
  window.location.hash = "";
});

const lastUrl = () => fetchMock.mock.calls.at(-1)?.[0];

describe("Calendar", () => {
  it("puts each appointment under its practitioner and day", async () => {
    render(<Calendar lang="es" />);
    const row = await screen.findByRole("row", { name: /Dra\. Uno/ });
    const cells = within(row).getAllByRole("cell");
    expect(cells).toHaveLength(6); // Monday to Saturday
    expect(cells[0]).toHaveTextContent("09:00–09:30");
    expect(cells[0]).toHaveTextContent("Luis Marín");
    expect(cells[1]).toBeEmptyDOMElement();
    expect(lastUrl()).toBe("http://127.0.0.1:7861/api/appointments/week");
  });

  it("marks only the agent's appointments, in words as well as colour", async () => {
    render(<Calendar lang="es" />);
    const byAgent = (await screen.findByText("Inés Vega")).closest("li");
    expect(byAgent).toHaveClass("appointment--agent");
    expect(byAgent).toHaveTextContent("Agente");
    expect(byAgent).toHaveTextContent("Urgente");
    const other = screen.getByText("Luis Marín").closest("li");
    expect(other).not.toHaveClass("appointment--agent");
    expect(other).not.toHaveTextContent("Agente");
    expect(screen.getByRole("status")).toHaveTextContent("Citas creadas por el agente: 1");
  });

  it("hides cancelled appointments and shows closures, absences and today", async () => {
    render(<Calendar lang="en" />);
    expect(await screen.findByText(/Closed: Navidad/)).toBeInTheDocument();
    expect(screen.queryByText("Tomás Rey")).not.toBeInTheDocument();
    expect(screen.getAllByText("Training 09:00–11:00")).toHaveLength(2);
    expect(screen.getByRole("columnheader", { current: "date" })).toHaveTextContent(/23/);
  });

  it("shows Sunday when something is booked on it", async () => {
    const sunday = appointment({
      start_local: "2026-12-27T10:00:00+01:00",
      end_local: "2026-12-27T10:30:00+01:00",
    });
    fetchMock.mockResolvedValue(Response.json({ ...WEEK, appointments: [sunday] }));
    render(<Calendar lang="en" />);
    await screen.findByText("Luis Marín");
    expect(screen.getAllByRole("columnheader")).toHaveLength(8);
  });

  it("filters by practitioner", async () => {
    const user = userEvent.setup();
    render(<Calendar lang="es" />);
    await screen.findByText("Luis Marín");
    await user.selectOptions(screen.getByLabelText("Profesional"), "one");
    expect(screen.queryByText("Inés Vega")).not.toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("Citas creadas por el agente: 0");
  });

  it("moves between weeks", async () => {
    const user = userEvent.setup();
    const nextWeek: Week = {
      ...WEEK,
      days: [28, 29, 30, 31, 1, 2, 3].map((n, i) => ({
        date: i < 4 ? `2026-12-${n}` : `2027-01-0${n}`,
        closure: null,
      })),
      appointments: [
        appointment({
          appointment_id: "a-next",
          patient_name: "Marta Sol",
          start_local: "2026-12-28T10:00:00+01:00",
          end_local: "2026-12-28T10:30:00+01:00",
        }),
      ],
    };
    fetchMock
      .mockResolvedValueOnce(Response.json(WEEK))
      .mockResolvedValueOnce(Response.json(nextWeek))
      .mockResolvedValue(Response.json(WEEK));

    render(<Calendar lang="en" />);
    await screen.findByText("Luis Marín");
    await user.click(screen.getByRole("button", { name: "Next week" }));
    await waitFor(() => expect(lastUrl()).toMatch(/week\?date=2026-12-28$/));
    expect(await screen.findByText("Marta Sol")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Previous week" }));
    await waitFor(() => expect(lastUrl()).toMatch(/week\?date=2026-12-21$/));
    await screen.findByText("Luis Marín");
    await user.click(screen.getByRole("button", { name: "This week" }));
    await waitFor(() => expect(lastUrl()).toMatch(/week$/));
  });

  it("renders whole-day absences, spaces between tags, and switches treatment names by language", async () => {
    const wholeDay: Week = {
      ...WEEK,
      absences: [
        {
          practitioner_id: "one",
          start_date: "2026-12-24",
          end_date: "2026-12-24",
          reason: "annual_leave",
          start_local: null,
          end_local: null,
        },
      ],
    };
    fetchMock.mockImplementation(async () => Response.json(wholeDay));

    const { rerender } = render(<Calendar lang="es" />);
    expect(await screen.findByText("Vacaciones")).toBeInTheDocument();
    expect(screen.getAllByText("Limpieza").length).toBeGreaterThan(0);
    const urgentItem = screen.getByText("Inés Vega").closest("li");
    expect(urgentItem).toHaveTextContent("16:00–16:30 Agente Urgente");

    rerender(<Calendar lang="en" />);
    expect(screen.getByText("Annual leave")).toBeInTheDocument();
    expect(screen.getAllByText("Cleaning").length).toBeGreaterThan(0);
  });

  it("ignores a stale response after a newer week is requested", async () => {
    const user = userEvent.setup();
    let resolveFirst!: (r: Response) => void;
    fetchMock
      .mockResolvedValueOnce(Response.json(WEEK))
      .mockImplementationOnce(
        () =>
          new Promise<Response>((resolve) => {
            resolveFirst = resolve;
          }),
      )
      .mockResolvedValueOnce(
        Response.json({
          ...WEEK,
          appointments: [appointment({ appointment_id: "fresh", patient_name: "Ana Nueva" })],
        }),
      );

    render(<Calendar lang="en" />);
    await screen.findByText("Luis Marín");
    await user.click(screen.getByRole("button", { name: "Next week" }));
    await user.click(screen.getByRole("button", { name: "This week" }));
    expect(await screen.findByText("Ana Nueva")).toBeInTheDocument();

    resolveFirst(
      Response.json({
        ...WEEK,
        appointments: [appointment({ appointment_id: "stale", patient_name: "Stale Caller" })],
      }),
    );
    await waitFor(() => expect(screen.queryByText("Stale Caller")).not.toBeInTheDocument());
    expect(screen.getByText("Ana Nueva")).toBeInTheDocument();
  });

  it("says when the API is down, and can try again", async () => {
    const user = userEvent.setup();
    fetchMock.mockRejectedValueOnce(new TypeError("failed"));
    render(<Calendar lang="es" />);
    expect(await screen.findByRole("alert")).toHaveTextContent("make console");
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Esta semana" }));
    expect(await screen.findByText("Luis Marín")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("treats an HTTP error as a failure", async () => {
    fetchMock.mockResolvedValue(new Response("{}", { status: 503 }));
    render(<Calendar lang="es" />);
    expect(await screen.findByRole("alert")).toBeInTheDocument();
  });

  it("opens from its own address", async () => {
    window.location.hash = "#/calendar";
    render(<App />);
    expect(await screen.findByRole("table")).toBeInTheDocument();
  });
});
