import { render, screen, fireEvent } from "@testing-library/react";
import { vi, it, expect, afterEach } from "vitest";
import { Calls } from "./Calls";
afterEach(() => vi.unstubAllGlobals());
function respond(data: unknown) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => Response.json(data)),
  );
}
it("keeps the denominator and unknown unanswered beside gap", async () => {
  respond({
    calls: { total: 1, by_flag: { provider_quota: 1 } },
    latency: {
      answered: 3,
      overlap_rate: 0.25,
      call_p50_ms: { p50: 400, p90: 500, n_calls: 1 },
    },
  });
  render(<Calls lang="en" route="overview" />);
  expect(
    await screen.findByText(/3 answered · overlap 25% · unanswered unknown/),
  ).toBeVisible();
  expect(screen.getByText(/Provider quota · 1/)).toBeVisible();
});
it("uses the combined staff filter", async () => {
  respond({ total: 0, calls: [] });
  render(<Calls lang="en" route="calls" />);
  fireEvent.change(screen.getByRole("combobox"), {
    target: { value: "view=staff_today" },
  });
  await screen.findByText("0 results");
  expect(fetch).toHaveBeenLastCalledWith(
    expect.stringContaining("view=staff_today"),
    expect.anything(),
  );
});
it("seeks echo speech and pairs tool results", async () => {
  respond({
    summary: {
      call_id: "abc",
      flags: ["readback_mismatch"],
      audio: { available: true },
    },
    events: [
      { kind: "transcript", echo: true, speech: [2, 4], t: 5 },
      { kind: "tool_call", name: "search", args: { day: 1 }, id: "1" },
      { kind: "tool_result", id: "1", result: { available: true } },
    ],
  });
  render(<Calls lang="en" route="calls/abc" />);
  fireEvent.click(await screen.findByRole("button", { name: /Echo/ }));
  expect(screen.getByLabelText("Recording")).toHaveProperty("currentTime", 2);
  expect(screen.getByText("Readback mismatch")).toBeVisible();
  fireEvent.click(screen.getByText(/search/));
  expect(screen.getByText(/available/)).toBeVisible();
});
it("lists urgent bookings and voice failures", async () => {
  respond({
    total: 1,
    calls: [
      {
        call_id: "abcdef123456",
        flags: ["same_day_urgent", "voice_unresponsive", "readback_mismatch"],
      },
    ],
  });
  render(<Calls lang="en" route="calls" />);
  expect(await screen.findByRole("link")).toHaveTextContent(
    "Same-day urgent · Voice unresponsive · Readback mismatch",
  );
});
it("keeps a transcript readable without a recording", async () => {
  respond({
    summary: { flags: [], audio: { available: false } },
    events: [{ kind: "transcript", text: "Hola" }],
  });
  render(<Calls lang="es" route="calls/abc" />);
  expect(await screen.findByText("Sin grabación")).toBeVisible();
  expect(screen.getByRole("button")).toBeDisabled();
});
