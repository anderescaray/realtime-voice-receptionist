import "@testing-library/jest-dom/vitest";
import { vi } from "vitest";

vi.mock("../../backend/app/static/turnstile.js", () => ({
  mountChallenge: (_el: HTMLElement, _lang: string, ready: (token: string) => void) => {
    ready("offline-token");
    return () => {};
  },
}));
