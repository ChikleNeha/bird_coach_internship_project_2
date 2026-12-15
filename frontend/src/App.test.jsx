import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import App from "./App.jsx";

// Fake backend: mirrors the real SSE protocol (token* then turn_end).
const SCRIPT = {
  open: { text: "Hi! Welcome to Sun Cafe. What do you want to drink?", fb: null, goal: "Order a drink." },
  "A coffee, please": { text: "Good! Here you are. Anything else, or do you want the bill?", fb: { is_correct: true, hint_level: 0, minor_slip: true, tip: "Tip: add please to be polite." }, goal: "Ask for the bill." },
  "I pay in card": { text: "Good idea! But look at the small word before your way to pay.", fb: { is_correct: false, hint_level: 1, error_type: "preposition" }, goal: "Say how you pay.", why: "You named a way to pay. Good! But the small word before it is not right." },
  "I pay by card": { text: "Very good! Thank you for your visit. Goodbye!", fb: { is_correct: true, hint_level: 0, minor_slip: false }, ended: true },
};

class FakeEventSource {
  constructor(url) {
    this.l = {};
    const q = new URL(url, "http://x").searchParams.get("reply");
    const r = SCRIPT[q ?? "open"];
    setTimeout(() => {
      for (const w of r.text.split(" ")) this.l.token?.({ data: JSON.stringify({ text: w + " " }) });
      this.l.turn_end?.({ data: JSON.stringify({ type: "turn_end", text: r.text, feedback: r.fb, ended: !!r.ended, gloss_en: r.why ?? null, goal: r.goal ?? null }) });
    }, 0);
  }
  addEventListener(n, f) { this.l[n] = f; }
  close() {}
}

beforeEach(() => {
  globalThis.EventSource = FakeEventSource;
  globalThis.fetch = async (url) => {
    if (String(url).startsWith("/v1/learners")) return { ok: true, json: async () => [{ user_id: "u_demo1", cefr_level: "A1" }, { user_id: "u_demo2", cefr_level: "B1" }] };
    return { ok: true, json: async () => ({ session_id: "s1", cefr_level: "A1", cold_start: false, scene_title: "Order a coffee at Sun Cafe", steps: 3, roleplay_words: ["bill"], lab_words: ["pay"], targets: [{ lemma: "bill", p_now: 0.2 }, { lemma: "pay", p_now: 0.9 }] }) };
  };
});

describe("BirdCoach UI flow", () => {
  it("runs home -> intro -> lesson (wrong then right) -> done", async () => {
    render(<App />);
    expect(await screen.findByText("u_demo1")).toBeInTheDocument();
    fireEvent.click(screen.getByText("Start"));
    expect(await screen.findByText("Words to practise today")).toBeInTheDocument();
    expect(screen.getByText("bill")).toBeInTheDocument();
    expect(screen.getByText(/Fading/)).toBeInTheDocument();
    fireEvent.click(screen.getByText("Continue"));

    expect(await screen.findByText(/Welcome to Sun Cafe/)).toBeInTheDocument();
    expect(await screen.findByText(/Goal: Order a drink/)).toBeInTheDocument();
    const box = screen.getByPlaceholderText("Type in English");
    expect(screen.getByText("Check")).toBeDisabled();

    fireEvent.change(box, { target: { value: "A coffee, please" } });
    fireEvent.click(screen.getByText("Check"));
    expect(await screen.findByText(/Anything else/)).toBeInTheDocument();
    expect(screen.getByText(/Tip: add please/)).toBeInTheDocument();
    await waitFor(() => expect(screen.getByText("Continue")).toBeInTheDocument());
    fireEvent.click(screen.getByText("Continue"));
    expect(await screen.findByText(/Goal: Ask for the bill/)).toBeInTheDocument(); // chip returns with the next goal

    fireEvent.change(await screen.findByPlaceholderText("Type in English"), { target: { value: "I pay in card" } });
    fireEvent.click(screen.getByText("Check"));
    expect(await screen.findByText("Not quite")).toBeInTheDocument();
    expect(screen.getByText("Hint 1 of 3")).toBeInTheDocument();
    expect(screen.getByText(/You named a way to pay/)).toBeInTheDocument();
    expect(screen.getByText("4")).toBeInTheDocument(); // a heart was lost (5 -> 4)
    fireEvent.click(screen.getByText("Try again"));

    fireEvent.change(await screen.findByPlaceholderText("Type in English"), { target: { value: "I pay by card" } });
    fireEvent.click(screen.getByText("Check"));
    await waitFor(() => expect(screen.getByText(/Great job|Nice work|Awesome/)).toBeInTheDocument());
    fireEvent.click(screen.getByText("Continue"));

    expect(await screen.findByText("Lesson complete!")).toBeInTheDocument();
    expect(screen.getByText("67%")).toBeInTheDocument(); // 2 correct / 3 tries
    expect(screen.getByText("20")).toBeInTheDocument(); // 2 correct x 10 XP, no perfect-lesson bonus
  });
});
