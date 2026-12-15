// Thin client for the BirdCoach FastAPI backend.
export async function listLearners(limit = 8) {
  const r = await fetch(`/v1/learners?limit=${limit}`);
  if (!r.ok) throw new Error("Could not load learners");
  return r.json();
}

export async function createSession(userId) {
  const r = await fetch("/v1/sessions", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ user_id: userId }),
  });
  if (!r.ok) throw new Error(r.status === 429 ? "Too many sessions, wait a moment." : "Could not start the session");
  return r.json();
}

// One tutor turn over Server-Sent Events. Returns a function that cancels the stream.
export function streamTurn(sessionId, reply, { onToken, onEnd, onError }) {
  const q = reply == null ? "" : `?reply=${encodeURIComponent(reply)}`;
  const es = new EventSource(`/v1/tutor/${sessionId}/stream${q}`);
  let done = false;
  es.addEventListener("token", (e) => onToken(JSON.parse(e.data).text));
  es.addEventListener("turn_end", (e) => {
    done = true;
    es.close();
    onEnd(JSON.parse(e.data));
  });
  es.addEventListener("error", (e) => {
    if (e.data) {
      done = true;
      es.close();
      onError?.(new Error(JSON.parse(e.data).text));
    }
  });
  es.onerror = () => {
    if (!done) {
      es.close();
      onError?.(new Error("Connection lost"));
    }
  };
  return () => es.close();
}
