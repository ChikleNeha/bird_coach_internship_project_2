import { useEffect, useMemo, useRef, useState } from "react";
import { createSession, listLearners, streamTurn } from "./api.js";
import Bird from "./Bird.jsx";
import { Bubble, Button, Hearts, ProgressBar, StrengthBar } from "./ui.jsx";

const AVATARS = ["bg-feather", "bg-macaw", "bg-bee", "bg-cardinal", "bg-purple-500", "bg-orange-400"];

export default function App() {
  const [screen, setScreen] = useState("home"); // home | intro | lesson | done
  const [session, setSession] = useState(null);
  const [stats, setStats] = useState({ correct: 0, tries: 0, hearts: 5, steps: 0 });

  const start = (s) => {
    setSession(s);
    setStats({ correct: 0, tries: 0, hearts: 5, steps: 0 });
    setScreen("intro");
  };

  return (
    <div className="mx-auto flex min-h-full max-w-3xl flex-col">
      {screen === "home" && <Home onStart={start} />}
      {screen === "intro" && <Intro session={session} onBack={() => setScreen("home")} onGo={() => setScreen("lesson")} />}
      {screen === "lesson" && <Lesson session={session} stats={stats} setStats={setStats} onQuit={() => setScreen("home")} onDone={() => setScreen("done")} />}
      {screen === "done" && <Done session={session} stats={stats} onHome={() => setScreen("home")} />}
    </div>
  );
}

/* ───────────────────────── Home ───────────────────────── */
function Home({ onStart }) {
  const [learners, setLearners] = useState(null);
  const [picked, setPicked] = useState(null);
  const [err, setErr] = useState("");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    listLearners(6).then((l) => { setLearners(l); setPicked(l[0]?.user_id); }).catch((e) => setErr(e.message));
  }, []);

  const go = async () => {
    setLoading(true);
    setErr("");
    try { onStart(await createSession(picked)); } catch (e) { setErr(e.message); setLoading(false); }
  };

  return (
    <div className="flex flex-1 flex-col px-6 pb-8 pt-10">
      <h1 className="text-center text-4xl font-black tracking-tight text-feather">birdcoach</h1>
      <div className="mt-8 flex flex-col items-center text-center">
        <Bird size={140} className="animate-bob" />
        <h2 className="mt-4 text-2xl font-extrabold text-eel">Learn English by talking</h2>
        <p className="mt-1 max-w-md font-semibold text-wolf">
          Your coach finds the words you are about to forget and practises them in a short, friendly conversation.
        </p>
      </div>

      <h3 className="mb-3 mt-8 text-sm font-extrabold uppercase tracking-widest text-hare">Choose a learner</h3>
      <div className="grid gap-3 sm:grid-cols-2">
        {(learners ?? Array.from({ length: 4 })).map((l, i) =>
          l ? (
            <button
              key={l.user_id}
              onClick={() => setPicked(l.user_id)}
              className={`flex items-center gap-3 rounded-2xl border-2 p-3 text-left transition active:translate-y-[2px]
                ${picked === l.user_id ? "border-macaw bg-macaw-light shadow-[0_4px_0_#1899d6]" : "border-swan bg-white shadow-btn-white-b hover:bg-polar"}`}
            >
              <span className={`flex h-12 w-12 items-center justify-center rounded-full text-xl font-black text-white ${AVATARS[i % AVATARS.length]}`}>
                {l.user_id.slice(2, 3).toUpperCase()}
              </span>
              <span className="flex-1">
                <span className="block font-extrabold text-eel">{l.user_id}</span>
                <span className="text-sm font-bold text-wolf">Level {l.cefr_level}</span>
              </span>
              <span className="rounded-lg bg-bee px-2 py-1 text-xs font-black text-white">{l.cefr_level}</span>
            </button>
          ) : (
            <div key={i} className="h-[74px] animate-pulse rounded-2xl bg-polar" />
          ),
        )}
      </div>
      {err && <p className="mt-4 rounded-xl bg-cardinal-light p-3 text-center font-bold text-cardinal-dark">{err}</p>}
      <div className="mt-auto pt-8">
        <Button className="w-full py-4 text-base" disabled={!picked || loading} onClick={go}>
          {loading ? "Getting ready…" : "Start"}
        </Button>
      </div>
    </div>
  );
}

/* ───────────────────────── Intro: words to review ───────────────────────── */
function Intro({ session, onBack, onGo }) {
  return (
    <div className="flex flex-1 flex-col px-6 pb-8 pt-6">
      <button onClick={onBack} aria-label="Back" className="self-start text-3xl font-black text-hare hover:text-wolf">×</button>
      <div className="mt-2 flex flex-col items-center text-center">
        <Bird size={110} className="animate-bob" />
        <h2 className="mt-3 text-2xl font-extrabold">Words to practise today</h2>
        <p className="font-semibold text-wolf">
          Level {session.cefr_level} · {session.cold_start ? "new learner starter words" : "picked from what you are about to forget"}
        </p>
        <div className="mt-3 rounded-xl bg-macaw-light px-4 py-2 font-extrabold text-macaw-dark">Today: {session.scene_title}</div>
      </div>
      <div className="mt-6 grid gap-3">
        {session.targets.map((t) => (
          <div key={t.lemma} className="flex items-center gap-4 rounded-2xl border-2 border-swan p-4">
            <div className="w-32">
              <div className="text-xl font-black text-eel">{t.lemma}</div>
              <div className="text-[11px] font-extrabold uppercase tracking-wide text-hare">
                {session.roleplay_words?.includes(t.lemma) ? "In the scene" : session.lab_words?.includes(t.lemma) ? "Word practice" : "Review"}
              </div>
            </div>
            <StrengthBar p={t.p_now} />
          </div>
        ))}
      </div>
      <p className="mt-4 text-center text-sm font-semibold text-hare">
        Memory strength is the model's estimate that you still remember the word right now.
      </p>
      <div className="mt-auto pt-8">
        <Button className="w-full py-4 text-base" onClick={onGo}>Continue</Button>
      </div>
    </div>
  );
}

/* ───────────────────────── Lesson ───────────────────────── */
function Lesson({ session, stats, setStats, onQuit, onDone }) {
  const [msgs, setMsgs] = useState([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [panel, setPanel] = useState(null); // {kind, title, body, gloss, last}
  const [error, setError] = useState("");
  const [goal, setGoal] = useState(null);
  const endRef = useRef(null);
  const inputRef = useRef(null);
  const cancel = useRef(() => {});

  const turn = (reply) => {
    setBusy(true);
    setError("");
    let acc = "";
    setMsgs((m) => [...m, { from: "tutor", text: "" }]);
    cancel.current = streamTurn(session.session_id, reply, {
      onToken: (t) => {
        acc += t;
        setMsgs((m) => [...m.slice(0, -1), { from: "tutor", text: acc }]);
      },
      onEnd: (f) => {
        setBusy(false);
        setGoal(f.goal ?? null);
        setMsgs((m) => [...m.slice(0, -1), { from: "tutor", text: f.text }]);
        handleFeedback(f);
      },
      onError: (e) => { setBusy(false); setError(e.message); setMsgs((m) => (m[m.length - 1]?.text ? m : m.slice(0, -1))); },
    });
  };

  const handleFeedback = (f) => {
    const fb = f.feedback;
    if (!fb) {
      if (f.ended) setPanel({ kind: "good", title: "Session finished", body: "", last: true });
      return;
    }
    if (fb.is_correct) {
      setStats((s) => ({ ...s, correct: s.correct + 1, tries: s.tries + 1, steps: s.steps + 1 }));
      setPanel({ kind: "good", title: fb.minor_slip ? "Good! Can you make it even better?" : ["Great job!", "Nice work!", "Awesome!"][Math.floor(Math.random() * 3)], body: fb.tip ?? "", last: f.ended });
    } else {
      setStats((s) => ({ ...s, tries: s.tries + 1, hearts: Math.max(0, s.hearts - 1), steps: s.steps + (fb.hint_level >= 4 ? 1 : 0) }));
      const titles = ["Not quite", "Look again", "Here is a rule", "Here is the answer"];
      setPanel({ kind: "bad", title: titles[Math.min(fb.hint_level, 4) - 1] ?? "Not quite", body: "", gloss: f.gloss_en, hint: fb.hint_level, last: f.ended });
    }
  };

  useEffect(() => { turn(null); return () => cancel.current(); /* eslint-disable-next-line */ }, []);
  useEffect(() => { endRef.current?.scrollIntoView({ behavior: "smooth" }); }, [msgs, panel]);
  useEffect(() => { if (!busy && !panel) inputRef.current?.focus(); }, [busy, panel]);

  const submit = (text) => {
    const t = (text ?? input).trim();
    if (!t || busy || panel) return;
    setInput("");
    setMsgs((m) => [...m, { from: "me", text: t }]);
    turn(t);
  };

  const progress = Math.min(1, stats.steps / Math.max(1, session.steps));
  const next = () => { const last = panel?.last; setPanel(null); if (last) onDone(); };

  return (
    <div className="flex h-screen flex-col">
      <header className="flex items-center gap-4 px-5 py-4">
        <button onClick={onQuit} aria-label="Quit lesson" className="text-3xl font-black leading-none text-hare hover:text-wolf">×</button>
        <ProgressBar value={progress} />
        <Hearts count={stats.hearts} />
      </header>

      <main className="flex-1 overflow-y-auto px-5 pb-6">
        <h2 className="mb-4 mt-2 text-2xl font-extrabold">{session.scene_title}</h2>
        <div className="flex flex-col gap-4">
          {msgs.map((m, i) => (
            <Bubble key={i} from={m.from}>
              {m.text || <span className="inline-flex gap-1"><i className="h-2 w-2 animate-bounce rounded-full bg-hare" /><i className="h-2 w-2 animate-bounce rounded-full bg-hare [animation-delay:.15s]" /><i className="h-2 w-2 animate-bounce rounded-full bg-hare [animation-delay:.3s]" /></span>}
            </Bubble>
          ))}
          {error && <p className="rounded-xl bg-cardinal-light p-3 font-bold text-cardinal-dark">{error}</p>}
          <div ref={endRef} />
        </div>
      </main>

      {panel ? (
        <FeedbackPanel panel={panel} onNext={next} />
      ) : (
        <footer className="border-t-2 border-swan px-5 py-4">
          {goal && (
            <div className="mb-3 inline-flex items-center gap-2 rounded-xl bg-macaw-light px-3 py-1.5 text-sm font-extrabold text-macaw-dark">
              <span aria-hidden>🎯</span> Goal: {goal}
            </div>
          )}
          <textarea
            ref={inputRef}
            rows={2}
            value={input}
            disabled={busy}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(); } }}
            placeholder="Type in English"
            className="w-full resize-none rounded-2xl border-2 border-swan bg-polar p-3 text-lg font-bold text-eel outline-none placeholder:text-hare focus:border-macaw"
          />
          <div className="mt-3 flex items-center justify-between gap-3">
            <Button variant="white" disabled={busy} onClick={() => submit("show me the answer")} className="!py-2.5">Help</Button>
            <Button disabled={!input.trim() || busy} onClick={() => submit()} className="min-w-[160px]">Check</Button>
          </div>
        </footer>
      )}
    </div>
  );
}

function FeedbackPanel({ panel, onNext }) {
  const good = panel.kind === "good";
  return (
    <footer className={`animate-up px-5 py-5 ${good ? "bg-feather-light" : "bg-cardinal-light"}`}>
      <div className="mx-auto flex max-w-3xl items-center gap-4">
        <div className={`flex h-14 w-14 shrink-0 items-center justify-center rounded-full bg-white text-3xl font-black ${good ? "text-feather" : "text-cardinal"}`}>
          {good ? "✓" : "✕"}
        </div>
        <div className="flex-1">
          <div className={`text-xl font-black ${good ? "text-feather-dark" : "text-cardinal-dark"}`}>{panel.title}</div>
          {!good && panel.hint > 0 && panel.hint < 4 && <div className="text-xs font-extrabold uppercase tracking-wider text-cardinal-dark/70">Hint {panel.hint} of 3</div>}
          {panel.body && <div className="text-base font-bold leading-snug text-feather-dark">{panel.body}</div>}
          {panel.gloss && <div className="mt-1 text-base font-semibold leading-snug text-cardinal-dark">{panel.gloss}</div>}
        </div>
        <Button variant={good ? "green" : "red"} onClick={onNext}>{good || panel.hint >= 4 ? "Continue" : panel.last ? "Finish" : "Try again"}</Button>
      </div>
    </footer>
  );
}

/* ───────────────────────── Done ───────────────────────── */
function Done({ session, stats, onHome }) {
  const accuracy = stats.tries ? Math.round((stats.correct / stats.tries) * 100) : 0;
  const xp = stats.correct * 10 + (stats.hearts === 5 ? 5 : 0);
  const cards = useMemo(
    () => [["Total XP", xp, "text-bee", "border-bee"], ["Accuracy", `${accuracy}%`, "text-feather", "border-feather"], ["Words", session.targets.length, "text-macaw", "border-macaw"]],
    [xp, accuracy, session],
  );
  return (
    <div className="flex flex-1 flex-col items-center px-6 pb-8 pt-14 text-center">
      <Bird size={150} mood="cheer" className="animate-bob" />
      <h2 className="mt-4 text-3xl font-black text-bee">Lesson complete!</h2>
      <p className="font-semibold text-wolf">You practised {session.targets.length} words at level {session.cefr_level}.</p>
      <div className="mt-6 grid w-full max-w-md grid-cols-3 gap-3">
        {cards.map(([label, value, color, border]) => (
          <div key={label} className={`overflow-hidden rounded-2xl border-2 ${border}`}>
            <div className={`bg-current py-1 text-xs font-extrabold uppercase tracking-wide ${color}`}><span className="text-white">{label}</span></div>
            <div className={`py-4 text-2xl font-black ${color}`}>{value}</div>
          </div>
        ))}
      </div>
      <div className="mt-6 flex flex-wrap justify-center gap-2">
        {session.targets.map((t) => (
          <span key={t.lemma} className="rounded-xl border-2 border-swan px-3 py-1.5 font-extrabold text-eel">{t.lemma}</span>
        ))}
      </div>
      <div className="mt-auto w-full max-w-md pt-10">
        <Button className="w-full py-4 text-base" onClick={onHome}>Continue</Button>
      </div>
    </div>
  );
}
