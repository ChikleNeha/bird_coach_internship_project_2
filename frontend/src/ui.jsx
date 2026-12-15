import Bird from "./Bird.jsx";

const BTN = {
  green: "bg-feather text-white shadow-btn-green hover:brightness-105",
  blue: "bg-macaw text-white shadow-btn-blue hover:brightness-105",
  red: "bg-cardinal text-white shadow-btn-red hover:brightness-105",
  white: "bg-white text-macaw border-2 border-swan shadow-btn-white-b hover:bg-polar",
  gray: "bg-swan text-hare shadow-btn-gray cursor-not-allowed",
};

// The signature chunky "3D" button.
export function Button({ variant = "green", disabled, className = "", children, ...rest }) {
  const v = disabled ? "gray" : variant;
  return (
    <button
      disabled={disabled}
      className={`rounded-2xl px-6 py-3 text-[15px] font-extrabold uppercase tracking-wider transition
        active:translate-y-[4px] active:shadow-none disabled:active:translate-y-0 ${BTN[v]} ${className}`}
      {...rest}
    >
      {children}
    </button>
  );
}

export function ProgressBar({ value }) {
  return (
    <div className="h-4 flex-1 overflow-hidden rounded-full bg-swan">
      <div className="relative h-full rounded-full bg-feather transition-all duration-500" style={{ width: `${Math.max(6, value * 100)}%` }}>
        <div className="absolute left-2 right-2 top-1 h-1 rounded-full bg-white/30" />
      </div>
    </div>
  );
}

export function Hearts({ count }) {
  return (
    <div className="flex items-center gap-1 font-black text-cardinal">
      <svg viewBox="0 0 24 24" className="h-7 w-7" aria-hidden>
        <path d="M12 21s-8-5.2-8-11a4.5 4.5 0 0 1 8-2.8A4.5 4.5 0 0 1 20 10c0 5.8-8 11-8 11z" fill={count > 0 ? "#ff4b4b" : "#e5e5e5"} />
      </svg>
      {count}
    </div>
  );
}

export function StrengthBar({ p }) {
  const [label, color] = p < 0.4 ? ["Fading", "bg-cardinal"] : p < 0.75 ? ["Okay", "bg-bee"] : ["Strong", "bg-feather"];
  return (
    <div className="w-full">
      <div className="h-2.5 overflow-hidden rounded-full bg-swan">
        <div className={`h-full rounded-full ${color}`} style={{ width: `${Math.max(6, Math.round(p * 100))}%` }} />
      </div>
      <div className="mt-1 text-xs font-extrabold uppercase tracking-wide text-hare">{label} · {Math.round(p * 100)}%</div>
    </div>
  );
}

export function Bubble({ children, from = "tutor" }) {
  if (from === "me")
    return (
      <div className="flex justify-end animate-pop">
        <div className="max-w-[80%] rounded-2xl border-2 border-macaw bg-macaw-light px-4 py-3 text-[17px] font-bold text-macaw-dark">{children}</div>
      </div>
    );
  return (
    <div className="flex items-end gap-3 animate-pop">
      <Bird size={56} className="shrink-0" />
      <div className="relative max-w-[80%] rounded-2xl border-2 border-swan bg-white px-4 py-3 text-[17px] font-bold leading-snug text-eel">
        <span className="absolute -left-[9px] bottom-4 h-4 w-4 rotate-45 border-b-2 border-l-2 border-swan bg-white" />
        {children}
      </div>
    </div>
  );
}
