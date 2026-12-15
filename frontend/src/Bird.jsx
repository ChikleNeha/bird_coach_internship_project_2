// A friendly green bird mascot (original SVG). mood: "happy" | "sad" | "cheer"
export default function Bird({ size = 96, mood = "happy", className = "" }) {
  const sad = mood === "sad";
  return (
    <svg viewBox="0 0 120 120" width={size} height={size} className={className} role="img" aria-label="BirdCoach mascot">
      <ellipse cx="60" cy="112" rx="26" ry="5" fill="#000" opacity=".08" />
      <path d="M30 70c0-26 14-46 30-46s30 20 30 46c0 22-13 36-30 36S30 92 30 70z" fill="#58cc02" />
      <path d="M44 74c0-14 7-24 16-24s16 10 16 24c0 14-7 26-16 26S44 88 44 74z" fill="#89e219" />
      <path d="M36 52 24 40l18 4z M84 52l12-12-18 4z" fill="#58a700" />
      <g>
        <circle cx="47" cy="48" r="13" fill="#fff" />
        <circle cx="73" cy="48" r="13" fill="#fff" />
        <circle cx={sad ? 48 : 50} cy={sad ? 52 : 49} r="6" fill="#3c3c3c" />
        <circle cx={sad ? 72 : 70} cy={sad ? 52 : 49} r="6" fill="#3c3c3c" />
        <circle cx="52" cy="46" r="2" fill="#fff" />
        <circle cx="72" cy="46" r="2" fill="#fff" />
        {sad && <path d="M33 34l14 5M87 34l-14 5" stroke="#3c3c3c" strokeWidth="3" strokeLinecap="round" />}
      </g>
      <path d="M52 62h16l-8 12z" fill="#ffc800" />
      <path d="M52 62h16l-8 5z" fill="#ffdc4d" />
      {mood === "cheer" && <path d="M22 70c-6-10-4-20 2-24M98 70c6-10 4-20-2-24" stroke="#58a700" strokeWidth="6" strokeLinecap="round" fill="none" />}
      <path d="M50 104v8m20-8v8" stroke="#ffc800" strokeWidth="5" strokeLinecap="round" />
    </svg>
  );
}
