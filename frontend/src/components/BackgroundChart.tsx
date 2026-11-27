// One faint, still price line behind the hero. The phone story is the only
// thing on the landing page that moves.
const PATH =
  "M0,150 L60,142 L120,148 L180,126 L240,132 L300,104 L360,112 L420,96 L480,101 L540,78 L600,86 L660,60 L720,68 L780,52 L840,58 L900,40 L960,46 L1020,30 L1080,36 L1140,22 L1200,26";

export function BackgroundChart() {
  return (
    <svg
      aria-hidden
      viewBox="0 0 1200 170"
      preserveAspectRatio="none"
      fill="none"
      className="pointer-events-none absolute inset-x-0 bottom-0 h-28 w-full opacity-[0.18]"
    >
      <path d={PATH} stroke="var(--accent)" strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}
