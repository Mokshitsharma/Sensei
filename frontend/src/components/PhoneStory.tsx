function StatusBar() {
  return (
    <div className="flex items-center justify-between px-4 pt-3 text-[10px] font-semibold text-white/70">
      <span>9:41</span>
      <span className="flex items-center gap-1.5">
        <svg width="14" height="9" viewBox="0 0 14 9" fill="currentColor" aria-hidden>
          <rect x="0" y="6" width="2.5" height="3" rx="0.5" /><rect x="3.8" y="4" width="2.5" height="5" rx="0.5" />
          <rect x="7.6" y="2" width="2.5" height="7" rx="0.5" /><rect x="11.4" y="0" width="2.5" height="9" rx="0.5" />
        </svg>
        <svg width="20" height="9" viewBox="0 0 20 9" fill="none" aria-hidden>
          <rect x="0.5" y="0.5" width="17" height="8" rx="2" stroke="currentColor" />
          <rect x="2" y="2" width="11" height="5" rx="1" fill="currentColor" /><rect x="18.5" y="3" width="1.5" height="3" rx="0.5" fill="currentColor" />
        </svg>
      </span>
    </div>
  );
}

function MiniRow({
  name,
  price,
  up,
}: {
  name: string;
  price: string;
  up: boolean;
}) {
  return (
    <div className="flex items-center justify-between rounded-lg bg-white/5 px-2.5 py-1.5">
      <span className="text-[10px] font-medium text-white/80">{name}</span>
      <span
        className={`font-mono text-[10px] font-semibold ${up ? "text-[#5cc28a]" : "text-[#e5675a]"}`}
      >
        {up ? "▲" : "▼"} {price}
      </span>
    </div>
  );
}

function SceneSearchConfused() {
  return (
    <div className="animate-story-scene-a absolute inset-0 flex flex-col px-4 pt-2">
      <StatusBar />
      <div className="mt-4 rounded-lg bg-white/10 px-3 py-2 text-[11px] text-white/60">
        Search: RELIANCE, TCS, HDFC Bank
      </div>
      <div className="mt-3 flex flex-col gap-1.5">
        <MiniRow name="RELIANCE" price="2,847" up />
        <MiniRow name="TCS" price="3,912" up={false} />
        <MiniRow name="HDFC BANK" price="1,653" up />
        <MiniRow name="INFY" price="1,489" up={false} />
      </div>
      <div className="mt-6 flex flex-1 flex-col items-center justify-center text-center">
        <p className="text-[12px] font-medium leading-snug text-white/75">
          Four tips, four opinions.
          <br />
          Which one held up last time?
        </p>
      </div>
    </div>
  );
}

function SceneAnalyzing() {
  return (
    <div className="animate-story-scene-b absolute inset-0 flex flex-col items-center justify-center px-6 text-center">
      <span className="font-[family-name:var(--font-display)] text-lg font-extrabold text-[#f0b43c]">Sensei</span>
      <div className="relative mt-6 h-12 w-12">
        <div className="absolute inset-0 rounded-full border-2 border-white/15" />
        <div className="animate-loader-ring absolute inset-0 rounded-full border-2 border-transparent border-t-[#f0b43c]" />
      </div>
      <p className="mt-5 text-[11px] font-medium text-white/70">
        Reading RELIANCE.NS
      </p>
      <p className="mt-1 text-[10px] text-white/40">
        Same rules for every stock, every evening
      </p>
    </div>
  );
}

function ScenePrediction() {
  return (
    <div className="animate-story-scene-c absolute inset-0 flex flex-col px-4 pt-6 text-center">
      <div className="mx-auto rounded border border-[#5cc28a]/40 bg-[#5cc28a]/10 px-3 py-1">
        <span className="text-[12px] font-semibold text-[#5cc28a]">1-week setup</span>
      </div>
      <p className="mt-2 text-[10px] text-white/50">Example, not a real call</p>

      <svg viewBox="0 0 200 70" className="mt-4 w-full" fill="none">
        <path
          d="M0,55 L25,50 L50,52 L75,35 L100,40 L125,20 L150,25 L175,8 L200,12"
          stroke="#5cc28a"
          strokeWidth="2.5"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>

      <div className="mt-3 flex flex-col gap-1.5 text-left">
        <MiniRow name="Entry" price="2,830–2,855" up />
        <MiniRow name="Target" price="2,960" up />
        <MiniRow name="Stop Loss" price="2,780" up={false} />
      </div>
    </div>
  );
}

function SceneProfit() {
  return (
    <div className="animate-story-scene-d absolute inset-0 flex flex-col items-center justify-center px-6 text-center">
      <p className="text-[11px] font-medium text-white/60">Day 3 high: 2,964</p>
      <p className="mt-1 font-[family-name:var(--font-display)] text-2xl font-extrabold text-[#5cc28a]">
        Target touched
      </p>
      <p className="mt-1 text-[10px] text-white/45">Example only</p>
      <div className="mt-5 rounded-md bg-white/5 px-3 py-2 text-left text-[10px] leading-relaxed text-white/55">
        Saved the evening before.
        <br />
        Scored at the close, hit or miss.
      </div>
    </div>
  );
}

export function PhoneStory() {
  return (
    <div className="relative mx-auto w-[230px] sm:w-[250px]">
      <div className="relative rounded-[2.5rem] border-[6px] border-[#111] bg-[#111] shadow-2xl shadow-black/30">
        <div className="absolute left-1/2 top-0 z-20 h-4 w-20 -translate-x-1/2 rounded-b-xl bg-[#111]" />
        <div className="relative h-[470px] w-full overflow-hidden rounded-[2rem] bg-[#10201b]">
          <SceneSearchConfused />
          <SceneAnalyzing />
          <ScenePrediction />
          <SceneProfit />
          <div className="animate-story-overlay pointer-events-none absolute inset-0 z-10 bg-black" />
        </div>
      </div>
      <p className="mt-4 text-center text-xs text-muted">
        Search a stock, read the setup, see how it ended.
      </p>
    </div>
  );
}
