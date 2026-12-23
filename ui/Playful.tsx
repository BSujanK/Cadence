import { memo, useEffect, useRef, useState } from "react";
import { Pause, Play } from "lucide-react";
import type { Term } from "./api";

export const PopTitle = memo(function PopTitle({ title }: { title: string }) {
  return (
    <h1 aria-label={title}>
      {title.split(/(\s+)/).map((word, i) =>
        /\s+/.test(word) ? (
          " "
        ) : (
          <span className="popWord" key={i} aria-hidden="true">
            {Array.from(word).map((char, j) => (
              <span
                key={j}
                style={{
                  animationDelay: Math.min(0.42, (i * 2 + j) * 0.026) + "s",
                }}
              >
                {char}
              </span>
            ))}
          </span>
        ),
      )}
    </h1>
  );
});

export function Eyes() {
  return (
    <span className="peepers" aria-hidden="true">
      <i />
      <i />
    </span>
  );
}

export function Burst() {
  return (
    <div className="burst" aria-hidden="true">
      <svg viewBox="0 0 120 120">
        <path
          d="M60 4 71 20 89 10 90 29 110 31 100 49 117 60 100 71 110 89 90 91 89 110 71 100 60 116 49 100 31 110 30 91 10 89 20 71 3 60 20 49 10 31 30 29 31 10 49 20Z"
          fill="var(--yolk)"
          stroke="var(--ink)"
          strokeWidth="4"
          strokeLinejoin="round"
        />
        <path
          d="M43 71 Q60 91 77 71"
          fill="none"
          stroke="var(--ink)"
          strokeWidth="4.5"
          strokeLinecap="round"
        />
      </svg>
      <Eyes />
    </div>
  );
}

export const Tape = memo(
  function Tape({ terms, jump }: { terms: Term[]; jump: (n: number) => void }) {
    const rail = useRef<HTMLDivElement>(null);
    const signature = terms.map((t) => t.term + "@" + t.t).join("|");
    useEffect(() => {
      const el = rail.current;
      if (!el || terms.length < 2) return;
      const animation = el.animate(
        [{ transform: "translateX(0)" }, { transform: "translateX(-50%)" }],
        {
          duration: Math.max(38000, terms.length * 4700),
          iterations: Infinity,
        },
      );
      // Start mid-stream so upward scrolling never tries to reverse from time zero.
      animation.currentTime = Math.max(38000, terms.length * 4700) * 1000;
      const viewport = el.parentElement!;
      let timer = 0,
        frame = 0,
        last = 0,
        prev = scrollY;
      let speed = 1,
        target = 1,
        rate = 1;
      let hovered =
        viewport.matches(":hover") && matchMedia("(hover: hover)").matches;
      // Ease only speed changes. The compositor keeps the track's position
      // continuous even when the pointer crosses a loop boundary.
      const ease = (now: number) => {
        const dt = Math.max(0, now - last);
        last = now;
        rate += (target - rate) * (1 - Math.exp(-dt / 40));
        if (Math.abs(target - rate) < 0.01) rate = target;
        animation.updatePlaybackRate(rate);
        frame = rate === target ? 0 : requestAnimationFrame(ease);
      };
      const update = () => {
        const stop =
          document.documentElement.dataset.still === "true" ||
          document.querySelector("video")?.paused === false ||
          viewport.matches(":focus-visible, :has(:focus-visible)");
        target = stop || hovered ? 0 : speed;
        if (stop) {
          cancelAnimationFrame(frame);
          frame = 0;
          rate = 0;
          animation.updatePlaybackRate(0);
        } else if (!frame && rate !== target) {
          last = performance.now();
          frame = requestAnimationFrame(ease);
        }
      };
      const scroll = () => {
        const delta = scrollY - prev;
        prev = scrollY;
        if (!delta) return;
        const direction = Math.sign(delta);
        speed = direction * Math.min(5, 1 + Math.abs(delta) * 0.07);
        update();
        clearTimeout(timer);
        timer = window.setTimeout(() => {
          speed = direction;
          update();
        }, 220);
      };
      const enter = (event: PointerEvent) => {
        if (event.pointerType === "touch") return;
        hovered = true;
        update();
      };
      const leave = () => {
        hovered = false;
        update();
      };
      const obs = new MutationObserver(update);
      obs.observe(document.documentElement, {
        attributes: true,
        attributeFilter: ["data-still"],
      });
      viewport.addEventListener("pointerenter", enter);
      viewport.addEventListener("pointerleave", leave);
      viewport.addEventListener("focusin", update);
      viewport.addEventListener("focusout", update);
      document.addEventListener("play", update, true);
      document.addEventListener("pause", update, true);
      window.addEventListener("scroll", scroll, { passive: true });
      update();
      return () => {
        clearTimeout(timer);
        obs.disconnect();
        animation.cancel();
        document.removeEventListener("play", update, true);
        document.removeEventListener("pause", update, true);
        window.removeEventListener("scroll", scroll);
        cancelAnimationFrame(frame);
        viewport.removeEventListener("pointerenter", enter);
        viewport.removeEventListener("pointerleave", leave);
        viewport.removeEventListener("focusin", update);
        viewport.removeEventListener("focusout", update);
      };
    }, [signature]);
    if (!terms.length) return null;
    const words = terms.slice(0, 18);
    return (
      <div className="tape" aria-label="Jump to a key term">
        <div ref={rail}>
          {(words.length === 1 ? [0] : [0, 1]).map((n) => (
            <div className="run" key={n} aria-hidden={n === 1}>
              {words.map((t) => (
                <button
                  type="button"
                  key={t.term}
                  tabIndex={n === 1 ? -1 : 0}
                  onClick={() => jump(t.t)}
                >
                  <span>✳</span>
                  {t.term}
                </button>
              ))}
            </div>
          ))}
        </div>
      </div>
    );
  },
  (a, b) => a.terms === b.terms,
);

const reducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)");
// Animation stays off until the teacher turns it on.
export const isStill = () =>
  reducedMotion().matches || localStorage.getItem("quiet") !== "false";

export function MotionSwitch({ changed }: { changed: (v: boolean) => void }) {
  const [still, set] = useState(isStill);
  const [reduced, setReduced] = useState(() => reducedMotion().matches);
  useEffect(() => {
    const q = reducedMotion();
    const change = () => {
      setReduced(q.matches);
      set(isStill());
    };
    q.addEventListener("change", change);
    return () => q.removeEventListener("change", change);
  }, []);
  useEffect(() => {
    const root = document.documentElement;
    root.dataset.still = String(still);
    changed(still);
    if (still) {
      root.style.removeProperty("--look-x");
      root.style.removeProperty("--look-y");
      return;
    }
    const controller = new AbortController(),
      signal = controller.signal;
    let active: HTMLElement | null = null,
      frame = 0;
    const reset = () => {
      if (active) {
        active.style.removeProperty("--pullX");
        active.style.removeProperty("--pullY");
        active = null;
      }
    };
    const move = (e: PointerEvent) => {
      if (e.pointerType === "touch") return;
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        root.style.setProperty(
          "--look-x",
          (e.clientX / innerWidth - 0.5) * 0.48 + "em",
        );
        root.style.setProperty(
          "--look-y",
          (e.clientY / innerHeight - 0.5) * 0.34 + "em",
        );
        const el = (e.target as Element).closest<HTMLElement>(
          "button.primary,.liveAction,.snapshot button,.swarmGrid button,.brand",
        );
        if (active !== el) reset();
        if (el) {
          active = el;
          const r = el.getBoundingClientRect();
          el.style.setProperty(
            "--pullX",
            ((e.clientX - r.left) / r.width - 0.5) * 7 + "px",
          );
          el.style.setProperty(
            "--pullY",
            ((e.clientY - r.top) / r.height - 0.5) * 6 + "px",
          );
        }
      });
    };
    window.addEventListener("pointermove", move, { signal, passive: true });
    document.addEventListener("pointerleave", reset, { signal });
    document.addEventListener(
      "click",
      (e) => {
        const b = (e.target as Element).closest("button");
        if (b && !b.matches(":disabled"))
          b.animate(
            [
              { scale: "1" },
              { scale: ".93 .87", offset: 0.2 },
              { scale: "1.04 1.06", offset: 0.55 },
              { scale: "1" },
            ],
            { duration: 280, easing: "ease-out" },
          );
      },
      { capture: true, signal },
    );
    let cleanup = () => {};
    import("./scroll").then(({ start }) => {
      if (!signal.aborted) cleanup = start();
    });
    return () => {
      controller.abort();
      cancelAnimationFrame(frame);
      reset();
      cleanup();
    };
  }, [still, changed]);
  const title = still ? "Enable animation" : "Pause animation";
  if (reduced) return null;
  return (
    <button
      title={title}
      aria-label={title}
      className="motionSwitch"
      onClick={() => {
        localStorage.setItem("quiet", String(!still));
        set(!still);
      }}
    >
      {still ? <Play /> : <Pause />}
    </button>
  );
}

export function Footer() {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const el = canvas.current!;
    let cleanup = () => {},
      visible = false,
      run = 0;
    function update() {
      cleanup();
      const version = ++run;
      if (visible && document.documentElement.dataset.still !== "true")
        import("./bounce").then(({ balls }) => {
          if (version === run) cleanup = balls(el);
        });
    }
    const watch = new IntersectionObserver((entries) => {
      visible = entries[0].isIntersecting;
      update();
    });
    const reduce = new MutationObserver(update);
    reduce.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["data-still"],
    });
    watch.observe(el);
    return () => {
      run++;
      watch.disconnect();
      reduce.disconnect();
      cleanup();
    };
  }, []);
  return (
    <footer className="ballPit">
      <strong>Cadence</strong>
      <canvas ref={canvas} aria-hidden="true" />
      <button
        onClick={() =>
          window.scrollTo({
            top: 0,
            behavior:
              document.documentElement.dataset.still === "true"
                ? "instant"
                : "smooth",
          })
        }
      >
        Back to top ↑
      </button>
    </footer>
  );
}
