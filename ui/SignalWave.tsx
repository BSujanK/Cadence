import { useEffect, useRef } from "react";
import { OrthographicCamera, Vector3 } from "three";

// The same projected strand bends with pointer movement and settles on reduced motion.
export function SignalWave() {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const el = canvas.current!,
      ctx = el.getContext("2d");
    if (!ctx) return;
    const camera = new OrthographicCamera(-1, 1, 1, -1, 0.1, 20),
      v = new Vector3();
    camera.position.set(0, 1.35, 4);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld();
    const style = getComputedStyle(el),
      gradient = ctx.createLinearGradient(0, 0, 1000, 0);
    gradient.addColorStop(0, style.getPropertyValue("--rose"));
    gradient.addColorStop(0.52, style.getPropertyValue("--peach"));
    gradient.addColorStop(1, style.getPropertyValue("--lavender"));
    const draw = (phase: number) => {
      ctx.clearRect(0, 0, 1000, 380);
      ctx.strokeStyle = gradient;
      ctx.lineWidth = 2.4;
      for (let j = 0; j < 21; j++) {
        const z = j / 10 - 1;
        ctx.globalAlpha = 0.45 + (0.49 * j) / 20;
        ctx.beginPath();
        for (let i = 0; i <= 150; i++) {
          const x = i / 75 - 1,
            y =
              0.55 * Math.sin(4.7 * x + z * 1.35 + phase) * Math.cos(1.7 * x) +
              0.11 * Math.cos(9 * x - z + phase);
          v.set(x, y, z * 0.72).project(camera);
          ctx.lineTo((v.x + 1) * 500, (1 - v.y) * 190);
        }
        ctx.stroke();
      }
    };
    draw(0);
    let frame = 0,
      t = 0,
      target = 0,
      visible = false,
      previous = 0,
      phase = 0;
    function step(now: number) {
      frame = requestAnimationFrame(step);
      if (now - previous < 32) return;
      phase += Math.min(60, now - previous) * 0.00048;
      previous = now;
      t += (target - t) * 0.13;
      draw(phase + t);
    }
    function update() {
      cancelAnimationFrame(frame);
      if (
        visible &&
        document.documentElement.dataset.still !== "true" &&
        !document.hidden &&
        (document.querySelector("video")?.paused ?? true)
      )
        frame = requestAnimationFrame(step);
      else draw(0);
    }
    function move(e: PointerEvent) {
      target =
        e.type === "pointerleave"
          ? 0
          : ((e.clientX - el.getBoundingClientRect().left) / el.clientWidth -
              0.5) *
            1.8;
    }
    const view = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      update();
    });
    const obs = new MutationObserver(update);
    obs.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["data-still"],
    });
    view.observe(el);
    const controller = new AbortController();
    for (const type of ["visibilitychange", "play", "pause"])
      document.addEventListener(type, update, {
        signal: controller.signal,
        capture: true,
      });
    el.addEventListener("pointermove", move, { signal: controller.signal });
    el.addEventListener("pointerleave", move, { signal: controller.signal });
    return () => {
      controller.abort();
      cancelAnimationFrame(frame);
      view.disconnect();
      obs.disconnect();
    };
  }, []);
  return (
    <canvas
      className="signalWave"
      width="1000"
      height="380"
      ref={canvas}
      aria-hidden="true"
    />
  );
}
