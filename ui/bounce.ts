import { Engine, Bodies, Composite, Body, Query } from "matter-js";
export function balls(canvas: HTMLCanvasElement) {
  const engine = Engine.create(),
    ctx = canvas.getContext("2d")!;
  const style = getComputedStyle(canvas);
  const colors = ["--yolk", "--pink", "--lilac", "--tomato", "--cobalt"].map(
    (c) => style.getPropertyValue(c).trim(),
  );
  const ink = style.getPropertyValue("--ink"),
    cream = style.getPropertyValue("--cream");
  let w = 0,
    h = 0,
    balls: ReturnType<typeof Bodies.circle>[] = [],
    frame = 0,
    last = 0;
  const resize = () => {
    if (w === canvas.clientWidth && h === canvas.clientHeight) return;
    w = canvas.clientWidth;
    h = canvas.clientHeight;
    canvas.width = w * 2;
    canvas.height = h * 2;
    ctx.setTransform(2, 0, 0, 2, 0, 0);
    Composite.clear(engine.world, false);
    const wall = { isStatic: true };
    balls = Array.from({ length: Math.max(6, Math.floor(w / 45)) }, (_, i) =>
      Bodies.circle(
        22 + ((i * 93) % Math.max(1, w - 44)),
        -35 - (i % 7) * 42,
        15 + (i % 4) * 4,
        { restitution: 0.7, frictionAir: 0.009 },
      ),
    );
    Composite.add(engine.world, [
      ...balls,
      Bodies.rectangle(w / 2, h + 25, w + 100, 50, wall),
      Bodies.rectangle(-25, 0, 50, h * 8, wall),
      Bodies.rectangle(w + 25, 0, 50, h * 8, wall),
    ]);
  };
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  resize();
  function draw(t: number) {
    Engine.update(engine, Math.min(16.67, t - last));
    last = t;
    ctx.clearRect(0, 0, w, h);
    balls.forEach((body, i) => {
      const r = body.circleRadius || 16;
      ctx.save();
      ctx.translate(body.position.x, body.position.y);
      ctx.rotate(body.angle * 0.3);
      ctx.beginPath();
      ctx.arc(0, 0, r, 0, Math.PI * 2);
      ctx.lineWidth = 2.4;
      ctx.strokeStyle = ink;
      ctx.fillStyle = colors[i % colors.length];
      ctx.fill();
      ctx.stroke();
      if (i % 3 !== 1) {
        for (const x of [-0.25, 0.25]) {
          ctx.fillStyle = cream;
          ctx.beginPath();
          ctx.ellipse(x * r, -0.1 * r, 0.24 * r, 0.36 * r, 0, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = ink;
          ctx.beginPath();
          ctx.arc(x * r + 2, -0.06 * r, 0.12 * r, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.restore();
    });
    frame = requestAnimationFrame(draw);
  }
  function nudge(e: PointerEvent) {
    const rect = canvas.getBoundingClientRect();
    for (const b of Query.point(balls, {
      x: e.clientX - rect.left,
      y: e.clientY - rect.top,
    }))
      Body.setVelocity(b, {
        x: Math.max(-9, Math.min(9, e.movementX * 0.75)),
        y: -10,
      });
  }
  canvas.addEventListener("pointermove", nudge);
  canvas.addEventListener("pointerdown", nudge);
  frame = requestAnimationFrame(draw);
  return () => {
    observer.disconnect();
    cancelAnimationFrame(frame);
    canvas.removeEventListener("pointermove", nudge);
    canvas.removeEventListener("pointerdown", nudge);
    Engine.clear(engine);
    ctx.clearRect(0, 0, w, h);
  };
}
