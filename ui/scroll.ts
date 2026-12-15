import Lenis from "lenis";
import { gsap } from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
export function start() {
  gsap.registerPlugin(ScrollTrigger);
  const smooth = new Lenis({
    lerp: 0.16,
    smoothWheel: true,
    prevent: (node) =>
      node instanceof Element &&
      !!node.closest(
        "dialog,.panel,.inkOptions,textarea,select,.tape,[popover]",
      ),
  });
  smooth.on("scroll", ScrollTrigger.update);
  const tick = (time: number) => smooth.raf(time * 1000);
  gsap.ticker.add(tick);
  const header = document.querySelector("header")!;
  const trigger = ScrollTrigger.create({
    start: 70,
    end: 999999,
    onToggle: (self) => header.classList.toggle("afloat", self.isActive),
  });
  return () => {
    header.classList.remove("afloat");
    trigger.kill();
    gsap.ticker.remove(tick);
    smooth.destroy();
  };
}
