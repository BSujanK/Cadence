import { useState, useEffect, useRef, useMemo } from "react";
import {
  Play,
  Pause,
  Volume2,
  VolumeX,
  Maximize,
  AudioLines,
  Hand,
  BookOpen,
  Captions,
  Rewind,
  FastForward,
} from "lucide-react";
import { fmt, pitchLevel, type Lesson } from "./api";

function Trace({
  d,
  seek,
  time,
}: {
  d: Lesson;
  seek: (n: number) => void;
  time: number;
}) {
  const r = d.report;
  const [hover, preview] = useState<number>();
  const pos = Math.floor((hover ?? time) * 5);
  const concept = r.terms.find((t) => Math.abs(t.t - (hover ?? time)) < 1.5);
  const graph = useMemo(() => {
    const track = r.voice.track,
      g = r.gestures;
    const bins = (a: number[], fn: (b: number[]) => number) =>
      Array.from({ length: 144 }, (_, i) =>
        fn(
          a.slice(
            Math.floor((i * a.length) / 144),
            Math.max(
              Math.floor((i * a.length) / 144) + 1,
              Math.floor(((i + 1) * a.length) / 144),
            ),
          ),
        ),
      );
    const voice = bins(track, (v) => {
      const b = v.filter(Boolean);
      return b.length
        ? Math.min(
            37,
            Math.max(
              4,
              18 +
                13 *
                  Math.log2(
                    b.reduce((a, b) => a + b, 0) /
                      b.length /
                      (r.voice.median || 1),
                  ) *
                  1.7,
            ),
          )
        : 1;
    });
    const hands = bins(g.visible, (b) => (b.some(Boolean) ? 1 : 0)),
      move = bins(g.motion, (b) => Math.max(0, ...b));
    return (
      <svg
        className="tracks"
        preserveAspectRatio="none"
        viewBox="0 0 720 102"
        aria-hidden
      >
        <defs>
          <linearGradient id="voice" x1="0" y1="0" x2="0" y2="1">
            <stop stopColor="#ff9657" />
            <stop offset="1" stopColor="#f24361" />
          </linearGradient>
        </defs>
        {voice.map((n, i) => (
          <rect
            key={i}
            x={i * 5}
            width={3.5}
            height={n}
            y={20 - n / 2}
            rx={1.7}
            fill="url(#voice)"
            opacity={n === 1 ? 0.38 : 1}
          />
        ))}
        <rect y="49" width="720" height="12" fill="#f2effb" rx="4" />
        {hands.map((n, i) =>
          n ? (
            <rect
              key={i}
              x={i * 5}
              width={4.5}
              height={12}
              y={49}
              fill="#8763e8"
              rx="1"
              opacity={0.4 + Math.min(0.6, move[i])}
            />
          ) : null,
        )}
        <rect y="87" width="720" height="2" fill="#e2ebf6" />
        {r.terms.map((t) => (
          <rect
            key={t.term}
            x={(t.t * 714) / r.duration}
            y="81"
            rx="2"
            width="6"
            height="14"
            fill="#2083bb"
          />
        ))}
      </svg>
    );
  }, [d]);
  return (
    <div className="timeline">
      <div className="labels">
        <span>
          <AudioLines />
          Pitch
        </span>
        <span>
          <Hand />
          Hands
        </span>
        <span>
          <BookOpen />
          Terms
        </span>
      </div>
      <div
        className="graph"
        onPointerLeave={() => preview(undefined)}
        onPointerMove={(e) => {
          const b = e.currentTarget.getBoundingClientRect();
          preview(
            Math.max(
              0,
              Math.min(r.duration, ((e.clientX - b.x) / b.width) * r.duration),
            ),
          );
        }}
      >
        {graph}
        {hover !== undefined && (
          <div
            className="readout"
            style={{
              left:
                Math.min(75, Math.max(25, (hover / r.duration) * 100)) + "%",
            }}
          >
            {fmt(hover)} ·{" "}
            {r.voice.track[pos] && r.voice.median
              ? pitchLevel(r.voice.track[pos], r.voice.median)
              : "No pitch reading"}{" "}
            ·{" "}
            {r.gestures.visible[pos]
              ? r.gestures.visible[pos] === 1
                ? "1 hand"
                : "2 hands"
              : r.gestures.visible.length
                ? "No hand visible"
                : "Hands not checked"}
            {concept ? " · " + concept.term : ""}
          </div>
        )}
        <div
          className="needle"
          style={{ left: (time / r.duration) * 100 + "%" }}
        />
        <input
          type="range"
          aria-label="Seek in lesson"
          min={0}
          max={r.duration}
          step={0.1}
          value={time}
          onChange={(e) => seek(+e.target.value)}
        />
        <div className="ticks">
          {[0, 1, 2, 3, 4].map((i) => (
            <span key={i}>{fmt((i * r.duration) / 4)}</span>
          ))}
        </div>
      </div>
    </div>
  );
}

export function Player({
  d,
  seek,
  time,
  setTime,
  player,
}: {
  d: Lesson;
  seek: (t: number) => void;
  time: number;
  setTime: (v: number) => void;
  player: React.RefObject<HTMLVideoElement | null>;
}) {
  const [running, run] = useState(false),
    [muted, mute] = useState(false),
    [speed, rate] = useState(1),
    [subs, caption] = useState(false);
  const shell = useRef<HTMLDivElement>(null);
  const active = d.report.segments.find((s) => s.t <= time && s.end > time);
  const toggle = () => {
    const v = player.current;
    if (v) v.paused ? v.play().catch(() => {}) : v.pause();
  };
  useEffect(() => {
    const v = player.current;
    if (v) v.playbackRate = speed;
  }, [speed]);
  return (
    <div className="viewer">
      <div className="screen" ref={shell}>
        <video
          ref={player}
          src={"/api/video/" + d.id}
          playsInline
          preload="auto"
          muted={muted}
          onLoadedMetadata={() => {
            if (player.current && d.id === "example")
              player.current.currentTime = 29.62;
          }}
          onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
          onPlay={() => run(true)}
          onPause={() => run(false)}
          onClick={toggle}
        />
        {!running && (
          <button
            aria-label="Play recording"
            className="bigPlay"
            onClick={toggle}
          >
            <Play fill="currentColor" size={26} />
          </button>
        )}
        {subs && active && <div className="subs">{active.text}</div>}
        <div className="controls">
          <div className="scrub">
            <div style={{ width: (time / d.report.duration) * 100 + "%" }} />
            <input
              type="range"
              aria-label="Playback position"
              value={time}
              min="0"
              max={d.report.duration}
              step=".1"
              onChange={(e) => seek(Number(e.target.value))}
            />
          </div>
          <button title={running ? "Pause" : "Play"} onClick={toggle}>
            {running ? <Pause fill="white" /> : <Play fill="white" />}
          </button>
          <button
            className="skip"
            title="Back five seconds"
            onClick={() => seek(time - 5)}
          >
            <Rewind />
          </button>
          <button
            className="skip"
            title="Forward five seconds"
            onClick={() => seek(time + 5)}
          >
            <FastForward />
          </button>
          <span>
            {fmt(time)} <em>/ {fmt(d.report.duration)}</em>
          </span>
          <i />
          <button
            title="Playback speed"
            onClick={() =>
              rate(
                (
                  { 1: 1.25, 1.25: 1.5, 1.5: 2, 2: 0.75, 0.75: 1 } as Record<
                    number,
                    number
                  >
                )[speed],
              )
            }
          >
            {speed}×
          </button>
          <button
            title="Captions"
            aria-pressed={subs}
            onClick={() => caption(!subs)}
          >
            <Captions />
          </button>
          <button
            title={muted ? "Unmute" : "Mute"}
            onClick={() => mute(!muted)}
          >
            {muted ? <VolumeX /> : <Volume2 />}
          </button>
          <button
            title="Fullscreen"
            onClick={() =>
              document.fullscreenElement
                ? document.exitFullscreen()
                : shell.current?.requestFullscreen()
            }
          >
            <Maximize />
          </button>
        </div>
      </div>
      <Trace d={d} time={time} seek={seek} />
    </div>
  );
}
