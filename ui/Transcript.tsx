import {
  memo,
  type RefObject,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  AudioLines,
  Sparkles,
  Clock3,
  Download,
  LocateFixed,
  Play,
  Search,
} from "lucide-react";
import { fmt, save, type Lesson } from "./api";
import { Simplify } from "./Simplify";
import {
  filters,
  highlightPattern,
  inGroup,
  passages,
  searchPattern,
  type Filter,
  type Passage,
} from "./passages";
import "./transcript.css";

type Props = {
  lesson: Lesson;
  settings: () => void;
  pulse: () => void;
  time: number;
  jump: (time: number) => void;
};
function marked(row: Passage, match: RegExp | null) {
  const pattern = match || highlightPattern(row.keywords);
  if (!pattern) return row.text;
  return row.text
    .split(new RegExp("(" + pattern.source + ")", pattern.flags))
    .map((part, i) =>
      i % 2 ? (
        match ? (
          <mark key={i}>{part}</mark>
        ) : (
          <strong key={i}>{part}</strong>
        )
      ) : (
        part
      ),
    );
}
// Keep passage rendering independent of the player's frequent time updates.
const PassageRow = memo(function PassageRow({
  row,
  now,
  match,
  last,
  details,
  actions,
}: {
  row: Passage;
  now: boolean;
  match: RegExp | null;
  last: boolean;
  details: boolean;
  actions: RefObject<Pick<Props, "jump">>;
}) {
  return (
    <article
      className={"segment passage" + (now ? " speaking" : "")}
      aria-current={now ? "true" : undefined}
    >
      <button
        className="time"
        aria-label={"Play from " + fmt(row.t)}
        onClick={() => actions.current.jump(row.t)}
      >
        {now ? <AudioLines /> : <Play fill="currentColor" />}
        {fmt(row.t)}
      </button>
      <div className="words">
        <div className="spoken">{marked(row, match)}</div>
        {details && <small>{timing(row, last)}</small>}
      </div>
    </article>
  );
});
function timing(row: Passage, last: boolean) {
  const gap = Number(row.gap.toFixed(1));
  const after = last ? "the end" : "the next line";
  return (
    row.rate +
    " words a minute · " +
    (gap
      ? gap + (gap === 1 ? " second" : " seconds") + " before " + after
      : "No pause before " + after)
  );
}
export function Transcript({ lesson, time, jump, settings, pulse }: Props) {
  const {
    report,
    profile: { title },
  } = lesson;
  const [simplify, mode] = useState(
    () => new URLSearchParams(location.search).get("view") === "simplify",
  );
  const [query, search] = useState("");
  const [group, filter] = useState<Filter>("All");
  const [following, follow] = useState(true);
  const [details, show] = useState(false);
  const list = useRef<HTMLDivElement>(null);
  const actions = useRef({ jump });
  useLayoutEffect(() => {
    actions.current = { jump };
  }, [jump]);
  const rows = useMemo(() => passages(report), [report]);
  const match = useMemo(() => searchPattern(query), [query]);
  const matched = useMemo(
    () => (match ? rows.filter((row) => match.test(row.text)) : rows),
    [rows, match],
  );
  const visible = useMemo(
    () => matched.filter((row) => inGroup(row, group)),
    [matched, group],
  );
  const active = rows.findIndex((r) => time >= r.t && time < r.end);
  const playing = rows[active];
  const restricted = group !== "All" || !!match;
  function clear() {
    search("");
    filter("All");
  }
  function toggleFollow() {
    if (!following) clear();
    follow(!following);
  }
  useLayoutEffect(() => {
    if (list.current) list.current.scrollTop = 0;
  }, [query, group]);
  useLayoutEffect(() => {
    const area = list.current;
    if (!area || !following || !playing) return;
    const current = area.querySelector<HTMLElement>('[aria-current="true"]');
    if (!current) return;
    const delta =
      current.getBoundingClientRect().top - area.getBoundingClientRect().top;
    if (delta < 3 || delta + current.offsetHeight > area.clientHeight - 8) {
      // Leave whole passages above the current one for context.
      let space = 6;
      let previous = current.previousElementSibling as HTMLElement | null;
      while (
        previous &&
        space + previous.offsetHeight <=
          Math.min(
            area.clientHeight * 0.46,
            area.clientHeight - current.offsetHeight - 10,
          )
      ) {
        space += previous.offsetHeight;
        previous = previous.previousElementSibling as HTMLElement | null;
      }
      area.scrollTop += delta - space;
    }
  }, [playing, following, details, simplify]);
  const download = () =>
    save(
      "Cadence transcript.txt",
      [title, ...rows.map((r) => fmt(r.t) + "  " + r.text)].join("\n\n"),
    );
  if (simplify && rows.length)
    return (
      <Simplify
        lesson={lesson}
        jump={jump}
        back={() => mode(false)}
        settings={settings}
        pulse={pulse}
      />
    );
  if (!rows.length)
    return (
      <div className="box">
        <h3>No transcript yet</h3>
        <p>
          We couldn’t hear enough English speech to write it down. Check the
          sound and try a clearer recording.
        </p>
      </div>
    );
  return (
    <div className="reading">
      <div className="readerTop">
        <div className="between">
          <h2>
            Transcript{" "}
            <small>
              {report.wordCount === null
                ? "word count unavailable"
                : report.wordCount.toLocaleString() + " words"}
            </small>
          </h2>
          <button
            className="text"
            onClick={download}
            title="Download the full transcript"
          >
            <Download />
            Save text
          </button>
        </div>
        <button className="simplifyBtn" onClick={() => mode(true)}>
          <Sparkles />
          Simplify my explanation
        </button>
        <label className="search">
          <Search />
          <input
            type="search"
            aria-label="Search transcript"
            placeholder="Find a word or phrase"
            maxLength={250}
            value={query}
            onChange={(e) => {
              follow(false);
              search(e.target.value);
            }}
          />
        </label>
        <div className="readerFilters" role="group" aria-label="Show passages">
          {filters.map((f) => (
            <button
              key={f}
              aria-pressed={group === f}
              onClick={() => {
                follow(false);
                filter(f);
              }}
            >
              {f}
            </button>
          ))}
        </div>
        <div className="readerControls">
          <button
            aria-pressed={following}
            title={
              following
                ? "Stop scrolling with the video"
                : restricted
                  ? "Clear the filters and follow the video"
                  : "Find the current line and follow the video"
            }
            onClick={toggleFollow}
          >
            <LocateFixed />
            {following ? "Following video" : "Follow video"}
          </button>
          <button aria-pressed={details} onClick={() => show(!details)}>
            <Clock3 />
            {details ? "Hide timing" : "Show timing"}
          </button>
        </div>
        {restricted && (
          <div className="readerStatus between">
            <small role="status">
              {visible.length} {visible.length === 1 ? "passage" : "passages"}
            </small>
            <button onClick={clear}>Clear filters</button>
          </div>
        )}
      </div>
      <div
        className="passages"
        ref={list}
        tabIndex={0}
        role="region"
        aria-label="Lesson transcript"
        onWheel={(e) => {
          if (e.deltaY) follow(false);
        }}
        onTouchMove={() => follow(false)}
        onKeyDown={(e) => {
          if (
            [
              "ArrowUp",
              "ArrowDown",
              "PageUp",
              "PageDown",
              "Home",
              "End",
            ].includes(e.key)
          )
            follow(false);
        }}
        onPointerDown={(e) => {
          if (e.target === e.currentTarget) follow(false);
        }}
      >
        {visible.map((row) => (
          <PassageRow
            key={row.ids[0]}
            row={row}
            now={playing === row}
            match={match}
            last={row === rows.at(-1)}
            details={details}
            actions={actions}
          />
        ))}
        {!visible.length && (
          <div className="nothing">
            <Search />
            <b>No matching passages</b>
            <p>
              Try a shorter phrase or clear the filters to see the whole lesson.
            </p>
          </div>
        )}
      </div>
      <div className="readerHint">
        {report.speech && !report.speech.partial
          ? "Speech checked automatically. "
          : "Automatic transcript. "}
        Select a time to listen.
      </div>
    </div>
  );
}
