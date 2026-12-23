import {
  Fragment,
  memo,
  type ReactNode,
  type RefObject,
  useCallback,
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
  Pencil,
  Play,
  Search,
} from "lucide-react";
import { fmt, save, type Lesson, type Segment } from "./api";
import { Simplify } from "./Simplify";
import {
  filters,
  highlightPattern,
  inGroup,
  passages,
  searchPattern,
  type Filter,
  type Passage,
  type Span,
} from "./passages";
import "./transcript.css";

export type Correction = { index: number; text: string };
type Props = {
  lesson: Lesson;
  correct?: (items: Correction[]) => Promise<void>;
  settings: () => void;
  pulse: () => void;
  exported: () => void;
  time: number;
  jump: (time: number) => void;
};
// Search hits and keywords can overlap the unsure words, so cut at every edge of both.
function marked(row: Passage, match: RegExp | null) {
  const pattern = match || highlightPattern(row.keywords);
  const hits: Span[] = pattern
    ? Array.from(
        row.text.matchAll(new RegExp(pattern.source, pattern.flags + "g")),
        (m) => [m.index, m.index + m[0].length],
      )
    : [];
  const cuts = [
    ...new Set([0, row.text.length, ...hits.flat(), ...row.unsure.flat()]),
  ].sort((a, b) => a - b);
  return cuts.slice(1).map((to, i) => {
    const from = cuts[i];
    const inside = ([a, b]: Span) => a <= from && to <= b;
    let part: ReactNode = row.text.slice(from, to);
    if (row.unsure.some(inside))
      part = (
        <span className="unsure" title="We may have heard this wrong">
          {part}
        </span>
      );
    if (hits.some(inside))
      part = match ? <mark>{part}</mark> : <strong>{part}</strong>;
    return <Fragment key={from}>{part}</Fragment>;
  });
}
function Editor({
  row,
  segments,
  actions,
  close,
}: {
  row: Passage;
  segments: Segment[];
  actions: RefObject<Pick<Props, "correct">>;
  close: () => void;
}) {
  const [saving, setSaving] = useState(false);
  const [error, fail] = useState("");
  return (
    <form
      className="correction"
      onKeyDown={(e) => {
        if (e.key === "Escape") close();
      }}
      onSubmit={async (e) => {
        e.preventDefault();
        const fields = e.currentTarget.querySelectorAll("textarea");
        const items = Array.from(fields).flatMap((field, i) =>
          field.value === field.defaultValue
            ? []
            : [{ index: row.ids[i], text: field.value }],
        );
        if (!items.length) return close();
        setSaving(true);
        fail("");
        try {
          await actions.current.correct!(items);
          close();
        } catch (x) {
          fail(x instanceof Error ? x.message : "Try again.");
          setSaving(false);
        }
      }}
    >
      {row.ids.map((i, n) => (
        <textarea
          key={i}
          aria-label={"Words from " + fmt(segments[i].t)}
          defaultValue={segments[i].text.trim()}
          maxLength={2000}
          rows={2}
          required
          autoFocus={n === 0}
        />
      ))}
      {error && <p role="alert">{error}</p>}
      <div className="wrap">
        <button className="primary" disabled={saving}>
          {saving ? "Saving…" : "Save words"}
        </button>
        <button type="button" disabled={saving} onClick={close}>
          Cancel
        </button>
      </div>
    </form>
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
  segments,
  editable,
  editing,
  edit,
}: {
  row: Passage;
  now: boolean;
  match: RegExp | null;
  last: boolean;
  details: boolean;
  actions: RefObject<Pick<Props, "jump" | "correct">>;
  segments: Segment[];
  editable: boolean;
  editing: boolean;
  edit: (row?: number) => void;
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
        {editing ? (
          <Editor
            row={row}
            segments={segments}
            actions={actions}
            close={() => edit()}
          />
        ) : (
          <div className="spoken">{marked(row, match)}</div>
        )}
        {details && <small>{timing(row, last)}</small>}
      </div>
      {editable && !editing && (
        <button
          className="correct"
          title="Correct these words"
          aria-label={"Correct the words from " + fmt(row.t)}
          onClick={() => edit(row.ids[0])}
        >
          <Pencil />
        </button>
      )}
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
export function Transcript({
  lesson,
  time,
  jump,
  correct,
  settings,
  pulse,
  exported,
}: Props) {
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
  const [editing, setEditing] = useState<number>();
  const list = useRef<HTMLDivElement>(null);
  const actions = useRef({ jump, correct });
  useLayoutEffect(() => {
    actions.current = { jump, correct };
  }, [jump, correct]);
  const edit = useCallback((row?: number) => {
    // Scrolling with the video would carry the open editor away.
    if (row !== undefined) follow(false);
    setEditing(row);
  }, []);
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
        exported={exported}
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
            segments={report.segments}
            editable={!!correct}
            editing={editing === row.ids[0]}
            edit={edit}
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
        {rows.some((r) => r.unsure.length > 0) && " Dotted words may be wrong."}
      </div>
    </div>
  );
}
