import type { Report, Segment } from "./api";

export type Passage = {
  ids: number[];
  t: number;
  end: number;
  text: string;
  question: boolean;
  keywords: string[];
  rate: number;
  gap: number;
  unsure: Span[];
};
export type Span = [from: number, to: number];
export type Filter = "All" | "Key words" | "Questions";
export const filters: Filter[] = ["All", "Key words", "Questions"];

// Where in a segment's text the recogniser was not sure of what it heard.
function unsure({ text, verify, edited, words = [] }: Segment): Span[] {
  if (!verify || edited) return [];
  const line = text.trim();
  const spans: Span[] = [];
  let from = 0;
  for (const [, , word, probability] of words) {
    const at = line.indexOf(word.trim(), from);
    if (at < 0) continue;
    from = at + word.trim().length;
    if (probability < 0.4) spans.push([at, from]);
  }
  // A line can be doubted as a whole without any one word standing out.
  return spans.length ? spans : [[0, line.length]];
}

// Keep recognition boundaries for captions, edits and timing. Only merge the reading view.
export function passages({
  segments,
  terms,
}: Pick<Report, "segments" | "terms">): Passage[] {
  const rows: Passage[] = [];
  for (const [i, s] of segments.entries()) {
    const last = rows.at(-1);
    if (
      last &&
      last.gap < 1.5 &&
      last.ids.length < 5 &&
      last.text.length + s.text.length < 350 &&
      s.end - last.t < 22 &&
      !/[.?!…]["'”’)]?$/u.test(last.text)
    ) {
      last.ids.push(i);
      last.end = s.end;
      const shift = last.text.length + 1;
      last.unsure.push(
        ...unsure(s).map(([a, b]): Span => [a + shift, b + shift]),
      );
      last.text += " " + s.text.trim();
      last.question ||= s.question;
      last.gap = s.gap;
      last.rate = Math.round(
        (last.text.split(/\s+/).length * 60) /
          Math.max(0.25, last.end - last.t),
      );
    } else {
      rows.push({
        ids: [i],
        t: s.t,
        end: s.end,
        text: s.text.trim(),
        question: s.question,
        keywords: [],
        rate: s.rate,
        gap: s.gap,
        unsure: unsure(s),
      });
    }
  }
  const pattern = highlightPattern(
    terms.map((t) => t.term).filter((t) => t.trim()),
  );
  if (pattern) {
    const scan = new RegExp(pattern.source, pattern.flags + "g");
    for (const row of rows)
      row.keywords = [...new Set(row.text.match(scan) ?? [])];
  }
  return rows;
}
const escapePattern = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

export function inGroup(row: Passage, which: Filter) {
  switch (which) {
    case "Questions":
      return row.question;
    case "Key words":
      return row.keywords.length > 0;
    default:
      return true;
  }
}
export function searchPattern(text: string) {
  const q = text.trim();
  return q ? new RegExp(escapePattern(q).replace(/\s+/g, "\\s+"), "iu") : null;
}
export function highlightPattern(terms: string[]) {
  if (!terms.length) return null;
  const words = [...terms]
    .sort((a, b) => b.length - a.length)
    .map(escapePattern)
    .join("|");
  return new RegExp(
    "(?<![\\p{L}\\p{N}_])(?:" + words + ")(?![\\p{L}\\p{N}_])",
    "iu",
  );
}
