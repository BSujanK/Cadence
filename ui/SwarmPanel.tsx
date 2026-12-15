import { useMemo, useState, type ReactNode } from "react";
import { motion } from "motion/react";
import {
  ChevronDown,
  Download,
  MessagesSquare,
  Orbit,
  Star,
} from "lucide-react";
import { fmt, save, type Report } from "./api";
import { simulate, mixes, type Mix } from "./swarm";
import "./swarm.css";

const colors = [
  "#ff906b",
  "#87c3f6",
  "#bda2ff",
  "#a4db93",
  "#ffbd59",
  "#fb9cbc",
  "#81dad3",
  "#ffad76",
  "#9cb4ff",
  "#e6abf7",
  "#a3dce7",
  "#f8cc6b",
];
function Avatar({ i }: { i: number }) {
  const specs = i % 4 === 1,
    x = (i % 3) - 1;
  return (
    <svg className="learner" viewBox="0 0 40 40" aria-hidden="true">
      <g transform={"rotate(" + x * 6 + " 20 20)"} fill={colors[i]}>
        {i % 3 === 0 ? (
          <circle cx="20" cy="20" r="18" />
        ) : i % 3 === 1 ? (
          <rect x="3" y="3" width="34" height="34" rx="11" />
        ) : (
          <path d="M4 33Q-3 26 7 12Q21 -9 33 13Q44 34 30 37Q8 40 4 33" />
        )}
        <g fill="#28223c" transform={"translate(" + x + " 0)"}>
          <rect
            className="pupil"
            x="12"
            y="15"
            width="3.3"
            height="6.3"
            rx="2"
          />
          <rect
            className="pupil"
            x="24.7"
            y="15"
            width="3.3"
            height="6.3"
            rx="2"
          />
          <g
            fill="none"
            stroke="#28223c"
            strokeWidth="1.7"
            strokeLinecap="round"
          >
            {specs && (
              <>
                <circle cx="13.5" cy="18" r="5.4" />
                <circle cx="26.5" cy="18" r="5.4" />
                <path d="M19 18h2" />
              </>
            )}
            <path d={i % 2 === 0 ? "M16 25q4 5 8 0" : "M17 26q3 2 7 -1"} />
          </g>
        </g>
      </g>
    </svg>
  );
}

const categoryNames = {
  Terms: "New words",
  Pace: "Speaking speed",
  Pause: "Time to answer",
  Pitch: "Changes in your voice",
  Hands: "Hand movements",
};
const reasons = {
  Terms: "some new words came up quickly or needed an example",
  Pace: "parts of the lesson went by quickly",
  Pause: "there was little time to answer a question",
  Pitch: "a key word may have been hard to hear",
  Hands: "there was a lot of movement during an explanation",
};
type Props = {
  report: Report;
  title: string;
  demo: boolean;
  replies: number;
  stamp: (time: number) => ReactNode;
  initialReplies?: boolean;
  children: ReactNode;
};
export function SwarmPanel({
  report,
  title,
  demo,
  replies,
  stamp,
  children,
  initialReplies = false,
}: Props) {
  const [human, setHuman] = useState(initialReplies);
  const [mix, change] = useState<Mix>("Mixed");
  const [selected, select] = useState(0);
  const result = useMemo(() => simulate(report, mix), [report, mix]);
  function panel() {
    if (!result)
      return (
        <div className="box">
          <h3>More speech needed</h3>
          <p>
            Check the transcript for mistakes. The simulation needs at least
            four words spoken over a second or more, with no words marked for
            review. You can still read the class replies.
          </p>
        </div>
      );
    const { agents, topics, average, winner, reviewed, terms } = result;
    const a = agents[selected];
    const impacts = a.breakdown
      .filter((b) => b.points > 0)
      .sort((x, y) => y.points - x.points);
    const why = impacts.length
      ? "The main reason for " +
        a.name +
        "’s rating is that " +
        reasons[impacts[0].kind] +
        "."
      : "We didn’t find anything that would make the parts we checked harder for " +
        a.name +
        " to follow.";
    const spread = agents.map((s) => s.rating);
    const download = () =>
      save(
        "Cadence simulated class.txt",
        [
          "SIMULATION ONLY · These students are fictional. No one submitted these ratings.",
          title,
          mix +
            " experience · " +
            agents.length +
            " simulated students · " +
            average.toFixed(1) +
            " / 5 clarity",
          reviewed + " passages reviewed · " + terms + " terms",
          "",
          "What the simulated class would like to hear again",
          ...topics.map(
            (t) =>
              fmt(t.t) +
              " · " +
              t.title +
              " · " +
              t.votes +
              (t.votes === 1 ? " vote · " : " votes · ") +
              t.action,
          ),
          "",
          "How each simulated student rated the lesson",
          ...agents.map((s) =>
            [
              s.name + " · " + s.focus + " · " + s.rating + "/5",
              s.pick
                ? fmt(s.pick.t) +
                  " " +
                  s.pick.prompt +
                  "\n" +
                  s.pick.evidence +
                  "\nTry this next time. " +
                  s.pick.action +
                  "\nFrom the transcript · “" +
                  s.pick.quote +
                  "”"
                : "No part stood out as difficult.",
              s.vote
                ? "Would revisit · " + s.vote.title + " at " + fmt(s.vote.t)
                : "No vote",
              "",
            ].join("\n"),
          ),
          "Use these suggestions to practice. Ask the class a question to check what they understood.",
        ].join("\n"),
      );
    return (
      <>
        <section className="swarm">
          <div className="between">
            <span className="sim-label">
              <Orbit /> Simulated class
            </span>
            <select
              aria-label="Class experience"
              value={mix}
              onChange={(e) => change(e.target.value as Mix)}
            >
              {mixes.map((m) => (
                <option key={m} value={m}>
                  {m === "New"
                    ? "New to the topic"
                    : m === "Mixed"
                      ? "Mixed experience"
                      : "Knows the basics"}
                </option>
              ))}
            </select>
          </div>
          <div className="scoreline" aria-live="polite">
            <motion.strong
              key={mix}
              initial={{ opacity: 0, y: 3 }}
              animate={{ opacity: 1, y: 0 }}
            >
              {average.toFixed(1)}
              <small> / 5</small>
            </motion.strong>
            <div>
              <b>Lecture clarity</b>
              <small>
                {agents.length} ratings · Range {Math.min(...spread)}–
                {Math.max(...spread)}
              </small>
            </div>
          </div>
          <div
            className="swarmGrid"
            role="group"
            aria-label="Individual simulated ratings"
          >
            {agents.map((s, i) => (
              <motion.button
                key={s.name}
                initial={{ opacity: 0, y: 4 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: i * 0.018 }}
                aria-pressed={i === selected}
                aria-label={s.name + ", " + s.rating + " out of 5, " + s.focus}
                onClick={() => select(i)}
              >
                <Avatar i={i} />
                <span>{s.name}</span>
                <b>
                  <Star fill="currentColor" />
                  {s.rating}
                </b>
              </motion.button>
            ))}
          </div>
          <motion.div
            className="studentDetail"
            key={selected + mix}
            drag="x"
            dragMomentum={false}
            dragConstraints={{ left: 0, right: 0 }}
            dragElastic={0.27}
            onDragEnd={(_, info) => {
              if (Math.abs(info.offset.x) > 60)
                select(
                  (selected + (info.offset.x < 0 ? 1 : -1) + agents.length) %
                    agents.length,
                );
            }}
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
          >
            <div className="between">
              <b>
                {a.name} · {a.focus}
              </b>
              {a.pick && stamp(a.pick.t)}
            </div>
            {a.pick ? (
              <>
                <p className="learnerVoice">{a.pick.prompt}</p>
                <small>{a.pick.evidence}</small>
                <div className="nextTime">
                  <b>Try this next time</b>
                  <p>{a.pick.action}</p>
                </div>
              </>
            ) : (
              <p>No particular part stood out as difficult for {a.name}.</p>
            )}
            <details>
              <summary>
                Why {a.name} gave this lesson {a.rating}/5 <ChevronDown />
              </summary>
              <p>{why}</p>
              {a.pick && (
                <>
                  <b>From the transcript</b>
                  <p>“{a.pick.quote}”</p>
                </>
              )}
              {a.vote && a.vote.id !== a.pick?.id && (
                <p>
                  After seeing the other suggestions, {a.name} voted to revisit{" "}
                  {fmt(a.vote.t)}.
                </p>
              )}
              <details>
                <summary>
                  See the numbers <ChevronDown />
                </summary>
                <p>
                  This profile allows for about {a.pace} words a minute,{" "}
                  {a.capacity} new {a.capacity === 1 ? "word" : "words"} at a
                  time and {Number(a.pause.toFixed(1))}{" "}
                  {Number(a.pause.toFixed(1)) === 1 ? "second" : "seconds"} to
                  think after a question.
                </p>
                <small>
                  Each rating starts at 5. These are the points taken off before
                  rounding to the nearest whole number.
                </small>
                <div className="deduct">
                  {a.breakdown.map((b) => (
                    <div key={b.kind} className="between">
                      <span>{categoryNames[b.kind]}</span>
                      <small>
                        {!b.count
                          ? "Couldn’t check"
                          : b.points === 0
                            ? "None"
                            : b.points < 0.005
                              ? "Under 0.01"
                              : b.points.toFixed(2)}
                      </small>
                    </div>
                  ))}
                </div>
                <small>
                  Anything we couldn’t check leaves the rating unchanged.
                </small>
              </details>
            </details>
          </motion.div>
          <small className="swipeHint">
            Pick a student or swipe the comment to read another.
          </small>
        </section>
        <small className="simulationNote">
          {demo
            ? "These ratings and the demo replies are examples. No students took part."
            : "These are practice ratings. Choose Class replies to see what your students said."}
        </small>
        <section className="swarmVotes">
          <div className="between">
            <h3>What to revisit</h3>
            <button className="text" onClick={download}>
              <Download />
              Save simulation
            </button>
          </div>
          <p>
            Each simulated student can pick one part to hear again. The most
            popular choice comes first.
          </p>
          {winner ? (
            <>
              {topics
                .filter((t) => t.votes)
                .map((t) => (
                  <div className="nomination" key={t.id}>
                    <div className="between">
                      <b>{t.title}</b>
                      {stamp(t.t)}
                    </div>
                    <div className="voteRow">
                      <div>
                        <motion.i
                          initial={{ width: 0 }}
                          animate={{
                            width: (100 * t.votes) / agents.length + "%",
                          }}
                        />
                      </div>
                      <small>
                        {t.votes} / {agents.length}
                      </small>
                    </div>
                  </div>
                ))}
              <div className="suggestion">
                <b>Try at {fmt(winner.t)}</b>
                <p>{winner.action}</p>
              </div>
            </>
          ) : (
            <p>
              No one in the simulation asked for a repeat. Ask your class what
              they’d like to go over.
            </p>
          )}
        </section>
        <details className="swarmMethod">
          <summary>
            How this simulation works <ChevronDown />
          </summary>
          <p>
            Cadence uses 12 sets of rules to imagine how different students
            might follow a lesson. Change the class experience to try a group
            that’s new to the topic or already knows the basics.
          </p>
          <p>
            We checked {reviewed} of {report.segments.length} parts of the
            transcript and found {terms} key {terms === 1 ? "word" : "words"}.
            We skip very short sections and words the transcript marks for
            review.
          </p>
          <p>
            Each profile pays more attention to different things, such as new
            words, how fast you talk or how long you wait for answers. Each gets
            a separate rating before the vote. Popular suggestions get a small
            advantage in the vote.
          </p>
          <p>
            These ratings can help you practice. To find out what students
            understood, ask them to use the idea in a new example.
          </p>
        </details>
      </>
    );
  }
  return (
    <div className="stack pulseWrap">
      <div className="strip" role="group" aria-label="Feedback source">
        <button
          className={!human ? "on" : ""}
          aria-pressed={!human}
          onClick={() => setHuman(false)}
        >
          <Orbit />
          Simulation
        </button>
        <button
          className={human ? "on" : ""}
          aria-pressed={human}
          onClick={() => setHuman(true)}
        >
          <MessagesSquare />
          {demo ? "Demo" : "Class"} replies ({replies})
        </button>
      </div>
      {human ? children : panel()}
    </div>
  );
}
