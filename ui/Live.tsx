import { useState, useEffect, useRef } from "react";
import { QRCodeSVG } from "qrcode.react";
import { Phone } from "@lucasmarkes/hairline/react";
import { Badge } from "@astryxdesign/core/Badge";
import {
  QrCode,
  Link2,
  ExternalLink,
  Wifi,
  Check,
  Maximize,
  Minimize,
  ArrowRight,
} from "lucide-react";
import { api, type Lesson } from "./api";
export type Room =
  | { active: false; busy?: boolean }
  | {
      active: true;
      url: string;
      uid: string;
      expires: number;
      title: string;
      rev: number;
      sent: number;
    };
export function useRoom(
  name: string | null,
  doc: Lesson | undefined,
  setDoc: (fn: (d: Lesson | undefined) => Lesson | undefined) => void,
) {
  const [room, setRoom] = useState<Room>({ active: false }),
    [lost, offline] = useState(false);
  const id = doc?.id,
    rev = doc?.rev,
    previous = useRef<Room>({ active: false });
  useEffect(() => {
    if (!name) {
      setRoom({ active: false });
      offline(false);
      return;
    }
    let disposed = false,
      timer = 0;
    async function poll() {
      try {
        const status = await api<Room>("live");
        if (disposed) return;
        offline(false);
        setRoom((old) =>
          JSON.stringify(old) === JSON.stringify(status) ? old : status,
        );
        const ended =
          previous.current.active &&
          !status.active &&
          previous.current.uid === id;
        previous.current = status;
        if (
          id &&
          id !== "example" &&
          (ended ||
            (status.active && status.uid === id && status.rev !== (rev ?? 0)))
        ) {
          const latest = await api<Lesson>("lesson/" + id);
          if (!disposed)
            setDoc((old) =>
              old?.id === id && old.rev < latest.rev ? latest : old,
            );
        }
      } catch {
        if (!disposed) offline(true);
      }
      if (!disposed) timer = window.setTimeout(poll, room.active ? 2000 : 8000);
    }
    poll();
    return () => {
      disposed = true;
      clearTimeout(timer);
    };
  }, [name, id, rev, room.active]);
  return { room, setRoom, lost };
}
export function Live({
  doc,
  room,
  setRoom,
  add,
  view,
  lost,
}: {
  doc?: Lesson;
  room: Room;
  setRoom: (r: Room) => void;
  add: () => void;
  view: (id: string) => void;
  lost: boolean;
}) {
  const [addresses, networks] = useState<string[]>(),
    [labels, setLabels] = useState<Record<string, string>>({}),
    [address, select] = useState(""),
    [error, fail] = useState(""),
    [working, busy] = useState(false),
    [copied, copy] = useState(false),
    [large, project] = useState(false);
  const sample = !doc || doc.id === "example";
  useEffect(() => {
    if (room.active || sample) return;
    api<{ addresses: string[]; labels: Record<string, string> }>(
      "live/networks",
    )
      .then((x) => {
        networks(x.addresses);
        setLabels(x.labels);
        select(x.addresses[0] || "");
      })
      .catch((e) => fail(e.message));
  }, [sample, room.active]);
  async function change() {
    busy(true);
    fail("");
    try {
      const uid = room.active ? room.uid : doc?.id;
      const r = await api<Room>(
        "lesson/" + uid + "/live",
        room.active ? "DELETE" : "POST",
        room.active ? undefined : { address, rev: doc?.rev },
      );
      setRoom(r);
      project(false);
    } catch (e) {
      fail(e instanceof Error ? e.message : "Please try again.");
    } finally {
      busy(false);
    }
  }
  if (room.active)
    return (
      <div className={"roomPanel" + (large ? " projecting" : "")}>
        <div className="between">
          <Badge
            label={lost ? "Reconnecting" : "Collecting replies"}
            variant={lost ? "neutral" : "success"}
          />
          <button className="text" onClick={() => project(!large)}>
            {large ? <Minimize /> : <Maximize />}
            {large ? "Smaller code" : "Larger code"}
          </button>
        </div>
        <h3>{room.title}</h3>
        <p>Join the same Wi-Fi and scan with your camera.</p>
        <div className="codeSquare">
          <QRCodeSVG
            value={room.url}
            size={480}
            level="M"
            marginSize={4}
            title="Scan to give feedback"
          />
        </div>
        <div className="responseCount" role="status">
          {room.sent} {room.sent === 1 ? "reply" : "replies"} this session
        </div>
        <p>
          Open until{" "}
          {new Date(room.expires * 1000).toLocaleTimeString([], {
            hour: "numeric",
            minute: "2-digit",
          })}
          . Keep Cadence running.
        </p>
        <div className="wrap shareTools">
          <button
            className="lineBtn"
            onClick={async () => {
              try {
                await navigator.clipboard.writeText(room.url);
                copy(true);
                setTimeout(() => copy(false), 2500);
              } catch {
                fail("Select and copy the link below.");
              }
            }}
          >
            {copied ? <Check /> : <Link2 />}
            {copied ? "Copied" : "Copy link"}
          </button>
          <a href={room.url} target="_blank" rel="noreferrer">
            Student page <ExternalLink />
          </a>
          <button className="primary" onClick={() => view(room.uid)}>
            See replies <ArrowRight />
          </button>
        </div>
        {error && (
          <p role="alert">
            {error}{" "}
            <input
              readOnly
              value={room.url}
              onFocus={(e) => e.target.select()}
            />
          </p>
        )}
        <button className="endRoom" disabled={working} onClick={change}>
          End check-in
        </button>
        <details>
          <summary>Can’t connect?</summary>
          <p>
            Use the same trusted Wi-Fi. Some school networks block connections
            between devices. If needed, end this check-in, choose the Wi-Fi
            address and try again, or use the offline form.
          </p>
        </details>
      </div>
    );
  return (
    <div className="roomPanel setup">
      <div className="roomArt">
        <Phone className="phoneFigure" theme="light" intensity={0.8} />
      </div>
      <h3>
        {sample ? "Try the student experience" : "Collect feedback from phones"}
      </h3>
      {sample ? (
        <>
          <p>
            Preview the sample check-in. To collect live replies, open one of
            your own lessons or upload a recording.
          </p>
          <a
            href="/checkin.html#preview"
            target="_blank"
            rel="noreferrer"
            className="previewLink"
          >
            Preview student form <ExternalLink />
          </a>
          <button className="primary" onClick={add}>
            New lesson <ArrowRight />
          </button>
        </>
      ) : (
        <>
          <p>
            Students scan a QR code and reply without signing in. Keep this
            computer on the same trusted Wi-Fi for up to 30 minutes.
          </p>
          <div className="networkBox">
            <Wifi />
            <label>
              Classroom network address
              <select
                value={address}
                onChange={(e) => select(e.target.value)}
                disabled={!addresses?.length}
              >
                {addresses?.length ? (
                  addresses.map((x) => (
                    <option key={x} value={x}>
                      {labels[x] ? labels[x] + " (" + x + ")" : x}
                    </option>
                  ))
                ) : (
                  <option value="">
                    {addresses
                      ? "No local network found"
                      : "Looking for a network…"}
                  </option>
                )}
              </select>
            </label>
          </div>
          <small>
            {addresses && !addresses.length
              ? "Connect to Wi-Fi and reopen this window, or use the offline form."
              : "Choose this computer’s Wi-Fi address. Anyone with the link on this network can reply. The local connection uses unencrypted HTTP. Keep personal details out of replies."}
          </small>
          {room.busy && (
            <p>Another class is using live feedback on this computer.</p>
          )}
          <button
            className="primary"
            disabled={!address || working || room.busy}
            onClick={change}
          >
            <QrCode />
            {working ? "Opening…" : "Start check-in"}
          </button>
        </>
      )}
      {error && <p role="alert">{error}</p>}
    </div>
  );
}
