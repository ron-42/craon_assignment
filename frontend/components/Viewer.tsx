"use client";

import { useEffect, useRef, useState } from "react";
import { api, fileUrl, thumbUrl } from "@/lib/api";
import { clock, span } from "@/lib/format";
import type { Citation, Kind, Moment } from "@/lib/types";
import { Icon } from "./Icon";

export interface Shown {
  id: string;
  name: string;
  kind: Kind;
  citation?: Citation;
  key: number; // changes on every click, so clicking the same citation again seeks again
}

export function Viewer({ shown, onClose }: { shown: Shown; onClose: () => void }) {
  const player = useRef<HTMLVideoElement & HTMLAudioElement>(null);
  const list = useRef<HTMLOListElement>(null);
  const [moments, setMoments] = useState<Moment[]>([]);
  const [time, setTime] = useState(0);
  const [broken, setBroken] = useState(false);
  const { citation } = shown;

  useEffect(() => {
    setBroken(false);
    setMoments([]);
    let current = true;
    if (shown.kind !== "image") api.moments(shown.id).then((m) => current && setMoments(m), () => {});
    return () => { current = false; };
  }, [shown.id, shown.kind]);

  function seek(to: number) {
    const el = player.current;
    if (!el) return;
    el.currentTime = to;
    setTime(to);
    el.play().catch(() => {}); // the browser may refuse to start sound by itself; the position is still right
  }

  useEffect(() => {
    if (citation && citation.start !== null) seek(citation.start);
  }, [shown.key, shown.id, citation]);

  const speech = moments.filter((m) => m.kind === "speech");
  const lines = speech.length ? speech : moments;
  const active = lines.findLastIndex((m) => m.start !== null && time >= m.start - 0.05);

  useEffect(() => {
    const row = list.current?.children[active] as HTMLElement | undefined;
    if (row && list.current) list.current.scrollTo({ top: row.offsetTop - list.current.clientHeight / 3, behavior: "smooth" });
  }, [active, lines.length]);

  const props = { ref: player, src: fileUrl(shown.id), controls: true, preload: "metadata", onTimeUpdate: () => setTime(player.current?.currentTime ?? 0), onError: () => setBroken(true) } as const;

  return (
    <aside className="viewer" aria-label={`Viewing ${shown.name}`}>
      <header className="section-head">
        <h2 title={shown.name}>{shown.name}</h2>
        <button className="icon-button" onClick={onClose} aria-label="Close viewer"><Icon name="close" /></button>
      </header>
      <div className={`stage ${shown.kind}`}>
        {shown.kind === "image" ? <img src={thumbUrl(shown.id, 0, 2048)} alt={citation?.text ?? shown.name} /> : shown.kind === "video" ? <video key={shown.id} playsInline {...props} /> : <audio key={shown.id} {...props} />}
      </div>
      {broken && <p className="notice bad">This browser cannot play this format. Questions about the file still work.</p>}
      {citation && (
        <div className="cited">
          <p>
            <strong>Cited{citation.start !== null ? ` at ${span(citation)}` : ""}</strong>
            {citation.start !== null && <button className="link" onClick={() => seek(citation.start!)}>Play again</button>}
          </p>
          <p>{citation.text}</p>
        </div>
      )}
      {lines.length > 0 && (
        <>
          <h3>{speech.length ? "Transcript" : "What is shown"}</h3>
          <ol className="moments" ref={list}>
            {lines.map((m, i) => (
              <li key={i}>
                <button className={i === active ? "active" : ""} onClick={() => seek(m.start ?? 0)}>
                  <time>{clock(m.start ?? 0)}</time>
                  <span>{m.text}</span>
                </button>
              </li>
            ))}
          </ol>
        </>
      )}
    </aside>
  );
}
