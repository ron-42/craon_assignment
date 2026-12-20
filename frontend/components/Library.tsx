"use client";

import { useState } from "react";
import { thumbUrl } from "@/lib/api";
import { clock, fileSize } from "@/lib/format";
import type { Media } from "@/lib/types";
import { Icon } from "./Icon";

interface Props {
  media: Media[];
  scope: Set<string>;
  adding: boolean;
  onAdd: () => void;
  onToggle: (id: string) => void;
  onClearScope: () => void;
  onOpen: (m: Media) => void;
  onRemove: (m: Media) => void;
  onRetry: (m: Media) => void;
}

export function Library({ media, scope, adding, onAdd, onToggle, onClearScope, onOpen, onRemove, onRetry }: Props) {
  return (
    <section className="library" aria-label="Library">
      <header className="section-head">
        <h2>Library</h2>
        <button className="button small" onClick={onAdd} disabled={adding}>
          <Icon name="plus" size={15} /> {adding ? "Adding…" : "Add files"}
        </button>
      </header>
      {media.length > 1 && (
        <p className="scope-note" aria-live="polite">
          {scope.size ? (
            <>
              Asking about {scope.size} of {media.length} files. <button className="link" onClick={onClearScope}>Use all</button>
            </>
          ) : (
            "Asking about all files. Tick some to narrow it down."
          )}
        </p>
      )}
      <ul className="files">
        {media.map((m) => (
          <Row key={m.id} m={m} selected={scope.has(m.id)} {...{ onToggle, onOpen, onRemove, onRetry }} />
        ))}
      </ul>
    </section>
  );
}

type RowProps = { m: Media; selected: boolean } & Pick<Props, "onToggle" | "onOpen" | "onRemove" | "onRetry">;

function Row({ m, selected, onToggle, onOpen, onRemove, onRetry }: RowProps) {
  const [confirming, setConfirming] = useState(false);
  const busy = m.status === "queued" || m.status === "processing";

  if (confirming)
    return (
      <li className="file confirm">
        <p>Remove {m.name}? Your original file stays where it is.</p>
        <div className="row-actions">
          <button className="button small danger" onClick={() => onRemove(m)}>Remove</button>
          <button className="button small" autoFocus onClick={() => setConfirming(false)}>Keep</button>
        </div>
      </li>
    );

  return (
    <li className={`file ${m.kind} ${selected ? "selected" : ""}`}>
      <input type="checkbox" checked={selected} disabled={m.status !== "ready"} onChange={() => onToggle(m.id)} aria-label={`Ask about ${m.name}`} />
      <button className="file-open" onClick={() => onOpen(m)} title={m.summary || m.name}>
        <span className={`thumb ${m.kind}`}>
          {m.kind === "audio" ? <Icon name="audio" size={20} /> : <img src={thumbUrl(m.id, m.kind === "video" ? m.duration * 0.25 : 0, 160)} alt="" loading="lazy" />}
        </span>
        <span className="file-text">
          <span className="file-name">{m.name}</span>
          <span className={`file-meta ${m.status === "failed" ? "bad" : ""}`}>
            {m.status === "failed" ? m.error : busy ? `${m.stage || "Waiting"}…` : [m.kind !== "image" && clock(m.duration), fileSize(m.size)].filter(Boolean).join(" · ")}
          </span>
        </span>
      </button>
      {m.status === "failed" && (
        <button className="icon-button" onClick={() => onRetry(m)} aria-label={`Try ${m.name} again`}><Icon name="retry" size={16} /></button>
      )}
      <button className="icon-button reveal" onClick={() => setConfirming(true)} aria-label={`Remove ${m.name}`}><Icon name="trash" size={16} /></button>
      {busy && <progress value={m.progress} max={1} aria-label={`Preparing ${m.name}`} />}
    </li>
  );
}
