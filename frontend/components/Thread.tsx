"use client";

import { memo, useState } from "react";
import Markdown from "react-markdown";
import { api, reelUrl, thumbUrl } from "@/lib/api";
import { clock, linkCitations, span } from "@/lib/format";
import type { ApprovalAction, Citation, Message, PendingRequest } from "@/lib/types";
import { Icon } from "./Icon";

export interface Live {
  status: string;
  text: string;
  evidence: Record<string, Citation>;
}

interface Props {
  messages: Message[];
  live: Live | null;
  openId: string | null;
  onCite: (c: Citation) => void;
  onReply: (text: string) => void;
  onDecide: (requestId: string, approved: boolean) => void;
}

export function Thread({ messages, live, openId, onCite, onReply, onDecide }: Props) {
  return (
    <div className="thread" role="log" aria-label="Conversation">
      {messages.map((m) =>
        m.role === "user" ? (
          <p key={m.id} className="question">{m.text}</p>
        ) : (
          <article key={m.id} className={`answer ${m.outcome ?? ""}`}>
            {m.outcome === "unknown" && <p className="tag">Not in your files</p>}
            {m.request ? (
              <Request request={m.request} busy={!!live} onReply={onReply} onDecide={onDecide} />
            ) : (
              <>
                <Prose text={m.text} citations={m.citations ?? []} onCite={onCite} />
                <Sources citations={m.citations ?? []} openId={openId} onCite={onCite} />
                {m.citations?.some((c) => c.start !== null) && <Reel messageId={m.id} />}
              </>
            )}
            {m.timing && !m.request && <p className="timing">Answered in {m.timing.total.toFixed(1)} s</p>}
          </article>
        ),
      )}
      {live && (
        <article className="answer" aria-busy>
          {live.text ? <Prose text={live.text} citations={Object.values(live.evidence)} onCite={onCite} /> : <p className="working"><span className="dots" aria-hidden><i /><i /><i /></span>{live.status || "Thinking"}</p>}
        </article>
      )}
    </div>
  );
}

const Prose = memo(function Prose({ text, citations, onCite }: { text: string; citations: Citation[]; onCite: (c: Citation) => void }) {
  const byId = new Map(citations.map((c) => [c.id, c]));
  return (
    <div className="prose">
      <Markdown
        // The answer may quote text found in a file, so it can never load images or open links.
        disallowedElements={["img"]}
        components={{
          a: ({ href, children }) => {
            const c = href?.startsWith("#cite-") ? byId.get(href.slice(6)) : undefined;
            if (!c) return href?.startsWith("#cite-") ? null : <>{children}</>;
            return (
              <button className={`chip ${c.media_kind}`} onClick={() => onCite(c)} title={`${c.media_name} ${span(c)}`}>
                {c.start === null ? c.media_kind : clock(c.start)}
                <span className="sr-only"> in {c.media_name}</span>
              </button>
            );
          },
        }}
      >
        {linkCitations(text)}
      </Markdown>
    </div>
  );
});

function Sources({ citations, openId, onCite }: { citations: Citation[]; openId: string | null; onCite: (c: Citation) => void }) {
  if (!citations.length) return null;
  return (
    <ul className="sources" aria-label="Sources">
      {citations.map((c) => (
        <li key={c.id}>
          <button className={`source ${openId === c.id ? "open" : ""}`} onClick={() => onCite(c)}>
            <span className={`source-thumb ${c.media_kind}`}>
              {c.media_kind === "audio" ? <Icon name="audio" size={22} /> : <img src={thumbUrl(c.media_id, (c.start ?? 0) + (c.kind === "speech" ? 0.5 : 0.1), 320)} alt="" loading="lazy" />}
              {c.start !== null && <span className="stamp">{clock(c.start)}</span>}
            </span>
            <span className="source-text">
              <span className="file-name">{c.media_name}</span>
              <span className="excerpt">{c.text}</span>
            </span>
          </button>
        </li>
      ))}
    </ul>
  );
}

/** Joins the cited moments into one video, made on this computer. */
function Reel({ messageId }: { messageId: string }) {
  const [state, setState] = useState<"idle" | "making" | "ready">("idle");
  const [error, setError] = useState("");

  async function make() {
    setState("making");
    setError("");
    try {
      await api.makeReel(messageId);
      setState("ready");
    } catch (e) {
      setError(e instanceof Error ? e.message : "The clip could not be made.");
      setState("idle");
    }
  }

  if (state === "ready")
    return (
      <div className="reel">
        <video src={reelUrl(messageId)} controls autoPlay playsInline onLoadedMetadata={(e) => e.currentTarget.parentElement?.scrollIntoView({ block: "nearest", behavior: "smooth" })} aria-label="Clip of the cited moments" />
        <a className="button small" href={reelUrl(messageId, true)}>Download clip</a>
      </div>
    );
  return (
    <div className="reel">
      <button className="button small" onClick={make} disabled={state === "making"}>
        <Icon name="clip" size={16} /> {state === "making" ? "Making the clip…" : "Make a clip of these moments"}
      </button>
      {error && <p className="bad" role="alert">{error}</p>}
    </div>
  );
}

function describe(a: ApprovalAction): string {
  if (a.action === "delete") return `Remove ${a.files.join(", ")} from the library. Your original files stay where they are.`;
  return `Look through ${clock(a.seconds ?? 0)} of ${a.files[0]} in detail. This sends about ${a.frames} frames to OpenAI and can take a minute.`;
}

function Request({ request, busy, onReply, onDecide }: { request: PendingRequest; busy: boolean } & Pick<Props, "onReply" | "onDecide">) {
  const open = !request.resolved;
  if (request.type === "clarification")
    return (
      <div className="request">
        <p className="request-title">{request.question}</p>
        {open && (
          <div className="row-actions">
            {request.options?.map((o) => (
              <button key={o} className="button" disabled={busy} onClick={() => onReply(o)}>{o}</button>
            ))}
          </div>
        )}
      </div>
    );
  const removing = request.actions?.some((a) => a.action === "delete");
  return (
    <div className="request approval">
      <p className="request-title">{removing ? "Remove from the library?" : "Run a detailed scan?"}</p>
      {request.actions?.map((a, i) => <p key={i}>{describe(a)}</p>)}
      {open ? (
        <div className="row-actions">
          <button className={`button ${removing ? "danger" : "primary"}`} disabled={busy} onClick={() => onDecide(request.id, true)}>{removing ? "Remove" : "Run scan"}</button>
          <button className="button" disabled={busy} onClick={() => onDecide(request.id, false)}>{removing ? "Keep" : "Skip"}</button>
        </div>
      ) : (
        <p className="timing">{request.resolved === "approved" ? "You approved this." : "You declined this."}</p>
      )}
    </div>
  );
}
