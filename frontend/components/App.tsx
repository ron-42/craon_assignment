"use client";

import { type DragEvent, type FormEvent, type KeyboardEvent, useCallback, useEffect, useRef, useState } from "react";
import { API, api } from "@/lib/api";
import type { Chat, Citation, Media, Message, TurnEvent } from "@/lib/types";
import { Icon } from "./Icon";
import { Library } from "./Library";
import { type Live, Thread } from "./Thread";
import { type Shown, Viewer } from "./Viewer";

const BLANK: Live = { status: "", text: "", evidence: {} };
const message = (e: unknown) => (e instanceof Error ? e.message : "Something went wrong. Please try again.");

export function App() {
  const [media, setMedia] = useState<Media[]>([]);
  const [chats, setChats] = useState<Chat[]>([]);
  const [chatId, setChatId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [live, setLive] = useState<Live | null>(null);
  const [scope, setScope] = useState<Set<string>>(new Set());
  const [shown, setShown] = useState<Shown | null>(null);
  const [draft, setDraft] = useState("");
  const [notices, setNotices] = useState<string[]>([]);
  const [hasKey, setHasKey] = useState(true);
  const [loaded, setLoaded] = useState(false);
  const [adding, setAdding] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [menu, setMenu] = useState(false);

  const picker = useRef<HTMLInputElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const current = useRef<string | null>(null); // the chat on screen, for answers that arrive after switching

  const warn = useCallback((text: string) => setNotices((n) => (n.includes(text) ? n : [...n, text])), []);

  const openChat = useCallback(async (id: string | null) => {
    current.current = id;
    setChatId(id);
    setMessages([]);
    setLive(null);
    setMenu(false);
    window.history.replaceState(null, "", id ? `?chat=${id}` : window.location.pathname);
    if (!id) return;
    try {
      // An answer that was running when the page was reloaded finishes on the server, so wait for it here.
      for (;;) {
        const chat = await api.chat(id);
        if (current.current !== id) return;
        setMessages(chat.messages);
        setLive(chat.running ? { ...BLANK, status: "Finishing the answer" } : null);
        if (!chat.running) return;
        await new Promise((r) => setTimeout(r, 1200));
      }
    } catch (e) {
      if (current.current !== id) return;
      warn(message(e));
      current.current = null;
      setChatId(null);
      window.history.replaceState(null, "", window.location.pathname);
    }
  }, [warn]);

  useEffect(() => {
    const refresh = () => api.media().then(setMedia);
    Promise.all([refresh(), api.chats().then(setChats), api.health().then((h) => setHasKey(h.has_key))])
      .catch((e) => warn(message(e)))
      .finally(() => setLoaded(true));
    const wanted = new URLSearchParams(window.location.search).get("chat");
    if (wanted) void openChat(wanted);

    const events = new EventSource(`${API}/api/events`);
    events.onopen = () => void refresh().catch(() => {}); // catches up on anything missed while disconnected
    events.onmessage = (e) => {
      const event = JSON.parse(e.data) as { type: "media"; media: Media } | { type: "media_removed"; id: string };
      if (event.type === "media")
        setMedia((list) => (list.some((m) => m.id === event.media.id) ? list.map((m) => (m.id === event.media.id ? event.media : m)) : [event.media, ...list]));
      else {
        setMedia((list) => list.filter((m) => m.id !== event.id));
        setScope((s) => new Set([...s].filter((id) => id !== event.id)));
        setShown((s) => (s?.id === event.id ? null : s));
      }
    };
    return () => events.close();
  }, [openChat, warn]);

  useEffect(() => {
    bottom.current?.scrollIntoView({ block: "end" });
  }, [messages, live?.text, live?.status]);

  async function addFiles(files: File[]) {
    if (!files.length) return;
    setAdding(true);
    try {
      const { added, errors } = await api.addMedia(files);
      setMedia((list) => [...added.filter((a) => !list.some((m) => m.id === a.id)), ...list]);
      errors.forEach(warn);
    } catch (e) {
      warn(message(e));
    } finally {
      setAdding(false);
    }
  }

  async function run(id: string, events: AsyncGenerator<TurnEvent>) {
    setLive(BLANK);
    try {
      for await (const e of events) {
        if (current.current !== id) continue; // keep reading, so the list below still refreshes at the end
        if (e.type === "done") {
          setMessages((m) => [...m, e.message]);
          setLive(null);
        } else
          setLive((l) => {
            const now = l ?? BLANK;
            if (e.type === "status") return { ...now, status: e.text };
            if (e.type === "token") return { ...now, text: now.text + e.text };
            if (e.type === "evidence") return { ...now, evidence: { ...now.evidence, ...e.items } };
            return { ...now, text: "" };
          });
      }
    } catch (e) {
      if (current.current === id) {
        warn(message(e));
        await openChat(id); // show what was really saved
      }
    } finally {
      if (current.current === id) setLive(null);
      api.chats().then(setChats, () => {});
    }
  }

  async function ask(text: string) {
    text = text.trim();
    if (!text || live) return;
    setLive(BLANK);
    setDraft("");
    try {
      let id = chatId;
      if (!id) {
        id = (await api.createChat()).id;
        current.current = id;
        setChatId(id);
        window.history.replaceState(null, "", `?chat=${id}`);
      }
      setMessages((m) => [...settle(m, "answered"), { id: crypto.randomUUID(), role: "user", text }]);
      await run(id, api.send(id, text, [...scope]));
    } catch (e) {
      warn(message(e));
      setLive(null);
      setDraft(text);
    }
    input.current?.focus();
  }

  function decide(requestId: string, approved: boolean) {
    if (!chatId || live) return;
    setMessages((m) => settle(m, approved ? "approved" : "declined"));
    void run(chatId, api.decide(chatId, requestId, approved));
  }

  async function removeChat(id: string) {
    try {
      await api.removeChat(id);
      setChats((c) => c.filter((x) => x.id !== id));
      if (current.current === id) void openChat(null);
    } catch (e) {
      warn(message(e));
    }
  }

  const cite = useCallback((c: Citation) => {
    setShown((s) => ({ id: c.media_id, name: c.media_name, kind: c.media_kind, citation: c, key: (s?.key ?? 0) + 1 }));
  }, []);

  function submit(e: FormEvent) {
    e.preventDefault();
    void ask(draft);
  }

  function onKey(e: KeyboardEvent) {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      void ask(draft);
    }
  }

  const hasFiles = (e: DragEvent) => e.dataTransfer.types.includes("Files");
  const ready = media.filter((m) => m.status === "ready");
  const waiting = media.some((m) => m.status === "queued" || m.status === "processing");

  return (
    <div
      className={`app ${shown ? "with-viewer" : ""} ${menu ? "menu-open" : ""}`}
      onDragOver={(e) => { if (hasFiles(e)) { e.preventDefault(); setDragging(true); } }}
      onDragLeave={(e) => { if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragging(false); }}
      onDrop={(e) => { if (hasFiles(e)) { e.preventDefault(); setDragging(false); void addFiles([...e.dataTransfer.files]); } }}
    >
      <input ref={picker} type="file" multiple hidden accept="image/*,video/*,audio/*,.heic,.heif,.mkv" onChange={(e) => { void addFiles([...(e.target.files ?? [])]); e.target.value = ""; }} />

      <nav className="sidebar" aria-label="Library and chats">
        <Library
          media={media} scope={scope} adding={adding}
          onAdd={() => picker.current?.click()}
          onToggle={(id) => setScope((s) => { const n = new Set(s); if (!n.delete(id)) n.add(id); return n; })}
          onClearScope={() => setScope(new Set())}
          onOpen={(m) => { setShown((s) => ({ id: m.id, name: m.name, kind: m.kind, key: (s?.key ?? 0) + 1 })); setMenu(false); }}
          onRemove={(m) => void api.removeMedia(m.id).catch((e) => warn(message(e)))}
          onRetry={(m) => void api.retryMedia(m.id).catch((e) => warn(message(e)))}
        />
        <section className="chats" aria-label="Chats">
          <header className="section-head">
            <h2>Chats</h2>
            <button className="button small" onClick={() => { void openChat(null); input.current?.focus(); }}><Icon name="plus" size={15} /> New chat</button>
          </header>
          <ul>
            {chats.map((c) => (
              <li key={c.id} className={c.id === chatId ? "selected" : ""}>
                <button className="chat-open" onClick={() => void openChat(c.id)} aria-current={c.id === chatId || undefined}>{c.title}</button>
                <button className="icon-button reveal" onClick={() => void removeChat(c.id)} aria-label={`Delete chat ${c.title}`}><Icon name="trash" size={16} /></button>
              </li>
            ))}
          </ul>
        </section>
      </nav>
      <button className="scrim" aria-label="Close menu" onClick={() => setMenu(false)} />

      <main>
        <button className="icon-button menu-button" onClick={() => setMenu(true)} aria-label="Open library and chats"><Icon name="menu" /></button>
        <div className="notices" role="status">
          {!hasKey && <p className="notice bad">No OpenAI key found. Add OPENAI_API_KEY to the .env file, then run docker compose up again.</p>}
          {notices.map((n) => (
            <p key={n} className="notice">{n} <button className="icon-button" aria-label="Dismiss" onClick={() => setNotices((l) => l.filter((x) => x !== n))}><Icon name="close" size={14} /></button></p>
          ))}
        </div>

        <div className="scroll">
          {messages.length || live ? (
            <Thread messages={messages} live={live} openId={shown?.citation?.id ?? null} onCite={cite} onReply={(t) => void ask(t)} onDecide={decide} />
          ) : loaded && !chatId ? (
            <Start media={media} ready={ready} waiting={waiting} onAdd={() => picker.current?.click()} onAsk={(t) => void ask(t)} />
          ) : null}
          <div ref={bottom} />
        </div>

        {media.length > 0 && (
          <form className="composer" onSubmit={submit}>
            <textarea
              ref={input} value={draft} rows={1} maxLength={8000} disabled={!ready.length}
              onChange={(e) => setDraft(e.target.value)} onKeyDown={onKey} aria-label="Your question"
              placeholder={ready.length ? (scope.size ? `Ask about ${scope.size} selected file${scope.size > 1 ? "s" : ""}` : "Ask about your files") : "Getting your files ready…"}
            />
            <button className="send" type="submit" disabled={!draft.trim() || !!live || !ready.length} aria-label="Send"><Icon name="send" /></button>
          </form>
        )}
      </main>

      {shown && <Viewer shown={shown} onClose={() => setShown(null)} />}
      {dragging && <div className="drop">Drop to add to your library</div>}
    </div>
  );
}

/** Marks the waiting request as dealt with straight away; the server stores the same thing. */
function settle(list: Message[], how: "answered" | "approved" | "declined"): Message[] {
  return list.map((m) => {
    if (!m.request || m.request.resolved) return m;
    const resolved = m.request.type === "approval" && how === "answered" ? "declined" : how;
    return { ...m, request: { ...m.request, resolved } };
  });
}

function Start({ media, ready, waiting, onAdd, onAsk }: { media: Media[]; ready: Media[]; waiting: boolean; onAdd: () => void; onAsk: (t: string) => void }) {
  if (!media.length)
    return (
      <div className="start">
        <h1>Ask questions about your own media</h1>
        <p>Pick images, videos or recordings. Every answer links to the picture or the moment it came from.</p>
        <button className="dropzone" onClick={onAdd}>
          <span className="kinds">{(["video", "audio", "image"] as const).map((k) => <span key={k} className={k}><Icon name={k} size={28} /></span>)}</span>
          <strong>Choose files</strong>
          <span>or drop them anywhere on this page</span>
        </button>
        <p className="fine">Files stay on this computer. Short audio clips and still frames are sent to OpenAI to be analysed, and are not added to its file storage.</p>
      </div>
    );
  const talk = ready.find((m) => m.kind === "audio") ?? ready.find((m) => m.kind === "video");
  const video = ready.find((m) => m.kind === "video");
  const image = ready.find((m) => m.kind === "image");
  const ideas = [
    talk && `What are the main points in ${talk.name}?`,
    video && `What is shown in ${video.name}, step by step?`,
    image && `What does ${image.name} show?`,
    ready.length > 1 && "Which of my files are related to each other, and how?",
  ].filter((x): x is string => !!x);
  return (
    <div className="start">
      <h1>{ready.length ? "What would you like to know?" : waiting ? "Getting your files ready" : "Nothing to ask about yet"}</h1>
      <p>{!ready.length ? (waiting ? "This happens once for each file. Images take a few seconds, long videos a few minutes." : "None of your files could be prepared. The library shows why.") : waiting ? "Ask about the files that are ready. The others join in as they finish." : "Ask about one file, or across all of them."}</p>
      {ideas.length > 0 && <ul className="ideas">{ideas.map((t) => <li key={t}><button onClick={() => onAsk(t)}>{t}</button></li>)}</ul>}
    </div>
  );
}
