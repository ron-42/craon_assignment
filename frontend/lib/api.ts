import type { Chat, Media, Message, Moment, TurnEvent } from "./types";

export const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(API + path, init);
  } catch {
    throw new Error("The assistant is not reachable. Check that it is running.");
  }
  if (!res.ok) throw new Error(await detail(res));
  return res.status === 204 ? (undefined as T) : res.json();
}

async function detail(res: Response): Promise<string> {
  const body = await res.json().catch(() => null);
  return typeof body?.detail === "string" ? body.detail : "That did not work. Please try again.";
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  health: () => request<{ has_key: boolean }>("/api/health"),
  media: () => request<Media[]>("/api/media"),
  moments: (id: string) => request<Moment[]>(`/api/media/${id}/moments`),
  addMedia: (files: File[]) => {
    const form = new FormData();
    files.forEach((f) => form.append("files", f));
    return request<{ added: Media[]; errors: string[] }>("/api/media", { method: "POST", body: form });
  },
  removeMedia: (id: string) => request<void>(`/api/media/${id}`, { method: "DELETE" }),
  retryMedia: (id: string) => request<Media>(`/api/media/${id}/retry`, { method: "POST" }),
  chats: () => request<Chat[]>("/api/chats"),
  createChat: () => request<Chat>("/api/chats", { method: "POST" }),
  chat: (id: string) => request<Chat & { running: boolean; messages: Message[] }>(`/api/chats/${id}`),
  removeChat: (id: string) => request<void>(`/api/chats/${id}`, { method: "DELETE" }),
  makeReel: (messageId: string) => request<{ size: number }>(`/api/messages/${messageId}/reel`, { method: "POST" }),
  send: (id: string, text: string, media_ids: string[]) => turn(`/api/chats/${id}/messages`, { text, media_ids }),
  decide: (id: string, request_id: string, approved: boolean) =>
    turn(`/api/chats/${id}/approval`, { request_id, approved }),
};

export const fileUrl = (id: string) => `${API}/api/media/${id}/file`;
export const reelUrl = (messageId: string, download = false) => `${API}/api/messages/${messageId}/reel${download ? "?download=true" : ""}`;
export const thumbUrl = (id: string, time = 0, size = 480) => `${API}/api/media/${id}/thumb?t=${time.toFixed(1)}&size=${size}`;

async function* turn(path: string, body: unknown): AsyncGenerator<TurnEvent> {
  const res = await fetch(API + path, json(body)).catch(() => {
    throw new Error("The assistant is not reachable. Check that it is running.");
  });
  if (!res.ok || !res.body) throw new Error(await detail(res));
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    const parts = buffer.split("\n\n");
    buffer = parts.pop() ?? "";
    for (const part of parts) if (part.startsWith("data: ")) yield JSON.parse(part.slice(6)) as TurnEvent;
  }
}
