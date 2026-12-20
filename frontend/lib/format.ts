import type { Citation } from "./types";

export function clock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const pad = (n: number) => String(n).padStart(2, "0");
  const h = Math.floor(s / 3600);
  return h ? `${h}:${pad(Math.floor(s / 60) % 60)}:${pad(s % 60)}` : `${Math.floor(s / 60)}:${pad(s % 60)}`;
}

export function span(c: Pick<Citation, "start" | "end">): string {
  if (c.start === null) return "";
  return c.end === null || Math.floor(c.end) <= Math.floor(c.start) ? clock(c.start) : `${clock(c.start)} – ${clock(c.end)}`;
}

export function fileSize(bytes: number): string {
  return bytes < 1e6 ? `${Math.max(1, Math.round(bytes / 1e3))} KB` : bytes < 1e9 ? `${(bytes / 1e6).toFixed(1)} MB` : `${(bytes / 1e9).toFixed(1)} GB`;
}

/** Turns [E1][E2] into links the markdown renderer can show as chips, and hides a marker that is still streaming in. */
export function linkCitations(text: string): string {
  return text
    .replace(/\[[E0-9a-f,;\s]{0,40}$/, "")
    .replace(/\[((?:E\d+|[0-9a-f]{12})(?:\s*[,;]\s*(?:E\d+|[0-9a-f]{12}))*)\]/g, (_, ids: string) =>
      ids.split(/\s*[,;]\s*/).map((id) => `[${id}](#cite-${id})`).join(""),
    );
}
