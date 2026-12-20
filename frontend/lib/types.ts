export type Kind = "image" | "video" | "audio";

export interface Media {
  id: string;
  name: string;
  kind: Kind;
  duration: number;
  size: number;
  status: "queued" | "processing" | "ready" | "failed";
  stage: string;
  progress: number;
  error: string | null;
  summary: string;
}

export interface Citation {
  id: string;
  media_id: string;
  media_name: string;
  media_kind: Kind;
  kind: "speech" | "frame" | "image" | "look" | "file";
  start: number | null;
  end: number | null;
  text: string;
}

export interface ApprovalAction {
  action: "delete" | "scan";
  files: string[];
  seconds?: number;
  frames?: number;
}

export interface PendingRequest {
  id: string;
  type: "clarification" | "approval";
  resolved: "answered" | "approved" | "declined" | null;
  question?: string;
  options?: string[];
  actions?: ApprovalAction[];
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  text: string;
  outcome?: "answered" | "unknown" | "uncited" | "clarification" | "approval" | "error";
  citations?: Citation[];
  timing?: { total: number; first_word: number };
  request?: PendingRequest;
}

export interface Chat {
  id: string;
  title: string;
  updated_at: string;
}

export interface Moment {
  kind: string;
  start: number | null;
  end: number | null;
  text: string;
}

export type TurnEvent =
  | { type: "status"; text: string }
  | { type: "token"; text: string }
  | { type: "reset" }
  | { type: "evidence"; items: Record<string, Citation> }
  | { type: "done"; message: Message };
