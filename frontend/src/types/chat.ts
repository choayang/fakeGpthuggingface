export type Role = "human" | "ai" | "system" | "tool";

export interface Message {
  id: string;
  role: Role;
  content: string;
}

export interface ChatResponse {
  reply: string;
  session_id: string;
  history: {
    role: Role;
    content: string;
  }[];
}

export type ChatStreamChunk =
  | {
      type: "delta";
      content: string;
    }
  | {
      type: "done";
      reply: string;
      session_id: string;
      history: {
        role: Role;
        content: string;
      }[];
      context?: string[];
    };

