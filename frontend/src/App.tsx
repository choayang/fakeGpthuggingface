import { useCallback, useMemo, useState } from "react";
import { ChatWindow } from "./components/ChatWindow";
import { ChatInput } from "./components/ChatInput";
import type { Message, ChatStreamChunk } from "./types/chat";
import "./App.css";

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

export default function App() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const headers = useMemo(
    () => ({
      "Content-Type": "application/json"
    }),
    []
  );

  const sendMessage = useCallback(
    async (text: string) => {
      const userMessage: Message = {
        id: crypto.randomUUID(),
        role: "human",
        content: text
      };
      const assistantId = crypto.randomUUID();
      setMessages((prev: Message[]) => [
        ...prev,
        userMessage,
        { id: assistantId, role: "ai", content: "" }
      ]);
      setLoading(true);
      setError(null);

      try {
        const response = await fetch(`${API_BASE_URL}/chat/stream`, {
          method: "POST",
          headers,
          body: JSON.stringify({
            message: text,
            session_id: sessionId ?? undefined
          })
        });

        if (!response.ok) {
          throw new Error(`요청 실패: ${response.status}`);
        }

        if (!response.body) {
          throw new Error("스트림 본문을 받을 수 없습니다.");
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        const processLine = (line: string) => {
          if (!line.trim()) return;
          const chunk: ChatStreamChunk = JSON.parse(line);
          if (chunk.type === "delta") {
            setMessages((prev: Message[]) =>
              prev.map((msg: Message) =>
                msg.id === assistantId
                  ? { ...msg, content: msg.content + chunk.content }
                  : msg
              )
            );
          } else if (chunk.type === "done") {
            setSessionId(chunk.session_id);
            const syncedHistory: Message[] = chunk.history.map((item, index) => ({
              id: `${chunk.session_id}-${index}`,
              role: item.role,
              content: item.content
            }));
            setMessages(syncedHistory);
          }
        };

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() ?? "";
          lines.forEach(processLine);
        }

        if (buffer.trim()) {
          processLine(buffer.trim());
        }
      } catch (err) {
        setMessages((prev: Message[]) =>
          prev.filter(
            (msg: Message) => msg.id !== userMessage.id && msg.id !== assistantId
          )
        );
        setError(
          err instanceof Error ? err.message : "알 수 없는 오류가 발생했습니다."
        );
      } finally {
        setLoading(false);
      }
    },
    [headers, sessionId]
  );

  return (
    <main className="app-shell">
      <div className="chat-card">
        <header className="chat-header">
          <h1 className="chat-title">RAG 챗봇</h1>
          <p className="chat-subtitle">
            로컬 BGE-M3 임베딩 + OpenAI LLM 스트리밍
          </p>
        </header>

        <ChatWindow messages={messages} loading={loading} />

        {error && <div className="error-banner">{error}</div>}

        <div className="input-wrapper">
          <ChatInput disabled={loading} onSend={sendMessage} />
        </div>
      </div>
    </main>
  );
}

