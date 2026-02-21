import { useEffect, useRef } from "react";
import type { Message } from "../types/chat";

interface Props {
  messages: Message[];
  loading: boolean;
}

function MessageBubble({ message }: { message: Message }) {
  const isAi = message.role === "ai";
  const label = isAi ? "Assistant" : "You";
  return (
    <div className={`message-row ${isAi ? "is-ai" : "is-human"}`}>
      <div className="avatar" aria-hidden="true">
        {isAi ? "A" : "Y"}
      </div>
      <div className={`bubble ${isAi ? "bubble-assistant" : "bubble-user"}`}>
        <div className="bubble-label">{label}</div>
        <div className="bubble-text">{message.content}</div>
      </div>
    </div>
  );
}

export function ChatWindow({ messages, loading }: Props) {
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  return (
    <div className="chat-window">
      {messages.length === 0 && (
        <div className="chat-empty-state">
          아직 대화가 없습니다.
          <br />
          메시지를 입력해 대화를 시작하세요.
        </div>
      )}
      {messages.map((message) => (
        <MessageBubble key={message.id} message={message} />
      ))}
      {loading && (
        <div className="typing-indicator">
          <span className="typing-dot" />
          <span className="typing-dot" />
          <span className="typing-dot" />
        </div>
      )}
      <div ref={endRef} />
    </div>
  );
}

