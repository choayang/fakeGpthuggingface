import { ChangeEvent, FormEvent, KeyboardEvent, useState } from "react";

interface Props {
  disabled?: boolean;
  onSend: (message: string) => Promise<void> | void;
}

export function ChatInput({ disabled, onSend }: Props) {
  const [value, setValue] = useState("");

  const handleSubmit = async (event?: FormEvent) => {
    event?.preventDefault();
    if (!value.trim() || disabled) {
      return;
    }
    const text = value.trim();
    setValue("");
    await onSend(text);
  };

  // Enter 키 전송 (Shift+Enter는 줄바꿈)
  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      handleSubmit();
    }
  };

  const handleChange = (event: ChangeEvent<HTMLTextAreaElement>) => {
    setValue(event.target.value);
  };

  return (
    <form onSubmit={handleSubmit} className="chat-input-form">
      <textarea
        className="chat-textarea"
        rows={2}
        placeholder="메시지를 입력하세요..."
        value={value}
        disabled={disabled}
        onChange={handleChange}
        onKeyDown={handleKeyDown}
      />
      <button
        type="submit"
        disabled={disabled || !value.trim()}
        className="chat-submit"
      >
        보내기
      </button>
    </form>
  );
}

