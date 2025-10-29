import { useEffect, useRef } from "react";

export function ChatMessages({ messages, isLoading, error }) {
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  if (!messages.length && !isLoading) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center text-center text-muted-foreground">
        <p className="text-lg font-medium">What are you looking for?</p>
        <p className="text-sm">Start typing below to discover products with Tai.</p>
      </div>
    );
  }

  return (
    <div className="flex flex-1 flex-col gap-4 overflow-y-auto pr-2">
      {messages.map((message) => (
        <div
          key={message.id}
          className={`flex flex-col ${message.role === "user" ? "items-end" : "items-start"}`}
        >
          <div
            className={`max-w-xl rounded-2xl px-4 py-3 text-sm shadow-sm transition-colors ${
              message.role === "user"
                ? "bg-primary text-primary-foreground"
                : "bg-muted text-foreground"
            }`}
          >
            <p className="whitespace-pre-wrap leading-relaxed">{message.content}</p>
          </div>
        </div>
      ))}
      {isLoading ? (
        <div className="flex items-center gap-2 text-sm text-muted-foreground">
          <span className="size-2 animate-ping rounded-full bg-muted-foreground" />
          Tai is thinking...
        </div>
      ) : null}
      {error ? <p className="text-sm text-destructive">{error}</p> : null}
      <span ref={endRef} />
    </div>
  );
}
