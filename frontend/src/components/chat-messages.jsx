import { useEffect, useRef } from "react";

function extractMarkdownTable(markdown) {
  if (typeof markdown !== "string" || !markdown.trim()) {
    return null;
  }

  const lines = markdown.split(/\r?\n/);
  const tableStart = lines.findIndex((line) => line.trim().startsWith("|"));
  if (tableStart === -1) {
    return null;
  }

  let currentIndex = tableStart;
  const headerLine = lines[currentIndex];
  currentIndex += 1;

  const alignmentPattern = /^(\|\s*:?-+:?\s*)+\|?$/;
  if (currentIndex < lines.length && alignmentPattern.test(lines[currentIndex].trim())) {
    currentIndex += 1;
  }

  const bodyLines = [];
  while (currentIndex < lines.length) {
    const line = lines[currentIndex];
    if (!line.trim().startsWith("|")) {
      break;
    }
    bodyLines.push(line);
    currentIndex += 1;
  }

  if (!bodyLines.length) {
    return null;
  }

  const prefix = lines.slice(0, tableStart).join("\n").trim();
  const suffix = lines.slice(currentIndex).join("\n").trim();

  return { headerLine, bodyLines, prefix, suffix };
}

function parseTableRow(line) {
  const trimmed = line.trim();
  if (!trimmed) {
    return [];
  }

  const segments = trimmed.split("|");
  const sliced = segments.slice(1, segments[segments.length - 1] === "" ? -1 : undefined);
  return sliced.map((segment) => segment.trim());
}

function MarkdownTable({ markdown }) {
  const sections = extractMarkdownTable(markdown);

  if (!sections) {
    return <p className="whitespace-pre-wrap leading-relaxed">{markdown}</p>;
  }

  const headers = parseTableRow(sections.headerLine);
  const rows = sections.bodyLines.map(parseTableRow).filter((cells) => cells.length);

  return (
    <div className="flex flex-col gap-3">
      {sections.prefix ? (
        <p className="whitespace-pre-wrap leading-relaxed">{sections.prefix}</p>
      ) : null}
      <div className="overflow-x-auto">
        <table className="w-full min-w-[320px] border-collapse text-left text-sm">
          <thead>
            <tr>
              {headers.map((headerCell, idx) => (
                <th
                  key={`header-${idx}`}
                  className="border border-border bg-muted px-3 py-2 font-semibold"
                >
                  {headerCell || "—"}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((rowCells, rowIdx) => (
              <tr
                key={`row-${rowIdx}`}
                className={rowIdx % 2 === 0 ? "bg-background" : "bg-muted/30"}
              >
                {rowCells.map((cell, cellIdx) => (
                  <td
                    key={`cell-${rowIdx}-${cellIdx}`}
                    className="border border-border px-3 py-2 align-top"
                  >
                    {cell || "—"}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {sections.suffix ? (
        <p className="whitespace-pre-wrap leading-relaxed">{sections.suffix}</p>
      ) : null}
    </div>
  );
}

function MessageContent({ message }) {
  if (message?.format === "markdown_table") {
    return <MarkdownTable markdown={message.content} />;
  }

  return <p className="whitespace-pre-wrap leading-relaxed">{message.content}</p>;
}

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
            <MessageContent message={message} />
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
