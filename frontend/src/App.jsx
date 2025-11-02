import { useState } from "react";
import { ThemeProvider } from "@/components/theme-provider";
import { ModeToggle } from "./components/mode-toggle";

import { AppSidebar } from "./components/sidebar";
import { SidebarInset, SidebarProvider } from "@/components/ui/sidebar";
import { Promptbox } from "./components/promptbox";
import { ChatMessages } from "./components/chat-messages";

const SAMPLE_PROMPTS = [
  "سلام لطفاً محصول مایکروفر بیمکث مدل Steam Cooker را برای من پیدا کن",
  "پرده با طرح چتر و برج ایفل و کد W4838 را می‌خواستم.",
  "لطفاً فرش اتاق کودک و نوجوان طرح ۳ بعدی با کد ۸۱۰۱ را برای من بیابید.",
];

const resolveApiBaseUrl = () => {
  // Ensure production builds talk to the hosted API while keeping local development defaults.
  const envValue = import.meta.env.VITE_API_BASE_URL?.trim();
  if (envValue) {
    return envValue;
  }

  if (typeof window !== "undefined" && window.location) {
    const { protocol, hostname } = window.location;

    if (hostname === "tai.meower1.dev") {
      return "https://tai-api.meower1.dev";
    }

    if (hostname === "localhost" || hostname === "127.0.0.1") {
      return "http://localhost:8000";
    }

    if (import.meta.env.DEV) {
      return `${protocol}//${hostname}:8000`;
    }
  }

  return import.meta.env.PROD
    ? "https://tai-api.meower1.dev"
    : "http://localhost:8000";
};

const API_BASE_URL = resolveApiBaseUrl().replace(/\/$/, "");

const generateUuid = () => {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `chat_${Date.now()}_${Math.random().toString(16).slice(2)}`;
};

const createMessageId = () => {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `msg_${Date.now()}_${Math.random().toString(16).slice(2)}`;
};

function App() {
  const [messages, setMessages] = useState([]);
  const [isRequesting, setIsRequesting] = useState(false);
  const [error, setError] = useState(null);
  const [chatId, setChatId] = useState(() => generateUuid());
  const [activeNavItem, setActiveNavItem] = useState("new-chat");

  const sendChatRequest = async (nextMessages) => {
    const payload = {
      chat_id: chatId,
      messages: nextMessages
        .filter((message) => message.type === "text" || message.type === "image")
        .map(({ type, content }) => ({ type, content })),
    };

    const response = await fetch(`${API_BASE_URL}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      const errorBody = await response.text();
      throw new Error(errorBody || `Request failed with status ${response.status}`);
    }

    const data = await response.json();
    const assistantMessages = [];

    const messageFormat = data.message_format || "text";

    if (data.message) {
      assistantMessages.push({
        id: createMessageId(),
        role: "assistant",
        type: "text",
        content: data.message,
        format: messageFormat,
      });
    }

    if (
      messageFormat !== "markdown_table" &&
      Array.isArray(data.base_random_keys) &&
      data.base_random_keys.length
    ) {
      assistantMessages.push({
        id: createMessageId(),
        role: "assistant",
        type: "text",
        content: `Base random keys: ${data.base_random_keys.join(", ")}`,
        format: "text",
      });
    }

    if (
      Array.isArray(data.member_random_keys) &&
      data.member_random_keys.length
    ) {
      assistantMessages.push({
        id: createMessageId(),
        role: "assistant",
        type: "text",
        content: `Member random keys: ${data.member_random_keys.join(", ")}`,
        format: "text",
      });
    }

    if (!assistantMessages.length) {
      assistantMessages.push({
        id: createMessageId(),
        role: "assistant",
        type: "text",
        content: "Tai could not find any results for that query.",
        format: "text",
      });
    }

    setMessages((prev) => [...prev, ...assistantMessages]);
  };

  const handleSubmit = async (rawInput) => {
    const trimmed = rawInput.trim();
    if (!trimmed || isRequesting) {
      return;
    }

    const userMessage = {
      id: createMessageId(),
      role: "user",
      type: "text",
      content: trimmed,
      format: "text",
    };

    const updatedMessages = [...messages, userMessage];
    setMessages(updatedMessages);
    setIsRequesting(true);
    setError(null);

    try {
      await sendChatRequest(updatedMessages);
    } catch (chatError) {
      console.error(chatError);
      setError(chatError.message || "Unable to reach Tai right now.");
    } finally {
      setIsRequesting(false);
    }
  };

  const handleNewChat = () => {
    setMessages([]);
    setError(null);
    setIsRequesting(false);
    setChatId(generateUuid());
    setActiveNavItem("new-chat");
  };

  const handleSamplePrompt = (prompt) => {
    if (isRequesting) {
      return;
    }
    handleSubmit(prompt);
  };

  const handleSelectItem = (item) => {
    setActiveNavItem(item.id ?? item.title);
    if (item.id === "new-chat") {
      handleNewChat();
    }
  };

  return (
    <ThemeProvider defaultTheme="dark" storageKey="vite-ui-theme">
      <SidebarProvider>
        <AppSidebar activeItem={activeNavItem} onSelectItem={handleSelectItem} />
        <SidebarInset>
          <header className="flex h-16 shrink-0 items-center justify-between gap-2 px-10 transition-[width,height] ease-linear group-has-data-[collapsible=icon]/sidebar-wrapper:h-12">
            <h2 className="text-lg font-semibold">Tai Shopping Assistant</h2>
            <ModeToggle />
          </header>
          <div className="flex flex-1 flex-col gap-6 p-4 pt-0">
            <div className="mx-auto flex w-full max-w-3xl flex-1 flex-col gap-6">
              <ChatMessages messages={messages} isLoading={isRequesting} error={error} />
              <div className="flex flex-col gap-2 rounded-2xl border border-border bg-muted/40 p-4">
                <p className="text-sm font-medium text-muted-foreground">نمونه پرسش‌ها</p>
                <div className="flex flex-wrap gap-2">
                  {SAMPLE_PROMPTS.map((prompt) => (
                    <button
                      key={prompt}
                      type="button"
                      onClick={() => handleSamplePrompt(prompt)}
                      className="rounded-full border border-border bg-background px-4 py-2 text-sm transition-colors hover:border-primary hover:bg-primary/10"
                    >
                      {prompt}
                    </button>
                  ))}
                </div>
              </div>
              <Promptbox
                newChat={messages.length === 0}
                onSubmit={handleSubmit}
                isSubmitting={isRequesting}
              />
            </div>
          </div>
        </SidebarInset>
      </SidebarProvider>
    </ThemeProvider>
  );
}

export default App;
