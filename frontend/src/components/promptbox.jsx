import { useState } from "react";
import { IconPaperclip } from "@tabler/icons-react";
import { ArrowUpIcon } from "lucide-react";

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import {
  InputGroup,
  InputGroupAddon,
  InputGroupButton,
  InputGroupText,
  InputGroupTextarea,
} from "@/components/ui/input-group";
import { Separator } from "@/components/ui/separator";

export function Promptbox({ newChat, onSubmit, isSubmitting }) {
  const [value, setValue] = useState("");

  const handleSend = () => {
    const trimmed = value.trim();
    if (!trimmed) {
      return;
    }
    onSubmit?.(trimmed);
    setValue("");
  };

  const handleKeyDown = (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      handleSend();
    }
  };

  return (
    <div className="w-full">
      <InputGroup className="border-border/50 !ring-0 !outline-0 w-full rounded-3xl border bg-background py-2 px-4 font-light shadow-sm">
        <InputGroupTextarea
          placeholder={newChat ? "Ask, search, or chat with Tai..." : "Send another message..."}
          value={value}
          onChange={(event) => setValue(event.target.value)}
          onKeyDown={handleKeyDown}
          disabled={isSubmitting}
          rows={1}
        />
        <InputGroupAddon align="block-end">
          <InputGroupButton
            variant="outline"
            className="rounded-full"
            size="icon-xs"
            type="button"
            disabled={isSubmitting}
            aria-label="Attach files"
          >
            <IconPaperclip />
          </InputGroupButton>
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <InputGroupButton
                variant="outline"
                className="!text-muted-foreground !text-xs"
                type="button"
                disabled={isSubmitting}
              >
                Auto
              </InputGroupButton>
            </DropdownMenuTrigger>
            <DropdownMenuContent side="top" align="start" className="[--radius:0.95rem]">
              <DropdownMenuItem>Auto</DropdownMenuItem>
              <DropdownMenuItem>Product search</DropdownMenuItem>
              <DropdownMenuItem>Comparison</DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
          <InputGroupText className="ml-auto text-xs text-muted-foreground">
            Press Enter to send
          </InputGroupText>
          <Separator orientation="vertical" className="!h-4" />
          <InputGroupButton
            variant="default"
            size="icon-xs"
            type="button"
            onClick={handleSend}
            disabled={isSubmitting || !value.trim()}
            aria-label="Send message"
          >
            <ArrowUpIcon color="white" />
            <span className="sr-only">Send</span>
          </InputGroupButton>
        </InputGroupAddon>
      </InputGroup>
    </div>
  );
}
