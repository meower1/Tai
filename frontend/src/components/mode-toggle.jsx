import { Moon, Sun, Monitor } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useTheme } from "@/components/theme-provider";
import clsx from "clsx";

export function ModeToggle() {
  const { theme, setTheme } = useTheme();

  const options = [
    { value: "light", icon: Sun },
    { value: "system", icon: Monitor },
    { value: "dark", icon: Moon },
  ];

  return (
    <div className="flex items-center rounded-full border bg-muted p-0.5 gap-0.5">
      {options.map(({ value, icon: Icon }) => (
        <Button
          key={value}
          size="icon"
          variant="ghost"
          onClick={() => setTheme(value)}
          className={clsx(
            "h-7 w-7 rounded-full transition-all",
            theme === value && "bg-background shadow-sm",
          )}
        >
          <Icon className="h-3.5 w-3.5" />
        </Button>
      ))}
    </div>
  );
}
