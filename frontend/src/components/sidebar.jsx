import { MessagesSquare, CirclePlus, Star, Cog } from "lucide-react";

import { NavMain } from "@/components/nav-main";
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarHeader,
  SidebarRail,
  SidebarTrigger,
} from "@/components/ui/sidebar";
const navItems = [
  {
    id: "new-chat",
    title: "new chat",
    icon: CirclePlus,
  },
  {
    id: "chat-history",
    title: "chat history",
    icon: MessagesSquare,
  },
  {
    id: "saved-products",
    title: "saved products",
    icon: Star,
  },
];

export function AppSidebar({ activeItem = "new-chat", onSelectItem, ...props }) {
  const items = navItems.map((item) => ({
    ...item,
    isActive: item.id === activeItem,
  }));

  return (
    <Sidebar collapsible="icon" {...props}>
      <SidebarHeader className="px-2">
        <div className="flex items-center gap-2">
          <SidebarTrigger className="size-8" />
          <span className="font-bold leading-none group-data-[collapsible=icon]:hidden">
            tAI
          </span>
        </div>
      </SidebarHeader>
      <SidebarContent>
        <NavMain items={items} onItemSelect={onSelectItem} />
      </SidebarContent>
      <SidebarFooter>
        <Cog />
      </SidebarFooter>
      <SidebarRail />
    </Sidebar>
  );
}
