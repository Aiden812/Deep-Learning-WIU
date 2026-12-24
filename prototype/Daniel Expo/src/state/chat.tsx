import { createContext, useContext } from "react";

export type Topic = { condition?: string; id?: string };
export const ChatContext = createContext<((topic?: Topic) => void) | null>(null);
export const useChat = () => useContext(ChatContext);
