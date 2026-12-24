/* Old bookmarks open the panel over Home. */
import { Redirect, useLocalSearchParams } from "expo-router";
import { useEffect } from "react";
import { useChat } from "../../state/chat";

export default function Ask() {
  const chat = useChat();
  const { condition, id } = useLocalSearchParams<{ condition?: string; id?: string }>();
  useEffect(() => { chat?.({ condition, id }); }, []);
  return <Redirect href="/" />;
}
