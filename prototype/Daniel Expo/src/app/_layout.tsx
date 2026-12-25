/* Root: fonts, the server and account state, and the page stack. */
import {
  Outfit_300Light, Outfit_400Regular, Outfit_500Medium, Outfit_600SemiBold, useFonts,
} from "@expo-google-fonts/outfit";
import { Stack } from "expo-router";
import { StatusBar } from "expo-status-bar";
import { useEffect } from "react";
import { ActivityIndicator, View } from "react-native";
import { SafeAreaProvider } from "react-native-safe-area-context";
import { FAVICON } from "../art";
import { ChatProvider } from "../components/ChatPanel";
import { STACK } from "../components/Shell";
import { isWeb } from "../components/ui";
import { AuthProvider, useAuth } from "../state/auth";
import { ServerProvider } from "../state/server";
import { C } from "../theme";

export default function Root() {
  const [fontsLoaded] = useFonts({ Outfit_300Light, Outfit_400Regular, Outfit_500Medium, Outfit_600SemiBold });
  useEffect(() => {
    if (!isWeb) return;
    let link = document.querySelector<HTMLLinkElement>("link[rel='icon']");
    if (!link) { link = document.createElement("link"); link.rel = "icon"; document.head.appendChild(link); }
    link.href = FAVICON;
    document.body.style.backgroundColor = C.bg;
    // The recessed wrapper draws focus and includes the password reveal button.
    const style = document.createElement("style");
    style.textContent = `input[data-testid="smile-field"]:focus { outline: none !important; }
    input[data-testid="smile-field"]:is(:autofill, :-webkit-autofill) {
      box-shadow: inset 0 0 0 1000px ${C.bg} !important;
      -webkit-text-fill-color: ${C.ink};
    }
    /* Scroll bars: a rounded thumb floating on whatever is behind it. Firefox has no pill, only colours;
       setting those in Chrome or Safari would switch the pill off. */
    ::-webkit-scrollbar { width: 14px; height: 14px; }
    ::-webkit-scrollbar-track, ::-webkit-scrollbar-corner { background: transparent; }
    ::-webkit-scrollbar-thumb { background: ${C.scroll} content-box; border: 4px solid transparent; border-radius: 999px; min-height: 48px; }
    ::-webkit-scrollbar-thumb:hover, ::-webkit-scrollbar-thumb:active { background-color: ${C.ink3}; }
    @supports not selector(::-webkit-scrollbar) {
      * { scrollbar-width: thin; scrollbar-color: ${C.scroll} transparent; }
    }`;
    document.head.appendChild(style);
    return () => style.remove();
  }, []);
  return (
    <SafeAreaProvider>
      <StatusBar style="dark" />
      <ServerProvider>
        <AuthProvider>{fontsLoaded ? <Pages /> : <Splash />}</AuthProvider>
      </ServerProvider>
    </SafeAreaProvider>
  );
}

const Splash = () => (
  <View style={{ flex: 1, alignItems: "center", justifyContent: "center", backgroundColor: C.bg }}><ActivityIndicator color={C.ink} /></View>
);

function Pages() {
  // Wait for the saved session, so a signed-in visitor isn't sent to the welcome page first. Which pages
  // need an account is decided in (app)/_layout and (auth)/_layout.
  if (!useAuth().ready) return <Splash />;
  // Out here so that Smiley also covers the pages anyone can open, such as the terms, once signed in.
  return <ChatProvider><Stack screenOptions={{ ...STACK, animation: "fade" }} /></ChatProvider>;
}
