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
  return <Stack screenOptions={{ headerShown: false, contentStyle: { backgroundColor: C.bg } }} />;
}
