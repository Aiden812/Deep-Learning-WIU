/* Signed-in pages; everyone else is sent to the welcome page. The screenings state lives here, so signing out clears it. */
import { Redirect, Stack } from "expo-router";
import { useAuth } from "../../state/auth";
import { ScreeningsProvider } from "../../state/screenings";
import { SavePrompt } from "../../components/SavePrompt";
import { ChatProvider } from "../../components/ChatPanel";
import { C } from "../../theme";

export const unstable_settings = { anchor: "(tabs)" };

export default function AppLayout() {
  const { user, recoveryCode } = useAuth();
  if (!user) return <Redirect href="/welcome" />;
  if (recoveryCode) return <Redirect href="/save-code" />;
  return (
    <ScreeningsProvider>
      <ChatProvider key={user.email}>
        <Stack screenOptions={{ headerShown: false, contentStyle: { backgroundColor: C.bg } }} />
      </ChatProvider>
      <SavePrompt key={`save-${user.email}`} />
    </ScreeningsProvider>
  );
}
