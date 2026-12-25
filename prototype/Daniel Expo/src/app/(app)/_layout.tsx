/* Signed-in pages; everyone else is sent to the welcome page. The screenings state lives here, so signing out clears it. */
import { Redirect, Stack } from "expo-router";
import { useAuth } from "../../state/auth";
import { ScreeningsProvider } from "../../state/screenings";
import { SavePrompt } from "../../components/SavePrompt";
import { STACK } from "../../components/Shell";

export const unstable_settings = { anchor: "(tabs)" };

export default function AppLayout() {
  const { user, recoveryCode } = useAuth();
  if (!user) return <Redirect href="/welcome" />;
  if (recoveryCode) return <Redirect href="/save-code" />;
  return (
    <ScreeningsProvider>
      <Stack screenOptions={STACK}>
        {/* These replace each other, in either direction, so the screen fades and Page slides its content. */}
        {["index", "meaning", "cost", "clinics"].map((x) => <Stack.Screen key={x} name={`result/[id]/${x}`} options={{ animation: "fade" }} />)}
      </Stack>
      <SavePrompt key={`save-${user.email}`} />
    </ScreeningsProvider>
  );
}
