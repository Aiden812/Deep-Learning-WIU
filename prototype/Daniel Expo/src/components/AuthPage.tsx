/* The frame of the sign-in, sign-up and reset pages: one form, one button, and a link elsewhere. */
import { useRouter } from "expo-router";
import { useState, type ReactNode } from "react";
import { StyleSheet, View } from "react-native";
import { ApiError, errorText } from "../api";
import { Message } from "./forms";
import { Press } from "./motion";
import { Page } from "./Shell";
import { Btn, Card, T } from "./ui";
import { C } from "../theme";

export const MIN_PASSWORD = 8;

/* A quiet text link, for the ways out of a form that shouldn't compete with its button. */
export function AuthLink({ label, onPress }: { label: string; onPress: () => void }) {
  return (
    <Press accessibilityRole="link" onPress={onPress} style={s.link}>
      {({ pressed, hovered }: any) => <T w={500} size={15} color={pressed || hovered ? C.ink2 : C.ink} style={{ textDecorationLine: "underline" }}>{label}</T>}
    </Press>
  );
}

export function AuthPage({ title, intro, action, check, onSubmit, children, other, below }: {
  title: string; intro?: string; action: string;
  /* Says what is missing, or null when the form can be sent. */
  check: () => string | null;
  onSubmit: () => Promise<void>;
  children: (submit: () => void) => ReactNode;
  /* The other way in, under the button: "New here? Create an account". */
  other?: { text: string; label: string; onPress: () => void };
  below?: ReactNode;
}) {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<{ text: string; offline: boolean } | null>(null);
  const submit = async () => {
    if (busy) return;
    const missing = check();
    if (missing) return setError({ text: missing, offline: false });
    setBusy(true);
    setError(null);
    try {
      await onSubmit(); // on success app/(auth)/_layout.tsx moves on
    } catch (e) {
      setError({ text: errorText(e), offline: e instanceof ApiError && e.status === 0 });
    } finally {
      setBusy(false);
    }
  };
  return (
    <Page center title={title} intro={intro} width={480} back={() => (router.canGoBack() ? router.back() : router.replace("/welcome"))}>
      {(layout) => (
        <>
          <Card narrow={layout.narrow} style={{ gap: 22 }}>
            {children(submit)}
            {error && (
              <Message tone="error" action={error.offline ? <Btn label="Server settings" icon="server" variant="soft" size="sm" onPress={() => router.push("/server")} /> : undefined}>
                {error.text}
              </Message>
            )}
            <Btn label={busy ? "One moment…" : action} size="lg" style={{ marginTop: 4 }} block disabled={busy} onPress={submit} />
            {other && (
              <View style={s.other}>
                <T size={15} color={C.ink2}>{other.text}</T>
                <AuthLink label={other.label} onPress={other.onPress} />
              </View>
            )}
          </Card>
          {below}
        </>
      )}
    </Page>
  );
}

const s = StyleSheet.create({
  link: { minHeight: 44, justifyContent: "center" },
  other: { flexDirection: "row", flexWrap: "wrap", alignItems: "center", justifyContent: "center", columnGap: 6, marginVertical: -10 },
});
