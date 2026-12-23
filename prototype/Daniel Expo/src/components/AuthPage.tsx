/* The frame of the sign-in, sign-up and reset pages: one form, one button, and a link elsewhere. */
import { useRouter } from "expo-router";
import { useState, type ReactNode } from "react";
import { ApiError, errorText } from "../api";
import { Message } from "./forms";
import { Page } from "./Shell";
import { Btn, Card } from "./ui";

export const MIN_PASSWORD = 8;

export function AuthPage({ title, intro, action, check, onSubmit, children, below }: {
  title: string; intro?: string; action: string;
  /* Says what is missing, or null when the form can be sent. */
  check: () => string | null;
  onSubmit: () => Promise<void>;
  children: (submit: () => void) => ReactNode;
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
    <Page title={title} intro={intro} width={480} back={() => (router.canGoBack() ? router.back() : router.replace("/welcome"))}>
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
          </Card>
          {below}
        </>
      )}
    </Page>
  );
}
