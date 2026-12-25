import { Redirect } from "expo-router";
import { useState } from "react";
import { CodeCard } from "../components/CodeCard";
import { Press } from "../components/motion";
import { BackNext, Page } from "../components/Shell";
import { Card, Switch, T } from "../components/ui";
import { useAuth } from "../state/auth";

export default function SaveCode() {
  const { user, recoveryCode, codeSaved } = useAuth();
  const [saved, setSaved] = useState(false);
  if (!user || !recoveryCode) return <Redirect href={user ? "/" : "/welcome"} />;
  return (
    <Page title="Save your recovery code" width={560}
      intro="If you forget your password, this code is the only way back in. We can't show it again."
      footer={<BackNext next={codeSaved} nextLabel="Continue" disabled={!saved} />}>
      {(layout) => (
        <Card narrow={layout.narrow} style={{ gap: 22 }}>
          <CodeCard code={recoveryCode} />
          <T>Write it down, or keep it in a password manager.</T>
          <Press to={0.98} accessibilityRole="switch" accessibilityState={{ checked: saved }} accessibilityLabel="I've saved my code" onPress={() => setSaved(!saved)}
            style={{ flexDirection: "row", alignItems: "center", gap: 14, minHeight: 44 }}>
            <Switch on={saved} />
            <T w={500}>I've saved my code</T>
          </Press>
        </Card>
      )}
    </Page>
  );
}
