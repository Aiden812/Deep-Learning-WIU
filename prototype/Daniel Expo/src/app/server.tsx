/* The server address and the classifier switch. Open to everyone: a phone needs it before signing in. */
import { useRouter } from "expo-router";
import { useEffect, useState } from "react";
import { StyleSheet, View } from "react-native";
import { describeBase, normaliseBase } from "../api";
import { Choice, Confirm, Field, Message } from "../components/forms";
import { Page } from "../components/Shell";
import { Btn, Card, CardTitle, Dot, T } from "../components/ui";
import { useAuth } from "../state/auth";
import { useServer } from "../state/server";
import { C } from "../theme";

export default function ServerPage() {
  const router = useRouter();
  const { user, forget } = useAuth();
  const { base, status, classifier, setClassifier, connect, recheck } = useServer();
  const [draft, setDraft] = useState(base);
  const [asking, setAsking] = useState(false);
  useEffect(() => setDraft(base), [base]);
  const change = normaliseBase(draft) !== base;

  const apply = async () => {
    if (user && change) forget(); // before switching, so this account's session isn't sent to another server
    setAsking(false);
    connect(draft);
  };
  const label = { checking: "Checking…", ok: "Connected", down: "Not reachable" }[status];
  const color = { checking: C.ink3, ok: C.u1, down: C.u4 }[status];
  return (
    <Page title="Server" width={640} intro="Runs the models and keeps accounts and history."
      back={() => (router.canGoBack() ? router.back() : router.replace("/"))}>
      {(layout) => (
        <>
          <Card narrow={layout.narrow} style={{ gap: 18 }}>
            <View style={s.status} accessibilityLiveRegion="polite">
              <Dot color={color} size={12} />
              <View style={{ flex: 1 }}><T w={600}>{label}</T><T size={14} color={C.ink2}>{describeBase(base)}</T></View>
            </View>
            {status === "down" && <Message tone="error">Start the server on your computer, and check that this device is on the same Wi-Fi.</Message>}
            <Field label="Server address" value={draft} onChangeText={setDraft} placeholder="192.168.1.5:8713" autoCapitalize="none" keyboardType="url"
              hint="The address server.py prints. Leave it empty to find the server automatically." onSubmitEditing={() => (user && change ? setAsking(true) : apply())} />
            <Btn label={change ? "Connect" : "Check again"} icon={change ? "server" : "refresh"} onPress={() => (!change ? recheck() : user ? setAsking(true) : apply())} />
          </Card>
          <Card narrow={layout.narrow}>
            <CardTitle>Issue classifier</CardTitle>
            <Choice label="For this visit" hint="With it off, only the detector decides." value={classifier ?? "default"} onChange={(v) => setClassifier(v === "default" ? null : v)}
              options={[["default", "Server default"], ["on", "On"], ["off", "Off (YOLO only)"]]} />
          </Card>
          <Confirm visible={asking} title="Change server?" action="Change server" onClose={() => setAsking(false)} onConfirm={apply}
            text="Accounts belong to one server, so you'll be signed out here. Nothing is deleted." />
        </>
      )}
    </Page>
  );
}

const s = StyleSheet.create({ status: { flexDirection: "row", alignItems: "center", gap: 12 } });
