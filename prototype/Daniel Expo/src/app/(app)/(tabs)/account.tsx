import { useRouter } from "expo-router";
import { View } from "react-native";
import { Row } from "../../../components/forms";
import { Page } from "../../../components/Shell";
import { Card, T } from "../../../components/ui";
import { useAuth } from "../../../state/auth";
import { useServer } from "../../../state/server";
import { C } from "../../../theme";

export default function Account() {
  const router = useRouter();
  const { user, signOut } = useAuth();
  const { status } = useServer();
  return (
    <Page tabs title="Account" width={640}>
      {() => (
        <>
          <View><T w={600} size={20}>{user?.name}</T><T color={C.ink2}>{user?.email}</T></View>
          <Card style={{ padding: 10 }}>
            <Row icon="circle-user" title="Profile" text="Your name, and your answers for cost estimates" onPress={() => router.push("/settings/profile")} />
            <Row icon="key" title="Password and recovery" text="Change your password or get a new code" onPress={() => router.push("/settings/security")} />
            <Row icon="shield-check" title="Your permissions" text={user?.consent?.history ? "Your results are saved" : "Your results aren't saved"} onPress={() => router.push("/settings/consent")} />
            <Row icon="download" title="Your saved data" text="Download it, or delete your history or account" onPress={() => router.push("/settings/data")} />
          </Card>
          <Card style={{ padding: 10 }}>
            <Row icon="scale" title="Terms of Service" onPress={() => router.push("/terms")} />
            <Row icon="info" title="Your data and our limits" text="What is kept, and what the model can't do" onPress={() => router.push("/privacy")} />
            <Row icon="server" title="Server" text={{ checking: "Checking…", ok: "Connected", down: "Not reachable" }[status]} onPress={() => router.push("/server")} />
            <Row icon="log-out" title="Sign out" onPress={signOut} />
          </Card>
        </>
      )}
    </Page>
  );
}
