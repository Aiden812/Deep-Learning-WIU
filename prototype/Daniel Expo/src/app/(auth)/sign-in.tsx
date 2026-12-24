import { useRouter } from "expo-router";
import { useState } from "react";
import { View } from "react-native";
import { AuthLink, AuthPage } from "../../components/AuthPage";
import { Field } from "../../components/forms";
import { useAuth } from "../../state/auth";

export default function SignIn() {
  const router = useRouter();
  const { signIn } = useAuth();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  return (
    <AuthPage title="Sign in" action="Sign in"
      check={() => (!email.trim() ? "Enter your email." : !password ? "Enter your password." : null)}
      onSubmit={() => signIn(email, password)}
      other={{ text: "New here?", label: "Create an account", onPress: () => router.replace("/sign-up") }}>
      {(submit) => (
        <>
          <Field label="Email" value={email} onChangeText={setEmail} keyboardType="email-address" autoCapitalize="none" autoComplete="email" onSubmitEditing={submit} />
          <Field label="Password" secret value={password} onChangeText={setPassword} autoCapitalize="none" autoComplete="current-password" onSubmitEditing={submit} />
          <View style={{ alignSelf: "flex-end", marginTop: -18, marginBottom: -14 }}>
            <AuthLink label="Forgot password?" onPress={() => router.push("/forgot")} />
          </View>
        </>
      )}
    </AuthPage>
  );
}
