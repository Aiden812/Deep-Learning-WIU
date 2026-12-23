import { useRouter } from "expo-router";
import { useState } from "react";
import { View } from "react-native";
import { AuthPage } from "../../components/AuthPage";
import { Field } from "../../components/forms";
import { Btn } from "../../components/ui";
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
      below={
        <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 10 }}>
          <Btn label="Forgot password" icon="key" variant="soft" size="sm" onPress={() => router.push("/forgot")} />
          <Btn label="Create an account" variant="soft" size="sm" onPress={() => router.replace("/sign-up")} />
        </View>
      }>
      {(submit) => (
        <>
          <Field label="Email" value={email} onChangeText={setEmail} keyboardType="email-address" autoCapitalize="none" autoComplete="email" onSubmitEditing={submit} />
          <Field label="Password" secret value={password} onChangeText={setPassword} autoCapitalize="none" autoComplete="current-password" onSubmitEditing={submit} />
        </>
      )}
    </AuthPage>
  );
}
