import { useRouter } from "expo-router";
import { useState } from "react";
import { AuthPage, MIN_PASSWORD } from "../../components/AuthPage";
import { Field } from "../../components/forms";
import { Btn, T } from "../../components/ui";
import { useAuth } from "../../state/auth";
import { C } from "../../theme";

export default function SignUp() {
  const router = useRouter();
  const { signUp } = useAuth();
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  return (
    <AuthPage title="Create your account" intro="Your screenings are saved here, so you can look back and compare." action="Create account"
      check={() => (!name.trim() ? "Enter your name." : !email.trim() ? "Enter your email."
        : password.length < MIN_PASSWORD ? `Use a password of at least ${MIN_PASSWORD} characters.` : null)}
      onSubmit={() => signUp(name, email, password)}
      below={<Btn label="I already have an account" variant="soft" size="sm" onPress={() => router.replace("/sign-in")} />}>
      {(submit) => (
        <>
          <Field label="Name" value={name} onChangeText={setName} autoComplete="name" maxLength={60} onSubmitEditing={submit} />
          <Field label="Email" value={email} onChangeText={setEmail} keyboardType="email-address" autoCapitalize="none" autoComplete="email" onSubmitEditing={submit} />
          <Field label="Password" secret hint={`At least ${MIN_PASSWORD} characters.`} value={password} onChangeText={setPassword}
            autoCapitalize="none" autoComplete="new-password" onSubmitEditing={submit} />
          <T size={14} color={C.ink2}>
            Your account, results and one photo per screening are stored on this app's server. You can delete them at any time.{" "}
            <T w={500} size={14} accessibilityRole="link" onPress={() => router.push("/privacy")} style={{ textDecorationLine: "underline" }}>How we use your data</T>
          </T>
        </>
      )}
    </AuthPage>
  );
}
