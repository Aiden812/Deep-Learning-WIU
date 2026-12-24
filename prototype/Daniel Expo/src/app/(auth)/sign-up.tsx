import { useRouter } from "expo-router";
import { useState } from "react";
import { AuthPage, MIN_PASSWORD } from "../../components/AuthPage";
import { PHOTO_NOTICE, TermsLinks, Toggle } from "../../components/Consent";
import { Field } from "../../components/forms";
import { useAuth } from "../../state/auth";

export default function SignUp() {
  const router = useRouter();
  const { signUp } = useAuth();
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [terms, setTerms] = useState(false);
  return (
    <AuthPage title="Create your account" action="Create account"
      check={() => (!name.trim() ? "Enter your name." : !email.trim() ? "Enter your email."
        : password.length < MIN_PASSWORD ? `Use a password of at least ${MIN_PASSWORD} characters.` : !terms ? "Accept the Terms of Service to create an account." : null)}
      onSubmit={() => signUp(name, email, password)}
      other={{ text: "Already have an account?", label: "Sign in", onPress: () => router.replace("/sign-in") }}>
      {(submit) => (
        <>
          <Field label="Name" value={name} onChangeText={setName} autoComplete="name" maxLength={60} onSubmitEditing={submit} />
          <Field label="Email" value={email} onChangeText={setEmail} keyboardType="email-address" autoCapitalize="none" autoComplete="email" onSubmitEditing={submit} />
          <Field label="Password" secret hint={`At least ${MIN_PASSWORD} characters.`} value={password} onChangeText={setPassword}
            autoCapitalize="none" autoComplete="new-password" onSubmitEditing={submit} />
          <Toggle on={terms} label="I accept the Terms of Service" hint={PHOTO_NOTICE} onPress={() => setTerms(!terms)} />
          <TermsLinks />
        </>
      )}
    </AuthPage>
  );
}
