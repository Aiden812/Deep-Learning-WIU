import { useState } from "react";
import { AuthPage, MIN_PASSWORD } from "../../components/AuthPage";
import { Field } from "../../components/forms";
import { T } from "../../components/ui";
import { useAuth } from "../../state/auth";
import { C } from "../../theme";

export default function Forgot() {
  const { recover } = useAuth();
  const [email, setEmail] = useState("");
  const [code, setCode] = useState("");
  const [password, setPassword] = useState("");
  return (
    <AuthPage title="Reset your password" intro="Use the recovery code you were given when you created your account." action="Set new password"
      check={() => (!email.trim() ? "Enter your email." : !code.trim() ? "Enter your recovery code."
        : password.length < MIN_PASSWORD ? `Use a password of at least ${MIN_PASSWORD} characters.` : null)}
      onSubmit={() => recover(email, code, password)}
      below={<T size={15} color={C.ink2}>Lost the code too? We don't send reset emails, so the account can't be recovered. You can create a new one with a different email.</T>}>
      {(submit) => (
        <>
          <Field label="Email" value={email} onChangeText={setEmail} keyboardType="email-address" autoCapitalize="none" autoComplete="email" onSubmitEditing={submit} />
          <Field label="Recovery code" value={code} onChangeText={setCode} autoCapitalize="characters" autoComplete="off" placeholder="ABCDE-FGHIJ-KLMNO-PQRST" onSubmitEditing={submit} />
          <Field label="New password" secret hint={`At least ${MIN_PASSWORD} characters. Every device will be signed out.`} value={password} onChangeText={setPassword}
            autoCapitalize="none" autoComplete="new-password" onSubmitEditing={submit} />
        </>
      )}
    </AuthPage>
  );
}
