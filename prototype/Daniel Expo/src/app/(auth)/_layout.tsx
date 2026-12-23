/* Signed-out pages. Signing in or up moves on to the app (or to the new recovery code first). */
import { Redirect, Stack } from "expo-router";
import { useAuth } from "../../state/auth";
import { C } from "../../theme";

export default function AuthLayout() {
  const { user, recoveryCode } = useAuth();
  if (user) return <Redirect href={recoveryCode ? "/save-code" : "/"} />;
  return <Stack screenOptions={{ headerShown: false, contentStyle: { backgroundColor: C.bg } }} />;
}
