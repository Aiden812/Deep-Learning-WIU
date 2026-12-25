/* What people agree to: the version of the terms, the save choice, and the switch rows and links. */
import { useRouter } from "expo-router";
import { View } from "react-native";
import { C } from "../theme";
import { Press } from "./motion";
import { Switch, T } from "./ui";

/* Must match CONSENT_VERSION in accounts.py. Change both when src/app/terms.tsx changes what is
   collected or why, and everyone is asked again. */
export const CONSENT_VERSION = "2026-12-25.4";

/* Shown wherever the terms are accepted, so the photo check is never only in the small print. */
export const PHOTO_NOTICE = "Each time you do a screening, your photos and videos are sent to this app's server to be checked, then deleted. If this server makes 3D views, each video is also turned into one, and the server keeps that video and its 3D model until its own clean-up removes them or, if you save the result, until you delete it.";
export const HISTORY_TEXT = "Save my results";
export const HISTORY_HINT = "Optional. Keeps each result with its photos, videos and 3D views in your history until you delete them.";

export function Toggle({ on, label, hint, onPress, disabled }: { on: boolean; label: string; hint?: string; onPress: () => void; disabled?: boolean }) {
  return (
    <Press to={0.98} accessibilityRole="switch" accessibilityState={{ checked: on, disabled: !!disabled }} aria-checked={on} accessibilityLabel={label} accessibilityHint={hint}
      onPress={disabled ? undefined : onPress} style={[{ flexDirection: "row", alignItems: "center", gap: 14, minHeight: 48 }, disabled && { opacity: 0.55 }]}>
      <Switch on={on} />
      <View style={{ flex: 1 }}>
        <T w={500}>{label}</T>
        {hint ? <T size={14} color={C.ink2}>{hint}</T> : null}
      </View>
    </Press>
  );
}

export function TermsLinks() {
  const router = useRouter();
  const link = (label: string, href: "/terms" | "/privacy") => (
    <T w={500} size={14} accessibilityRole="link" onPress={() => router.push(href)} style={{ textDecorationLine: "underline" }}>{label}</T>
  );
  return (
    <View style={{ flexDirection: "row", flexWrap: "wrap", columnGap: 20, rowGap: 8 }}>
      {link("Terms of Service", "/terms")}
      {link("How we use your data (PDPA)", "/privacy")}
    </View>
  );
}
