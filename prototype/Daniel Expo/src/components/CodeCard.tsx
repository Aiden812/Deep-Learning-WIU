/* A recovery code, shown once. */
import { useState } from "react";
import { StyleSheet, View } from "react-native";
import { C, R } from "../theme";
import { Btn, T, isWeb } from "./ui";

export function CodeCard({ code }: { code: string }) {
  const [copied, setCopied] = useState(false);
  // Browsers only allow copying on https or localhost; elsewhere the code can still be selected.
  const canCopy = isWeb && typeof navigator !== "undefined" && !!navigator.clipboard;
  return (
    <View style={{ gap: 12 }}>
      <View style={s.box}>
        <T w={600} size={22} selectable accessibilityLabel={`Recovery code ${code}`} style={{ letterSpacing: 1, textAlign: "center", lineHeight: 34 }}>{code}</T>
      </View>
      {canCopy && (
        <Btn label={copied ? "Copied" : "Copy code"} icon={copied ? "check" : "copy"} variant="soft" size="sm"
          onPress={() => navigator.clipboard.writeText(code).then(() => setCopied(true), () => {})} />
      )}
    </View>
  );
}

const s = StyleSheet.create({ box: { padding: 20, borderRadius: R.sm, backgroundColor: C.peach } });
