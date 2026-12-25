/* Form fields, messages, loading and empty states, choices, and the confirm dialog. */
import { useState, type ReactNode } from "react";
import {
  ActivityIndicator, Modal, StyleSheet, TextInput, View, type TextInputProps,
} from "react-native";
import Mail from "lucide-react-native/icons/mail";
import Lock from "lucide-react-native/icons/lock";
import { errorText } from "../api";
import { Icon, type IconName } from "../icons";
import { C, FONT, R, SHADOW } from "../theme";
import { Enter, Pop, PopIn, Press, useReducedMotion } from "./motion";
import { Btn, Card, T } from "./ui";

export function Field({ label, hint, secret, ...input }: TextInputProps & { label: string; hint?: string; secret?: boolean }) {
  const [hidden, setHidden] = useState(true);
  const [focus, setFocus] = useState(false);
  const email = input.keyboardType === "email-address";
  const Leading = secret ? Lock : email ? Mail : null;
  return (
    <View style={{ gap: 8 }}>
      <T w={500} size={15} style={{ marginLeft: 4 }}>{label}</T>
      <View style={[s.inputWrap, focus && s.focus]}>
        {Leading && <View pointerEvents="none" style={{ paddingLeft: 18 }}><Leading size={18} strokeWidth={1.7} color={focus ? C.ink : C.ink3} /></View>}
        <TextInput
          placeholder={email ? "you@example.com" : secret && input.autoComplete === "current-password" ? "Enter your password" : undefined}
          {...input}
          testID="smile-field"
          accessibilityLabel={label}
          secureTextEntry={secret && hidden}
          autoCorrect={false}
          placeholderTextColor={C.ink3}
          onFocus={() => setFocus(true)}
          onBlur={() => setFocus(false)}
          style={[s.input, Leading && { paddingLeft: 12 }]}
        />
        {secret && (
          <Press accessibilityRole="button" accessibilityLabel={hidden ? `Show ${label.toLowerCase()}` : `Hide ${label.toLowerCase()}`}
            onPress={() => setHidden(!hidden)} hitSlop={8} style={s.eye}>
            <Icon name={hidden ? "eye" : "eye-off"} size={20} color={C.ink2} />
          </Press>
        )}
      </View>
      {hint ? <T size={14} color={C.ink3}>{hint}</T> : null}
    </View>
  );
}

export function Message({ tone = "info", children, action, aside }: {
  tone?: "info" | "error" | "good"; children: ReactNode; action?: ReactNode; /* Something small at the end of the line. */ aside?: ReactNode;
}) {
  const icon: IconName = tone === "error" ? "triangle-alert" : tone === "good" ? "circle-check" : "info";
  const color = tone === "error" ? C.u4 : tone === "good" ? C.u1 : C.ink2;
  return (
    <Enter from={10}><View style={[s.message, { borderColor: color }]} accessibilityRole={tone === "error" ? "alert" : undefined} accessibilityLiveRegion="polite">
      <PopIn delay={120}><Icon name={icon} size={20} color={color} /></PopIn>
      <View style={{ flex: 1, gap: 10 }}>
        <T size={15}>{children}</T>
        {action}
      </View>
      {aside}
    </View></Enter>
  );
}

export function Loading({ label }: { label: string }) {
  return (
    <View style={s.center} accessibilityLiveRegion="polite">
      <ActivityIndicator color={C.ink} />
      <T color={C.ink2}>{label}</T>
    </View>
  );
}

export function Empty({ icon, title, text, action }: { icon: IconName; title: string; text: string; action?: ReactNode }) {
  return (
    <Card style={s.empty}>
      <PopIn delay={160} style={s.emptyIcon}><Icon name={icon} size={28} /></PopIn>
      <T w={500} size={22} style={{ textAlign: "center" }}>{title}</T>
      <T color={C.ink2} style={{ textAlign: "center", maxWidth: 420 }}>{text}</T>
      {action && <View style={{ alignItems: "center" }}>{action}</View>}
    </Card>
  );
}

/* One of a few answers, as tappable rows of chips. */
export function Choice<V extends string>({ label, hint, value, options, onChange }: {
  label: string; hint?: string; value: V | undefined; options: readonly (readonly [V, string])[]; onChange: (v: V) => void;
}) {
  return (
    <View style={{ gap: 10 }} accessibilityRole="radiogroup" accessibilityLabel={label}>
      <View>
        <T w={500}>{label}</T>
        {hint ? <T size={14} color={C.ink3}>{hint}</T> : null}
      </View>
      <View style={s.choices}>
        {options.map(([v, text]) => {
          const on = v === value;
          return (
            <Press key={v} accessibilityRole="radio" accessibilityState={{ checked: on }} accessibilityLabel={text} onPress={() => onChange(v)}
              style={[s.choice, on ? { backgroundColor: C.dark } : { boxShadow: SHADOW.raiseSm }]}>
              {on && <PopIn><Icon name="check" size={16} color={C.onDark} /></PopIn>}
              <T w={500} size={15} color={on ? C.onDark : C.ink}>{text}</T>
            </Press>
          );
        })}
      </View>
    </View>
  );
}

/* A tappable row that opens a page. */
export function Row({ icon, title, text, onPress, danger, tail = "chevron-right" }: {
  icon: IconName; title: string; text?: string; onPress: () => void; danger?: boolean; tail?: IconName;
}) {
  return (
    <Press to={0.98} accessibilityRole="button" accessibilityLabel={title} onPress={onPress}
      style={({ pressed, hovered }) => [s.row, (pressed || hovered) && { backgroundColor: C.surface2 }]}>
      <View style={s.rowIcon}><Icon name={icon} size={20} color={danger ? C.u4 : C.ink} /></View>
      <View style={{ flex: 1, minWidth: 0 }}>
        <T w={500} color={danger ? C.u4 : C.ink}>{title}</T>
        {text ? <T size={14} color={C.ink2}>{text}</T> : null}
      </View>
      <Icon name={tail} size={18} color={C.ink3} />
    </Press>
  );
}

/* The box every pop-up question uses. */
export function Dialog({ visible, title, onClose, children, buttons }: { visible: boolean; title: string; onClose: () => void; children: ReactNode; buttons: ReactNode }) {
  const still = useReducedMotion();
  return (
    <Modal visible={visible} transparent animationType={still ? "none" : "fade"} onRequestClose={onClose}>
      <View style={s.backdrop}>
        <Pop open={visible} style={s.dialog} accessibilityViewIsModal accessibilityLabel={title}>
          <T w={500} size={22} accessibilityRole="header">{title}</T>
          {children}
          <View style={s.dialogBtns}>{buttons}</View>
        </Pop>
      </View>
    </Modal>
  );
}

/* Asks before something that can't be undone, with the password when the server wants it. */
export function Confirm({ visible, title, text, action, password, onClose, onConfirm }: {
  visible: boolean; title: string; text: string; action: string; password?: boolean;
  onClose: () => void; onConfirm: (password: string) => Promise<void>;
}) {
  const [pw, setPw] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const close = () => { if (busy) return; setPw(""); setError(null); onClose(); };
  const go = async () => {
    if (busy || (password && !pw)) return;
    setBusy(true);
    setError(null);
    try {
      await onConfirm(pw);
      setPw("");
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <Dialog visible={visible} title={title} onClose={close} buttons={
      <>
        <Btn label="Cancel" variant="soft" onPress={close} disabled={busy} />
        <Btn label={busy ? "One moment…" : action} onPress={go} disabled={busy || (password && !pw)} />
      </>
    }>
      <T color={C.ink2}>{text}</T>
      {password && <Field label="Current password" secret value={pw} onChangeText={setPw} autoCapitalize="none" autoComplete="current-password" onSubmitEditing={go} />}
      {error && <Message tone="error">{error}</Message>}
    </Dialog>
  );
}

const s = StyleSheet.create({
  inputWrap: { flexDirection: "row", alignItems: "center", borderRadius: 19, overflow: "hidden", backgroundColor: C.bg, borderWidth: 1, borderColor: "#e2d6cc", boxShadow: SHADOW.insetSm },
  focus: { borderColor: C.ink2, boxShadow: `${SHADOW.insetSm}, 0 0 0 3px ${C.peach}` },
  input: { flex: 1, minWidth: 0, minHeight: 40, marginVertical: 7, marginRight: 8, backgroundColor: "transparent", paddingHorizontal: 16, fontFamily: FONT[400], fontSize: 17, color: C.ink, outlineWidth: 0 } as any,
  eye: { paddingHorizontal: 16, minHeight: 44, justifyContent: "center" },
  message: { flexDirection: "row", alignItems: "flex-start", gap: 12, padding: 14, borderRadius: R.sm, backgroundColor: C.surface, borderWidth: 1 },
  center: { alignItems: "center", justifyContent: "center", gap: 12, paddingVertical: 64 },
  empty: { alignItems: "center", gap: 12, paddingVertical: 48 },
  emptyIcon: { width: 64, height: 64, borderRadius: 22, alignItems: "center", justifyContent: "center", backgroundColor: C.peach },
  choices: { flexDirection: "row", flexWrap: "wrap", gap: 10 },
  choice: { flexDirection: "row", alignItems: "center", gap: 8, minHeight: 44, paddingHorizontal: 18, borderRadius: 22, backgroundColor: C.surface },
  row: { flexDirection: "row", alignItems: "center", gap: 14, paddingVertical: 12, paddingHorizontal: 12, borderRadius: R.sm },
  rowIcon: { width: 44, height: 44, borderRadius: 14, alignItems: "center", justifyContent: "center", backgroundColor: C.surface2 },
  backdrop: { flex: 1, backgroundColor: "rgba(18,17,16,0.45)", alignItems: "center", justifyContent: "center", padding: 16 },
  dialog: { width: "100%", maxWidth: 440, gap: 16, backgroundColor: C.surface, borderRadius: R.lg, padding: 24, boxShadow: "0 12px 40px rgba(18,17,16,0.25)" },
  dialogBtns: { flexDirection: "row", flexWrap: "wrap", justifyContent: "flex-end", gap: 10 },
});
