/* Smiley, the AI chat: its face, and the button at the bottom right of every signed-in page that opens it. */
import { useIsFocused } from "expo-router";
import { useEffect, useRef } from "react";
import { Animated, Platform, StyleSheet, View } from "react-native";
import { SvgXml } from "react-native-svg";
import { SMILEY_TOOTH } from "../art";
import { useChat, type Topic } from "../state/chat";
import { useServer } from "../state/server";
import { C } from "../theme";
import { Press, useReducedMotion } from "./motion";

/* The button's size, and the room a page leaves under its content so the button never covers the end of it. */
const SIZE = 60;
export const LAUNCHER_ROOM = SIZE + 32;

/* A smiling tooth. With `blink` it blinks every few seconds. */
export function SmileyFace({ size, blink = false }: { size: number; blink?: boolean }) {
  const lids = useRef(new Animated.Value(1)).current;
  const still = useReducedMotion();
  useEffect(() => {
    if (!blink || still !== false) return;
    const move = (toValue: number, delay = 0) => Animated.timing(lids, { toValue, delay, duration: 90, useNativeDriver: Platform.OS !== "web" });
    const loop = Animated.loop(Animated.sequence([move(0.1, 3600), move(1), move(0.1, 120), move(1)]));
    loop.start();
    return () => { loop.stop(); lids.setValue(1); };
  }, [blink, still, lids]);
  const eye = size * 0.1;
  return (
    <View style={{ width: size, height: size * 1.1 }} pointerEvents="none">
      <SvgXml xml={SMILEY_TOOTH} width={size} height={size * 1.1} />
      {[0.35, 0.65].map((x) => (
        <Animated.View key={x} style={{ position: "absolute", left: size * x - eye / 2, top: size * 0.27, width: eye, height: eye * 1.4,
          borderRadius: eye / 2, backgroundColor: C.ink, transform: [{ scaleY: lids }] }} />
      ))}
    </View>
  );
}

/* Opens the chat, or null when this page can't: nobody is signed in, or the server has said it can't answer. */
export function useSmiley() {
  const chat = useChat();
  const { meta } = useServer();
  return meta?.features?.ask === false ? null : chat;
}

export function SmileyLauncher({ topic, right, bottom }: { topic?: Topic; right: number; bottom: number }) {
  const chat = useSmiley();
  const focused = useIsFocused();
  if (!chat) return null;
  return (
    <View style={{ position: "absolute", right, bottom }} pointerEvents="box-none">
      <Press to={0.88} lift={4} accessibilityRole="button" accessibilityLabel="Open Smiley"
        onPress={() => chat(topic)} style={({ hovered }) => [s.button, hovered && { backgroundColor: C.peach }]}>
        <SmileyFace size={34} blink={focused} />
      </Press>
    </View>
  );
}

const s = StyleSheet.create({
  button: { width: SIZE, height: SIZE, borderRadius: SIZE / 2, alignItems: "center", justifyContent: "center", backgroundColor: C.peach2,
    borderWidth: 3, borderColor: C.surface, boxShadow: "0px 6px 18px rgba(60, 40, 25, 0.28)" },
});
