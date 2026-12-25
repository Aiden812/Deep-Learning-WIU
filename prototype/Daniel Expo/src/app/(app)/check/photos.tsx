/* Step 2: add photos or videos, and look them over before they are sent. */
import { useFocusEffect, useRouter } from "expo-router";
import { useCallback, useState } from "react";
import { Image, StyleSheet, View } from "react-native";
import { errorText } from "../../../api";
import { BuildMethod } from "../../../components/BuildMethod";
import { Message } from "../../../components/forms";
import { PopIn, Press } from "../../../components/motion";
import { BackNext, Page, Steps } from "../../../components/Shell";
import { Btn, Card, T, isWeb } from "../../../components/ui";
import { Icon } from "../../../icons";
import { pickFromCamera, pickFromLibrary, usePasteAndDrop } from "../../../platform/pickMedia";
import { describe } from "../../../screening";
import { useAuth } from "../../../state/auth";
import { useScreenings, type NewMedia } from "../../../state/screenings";
import { useServer } from "../../../state/server";
import { C, R, SHADOW } from "../../../theme";

const touch = !isWeb || (typeof window !== "undefined" && window.matchMedia?.("(pointer: coarse)").matches);
const pasteKey = isWeb && /Mac|iPhone|iPad/.test(navigator.platform) ? "⌘V" : "Ctrl+V";

export default function AddPhotos() {
  const router = useRouter();
  const consent = !!useAuth().user?.consent?.check;
  const { media, addMedia, removeMedia, method, setMethod } = useScreenings();
  const { meta } = useServer();
  const [error, setError] = useState<string | null>(null);

  // Opened by its address without having agreed yet: start at the beginning.
  useFocusEffect(useCallback(() => { if (!consent) router.replace("/check"); }, [consent]));

  const add = useCallback((items: NewMedia[]) => { setError(null); if (items.length) addMedia(items); }, [addMedia]);
  const wrongKind = useCallback(() => setError("That isn't a photo or video we can open."), []);
  const over = usePasteAndDrop(add, wrongKind);
  const from = (pick: () => Promise<NewMedia[]>) => () => { pick().then(add, (e) => setError(errorText(e))); };

  return (
    <Page title="Add photos" intro="One clear photo is enough. A few angles, or a short video, let us check more teeth." steps={<Steps current={2} />}
      footer={<BackNext back={() => (router.canGoBack() ? router.back() : router.replace("/check"))} next={() => router.push("/check/running")}
        nextLabel={media.length ? `Check ${describe(media)}` : "Check"} nextIcon="sparkles" disabled={!media.length} />}>
      {(layout) => {
        const tile = layout.narrow ? 100 : 148;
        return (
          <>
            <Card narrow={layout.narrow} style={{ gap: 20 }}>
              <View style={[s.drop, over && { backgroundColor: C.peach }]}>
                <T w={500} size={22} style={{ textAlign: "center" }}>{over ? "Drop to add" : media.length ? "Add more" : "Choose how to add them"}</T>
                {!touch && <T size={15} color={C.ink2} style={{ textAlign: "center" }}>You can also drop files here, or paste with {pasteKey}.</T>}
                <View style={s.buttons}>
                  <Btn label="Upload" icon="upload" variant={media.length ? "soft" : "dark"} onPress={from(pickFromLibrary)} />
                  <Btn label="Camera" icon="camera" variant="soft" onPress={from(pickFromCamera)} />
                </View>
              </View>
              {error && <Message tone="error">{error}</Message>}
            </Card>
            {media.length > 0 && (
              <View style={{ gap: 14 }}>
                <T w={500} size={20}>{describe(media)} added</T>
                <View style={s.grid}>
                  {media.map((m) => (
                    <PopIn key={m.id} from={0.7} style={{ width: tile, gap: 6 }}>
                      <View style={[s.item, { width: tile, height: tile }]}>
                        {m.thumb ? <Image source={{ uri: m.thumb }} style={StyleSheet.absoluteFill} resizeMode="cover" accessibilityLabel={m.label} />
                          : <Icon name="video" color={C.onDark2} size={28} />}
                        {m.kind === "video" && <View style={[s.badge, { left: 8, bottom: 8 }]}><Icon name="video" size={16} color="#fff" /></View>}
                        <Press to={0.85} accessibilityRole="button" accessibilityLabel={`Remove ${m.label}`} onPress={() => removeMedia(m.id)} hitSlop={8} style={[s.badge, { top: 8, right: 8 }]}>
                          <Icon name="x" size={16} color="#fff" />
                        </Press>
                      </View>
                      <T size={14} color={C.ink2}>{m.label}</T>
                    </PopIn>
                  ))}
                </View>
                <T size={15} color={C.ink2}>Are your teeth bright, sharp and filling the frame? If not, remove it and try again.</T>
              </View>
            )}
            {!!meta?.recon && meta.recon.fast && media.some((m) => m.kind === "video") && (
              <Card narrow={layout.narrow} style={{ gap: 14 }}>
                <T w={500} size={20}>3D view of your video</T>
                <T size={15} color={C.ink2}>We also turn the video into a model you can rotate. Detailed keeps a little more of the fine shape. You can switch later.</T>
                <BuildMethod value={method} onChange={setMethod} />
              </Card>
            )}
          </>
        );
      }}
    </Page>
  );
}

const s = StyleSheet.create({
  drop: { alignItems: "center", gap: 12, paddingVertical: 36, paddingHorizontal: 18, borderRadius: R.md, backgroundColor: C.surface, boxShadow: SHADOW.inset },
  buttons: { flexDirection: "row", flexWrap: "wrap", gap: 12, justifyContent: "center", marginTop: 6 },
  grid: { flexDirection: "row", flexWrap: "wrap", gap: 14 },
  item: { borderRadius: 20, overflow: "hidden", backgroundColor: C.dark, alignItems: "center", justifyContent: "center" },
  badge: { position: "absolute", width: 32, height: 32, borderRadius: 16, alignItems: "center", justifyContent: "center", backgroundColor: "rgba(18,17,16,0.72)" },
});
