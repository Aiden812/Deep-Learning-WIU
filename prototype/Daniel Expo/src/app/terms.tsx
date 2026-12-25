/* The Terms of Service accepted at sign-up. If a change here affects what is collected or why, change
   CONSENT_VERSION in components/Consent.tsx and accounts.py too. */
import { useRouter } from "expo-router";
import { View } from "react-native";
import { CONSENT_VERSION, PHOTO_NOTICE } from "../components/Consent";
import { Page } from "../components/Shell";
import { Card, T } from "../components/ui";
import { C } from "../theme";

const TERMS: [string, string][] = [
  ["Your photos", `${PHOTO_NOTICE} By accepting these terms, you agree to this for every screening you do.`],
  ["Saving is up to you", "Results are saved only if you turn on Save my results, or save one yourself. A saved result keeps the photos and videos you added for it, and its 3D views, until you delete it. You can change this at any time in Account, under Your permissions."],
  ["Not a diagnosis", "SmileCheck is a screening aid and can be wrong. It doesn't replace a dentist. In an emergency, call 995."],
  ["Other people's teeth", "Only add photos of someone else if they have agreed to it."],
  ["Changing your mind", "You can stop photo checks, or delete your results or account, at any time in Account. Without photo checks you can't do a screening, but you can still use the rest of the app."],
  ["If these terms change", "If we change what we collect or why, we'll ask you to accept the new terms before your next screening."],
];

export default function Terms() {
  const router = useRouter();
  return (
    <Page title="Terms of Service" width={760} back={() => (router.canGoBack() ? router.back() : router.replace("/"))}>
      {(layout) => (
        <>
          <Card narrow={layout.narrow} style={{ gap: 22 }}>
            {TERMS.map(([title, text]) => <View key={title} style={{ gap: 2 }}><T w={600}>{title}</T><T color={C.ink2}>{text}</T></View>)}
            <T w={500} size={14} accessibilityRole="link" onPress={() => router.push("/privacy")} style={{ textDecorationLine: "underline" }}>How we use your data (PDPA)</T>
          </Card>
          <T size={14} color={C.ink3}>Version {CONSENT_VERSION}. IT2226 student prototype.</T>
        </>
      )}
    </Page>
  );
}
