import { useRouter } from "expo-router";
import { View } from "react-native";
import { Page } from "../components/Shell";
import { Card, T } from "../components/ui";
import { Icon, type IconName } from "../icons";
import { C } from "../theme";

const DATA: [IconName, string, string][] = [
  ["history", "What we save", "Only if you choose to save your results: the date, the result, the photos and videos you added for it, and its 3D views. We also keep a record of what you agreed to and when. Photos are made smaller, and location data is removed from them and from MP4 and MOV videos."],
  ["trash-2", "What we don't save", "If you don't save a result, its photos are deleted from the server once the check is done. So are its videos, unless they are made into a 3D view. Chat stays in memory until you clear it, switch topics, sign out or reload. Your location is only used on your device."],
  ["shield-check", "Who can see it", "Only you can open your history in the app. Whoever runs this server can reach the files on it, and they aren't encrypted there."],
  ["box", "3D views", "If this server makes 3D views, each video you check is turned into one, and so is a guided scan if you choose to build it. The 3D views of a saved result are deleted with it. The server keeps the others, and a copy of their video, until its own clean-up removes them. Deleting your history or account doesn't remove those."],
  ["send", "Smiley's answers", "Smiley is an AI chat. If this server uses an AI service, your question and up to four previous exchanges go to it with the condition's name and our reference text. Details such as NRIC and phone numbers are taken out first. Your photos are never sent."],
  ["circle-user", "Your choices", "Photo checks are part of the terms you accept when you sign up. You can stop them, or stop saving results, at any time in Account under Your permissions. You can also download your data, delete one screening, or delete everything. Your photos aren't used to train the model."],
];

export default function Privacy() {
  const router = useRouter();
  const list = (rows: [IconName, string, string][]) => rows.map(([icon, title, text]) => (
    <View key={title} style={{ flexDirection: "row", gap: 14, alignItems: "flex-start" }}>
      <View style={{ marginTop: 3 }}><Icon name={icon} size={22} /></View>
      <View style={{ flex: 1, gap: 2 }}><T w={600}>{title}</T><T color={C.ink2}>{text}</T></View>
    </View>
  ));
  return (
    <Page title="Your data and our limits" width={760} back={() => (router.canGoBack() ? router.back() : router.replace("/"))}>
      {(layout) => (
        <>
          <Card narrow={layout.narrow} style={{ gap: 22 }}>{list(DATA)}</Card>
          <Card narrow={layout.narrow} style={{ gap: 22 }}>
            {list([
              ["scale", "It can be wrong", "The model learned from public photo datasets, not Singapore patients, so it can be wrong, especially in poor light. It can't see gum disease. It never gives a diagnosis or suggests medicine."],
              ["book-marked", "Sources", "MOH dental fee benchmarks · CHAS dental subsidies (1 Oct 2025) · Flexi-MediSave · HPB and NDCS oral health guides · Kaggle Oral Image Dataset"],
            ])}
          </Card>
          <T size={14} color={C.ink3}>IT2226 student prototype. A screening aid only.</T>
        </>
      )}
    </Page>
  );
}
