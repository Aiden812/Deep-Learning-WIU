import { useRouter } from "expo-router";
import { useState } from "react";
import { Linking } from "react-native";
import { api, errorText, serverUrl } from "../../../api";
import { Confirm, Message, Row } from "../../../components/forms";
import { Page } from "../../../components/Shell";
import { Card, isWeb } from "../../../components/ui";
import { useAuth } from "../../../state/auth";
import { useScreenings } from "../../../state/screenings";

export default function YourData() {
  const router = useRouter();
  const { forget } = useAuth();
  const { saved, removeAll } = useScreenings();
  const [asking, setAsking] = useState<"history" | "account" | null>(null);
  const [note, setNote] = useState<{ tone: "good" | "error"; text: string } | null>(null);
  const n = saved?.length ?? 0;

  const download = async () => {
    setNote(null);
    try {
      const { url } = await api<{ url: string }>("POST", "/api/me/export");
      if (isWeb) window.location.assign(serverUrl(url)); // a download, so the page stays open
      else await Linking.openURL(serverUrl(url));
    } catch (e) {
      setNote({ tone: "error", text: errorText(e) });
    }
  };
  return (
    <Page title="Your saved data" width={640} back={() => (router.canGoBack() ? router.back() : router.replace("/account"))}>
      {() => (
        <>
          {note && <Message tone={note.tone}>{note.text}</Message>}
          <Card style={{ padding: 10 }}>
            <Row icon="download" title="Download my data" text="A zip file with your profile, results, photos, videos and 3D models" tail="download" onPress={download} />
          </Card>
          <Card style={{ padding: 10 }}>
            <Row icon="trash-2" danger title="Delete all history" text={n ? `${n} screening${n > 1 ? "s" : ""} and their photos and videos` : "You have no saved screenings"}
              onPress={() => (n ? setAsking("history") : setNote({ tone: "good", text: "There is nothing to delete." }))} />
            <Row icon="circle-user" danger title="Delete my account" text="Removes your account, history, photos and videos" onPress={() => setAsking("account")} />
          </Card>
          <Confirm visible={asking === "history"} title="Delete all history?" action="Delete all" onClose={() => setAsking(null)}
            text={`This deletes ${n} screening${n > 1 ? "s" : ""} and their photos, videos and 3D views from the server. It can't be undone.`}
            onConfirm={async () => { await removeAll(); setAsking(null); setNote({ tone: "good", text: "Your history was deleted." }); }} />
          <Confirm visible={asking === "account"} password title="Delete your account?" action="Delete account" onClose={() => setAsking(null)}
            text="Your account, history, photos, videos and saved 3D views will be deleted from the server. It can't be undone. 3D views of guided scans and of results you didn't save are kept separately and aren't removed."
            onConfirm={async (password) => { await api("POST", "/api/me/delete", { password }); setAsking(null); forget(); }} />
        </>
      )}
    </Page>
  );
}
