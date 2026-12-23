import { useRouter } from "expo-router";
import { Empty } from "../components/forms";
import { Page } from "../components/Shell";
import { Btn } from "../components/ui";

export default function NotFound() {
  const router = useRouter();
  return (
    <Page title="Page not found" width={640} hideTitle>
      {() => <Empty icon="search" title="There's no page here" text="The link may be old or mistyped." action={<Btn label="Go to Home" icon="house" onPress={() => router.replace("/")} />} />}
    </Page>
  );
}
