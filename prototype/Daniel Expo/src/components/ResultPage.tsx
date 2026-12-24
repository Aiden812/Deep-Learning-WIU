/* The frame of steps 4 to 7. The same pages show a new result, a saved one and a sample. */
import { useLocalSearchParams, useRouter, type Href } from "expo-router";
import type { ReactNode } from "react";
import type { Result } from "../screening";
import { useScreenings, useResult, type ResultState } from "../state/screenings";
import { useChat } from "../state/chat";
import { useServer } from "../state/server";
import { Empty, Loading, Message } from "./forms";
import { BackNext, Page, Steps } from "./Shell";
import { Btn, type Layout } from "./ui";

export function ResultPage({ step, title, intro, children }: {
  step: 4 | 5 | 6 | 7; title: string | ((r: Result) => string); intro?: string;
  children: (result: Result, layout: Layout, state: ResultState, id: string) => ReactNode;
}) {
  const chat = useChat();
  const router = useRouter();
  const id = String(useLocalSearchParams().id);
  const state = useResult(id);
  const { reload, saved } = useScreenings();
  const { meta } = useServer();
  const { result, guided, error } = state;

  const at = (n: number): Href => (`/result/${id}${["", "/meaning", "/cost", "/clinics"][n - 4]}`) as Href;
  const home = () => router.dismissTo(guided ? "/" : "/history");
  const back = step === 4 ? home : () => router.replace(at(step - 1));
  const next = step === 7 ? home : () => router.replace(at(step + 1));
  const nextLabel = { 4: "What it means", 5: "What it may cost", 6: "Get it checked", 7: "Finish" }[step];

  const ask = meta?.features?.ask && result
    ? <Btn label="Ask AI about this result" icon="sparkles" variant="soft" onPress={() => chat?.({ condition: result.key, id })} /> : undefined;
  return (
    <Page title={result ? (typeof title === "string" ? title : title(result)) : "Your result"} intro={result ? intro : undefined} action={ask}
      steps={<Steps current={step} resultId={result ? id : undefined} guided={guided} />}
      footer={result && <BackNext back={back} backLabel={step === 4 ? (guided ? "Home" : "History") : "Back"} next={next} nextLabel={nextLabel} nextIcon={step === 7 ? "check" : "arrow-right"} />}>
      {(layout) => (result ? children(result, layout, state, id)
        : error ? (saved
          ? <Empty icon="search" title="We can't find this result" text={error} action={<Btn label="Go to History" icon="history" onPress={() => router.dismissTo("/history")} />} />
          : <Message tone="error" action={<Btn label="Try again" icon="refresh" variant="soft" size="sm" onPress={reload} />}>{error}</Message>)
          : <Loading label="Opening your result…" />)}
    </Page>
  );
}
