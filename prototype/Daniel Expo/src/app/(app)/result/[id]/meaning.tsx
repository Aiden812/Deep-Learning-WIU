/* Step 5: what the finding means and how urgent it is. */
import { UnderstandSection } from "../../../../components/Meaning";
import { ResultPage } from "../../../../components/ResultPage";
import { CONDITIONS } from "../../../../data";

export default function MeaningStep() {
  return (
    <ResultPage step={5} title={(r) => (r.key === "normal" || r.key === "check" ? "What this means" : `About ${CONDITIONS[r.key].name.toLowerCase()}`)}>
      {(result, layout) => <UnderstandSection layout={layout} conditionKey={result.key} />}
    </ResultPage>
  );
}
