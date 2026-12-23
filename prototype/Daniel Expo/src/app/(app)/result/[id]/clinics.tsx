/* Step 7: where to go, and what helps at home. */
import { ClinicFinder, HomeCare } from "../../../../components/Clinics";
import { ResultPage } from "../../../../components/ResultPage";
import { CONDITIONS } from "../../../../data";

export default function ClinicsStep() {
  return (
    <ResultPage step={7} title={(r) => (r.key === "normal" ? "Keep up your check-ups" : "Get it checked")}>
      {(result, layout) => (
        <>
          <ClinicFinder layout={layout} conditionKey={result.key} />
          <HomeCare layout={layout} conditionKey={result.key} />
        </>
      )}
    </ResultPage>
  );
}
