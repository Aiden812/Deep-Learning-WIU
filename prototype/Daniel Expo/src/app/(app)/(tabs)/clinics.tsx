import { ClinicFinder } from "../../../components/Clinics";
import { Page } from "../../../components/Shell";

export default function ClinicsTab() {
  return (
    <Page tabs title="Clinics" intro="Find somewhere for a check-up near you.">
      {(layout) => <ClinicFinder layout={layout} conditionKey="normal" />}
    </Page>
  );
}
