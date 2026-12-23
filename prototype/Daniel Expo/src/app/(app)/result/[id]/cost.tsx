/* Step 6: what a visit may cost after CHAS and MediSave. */
import { useState } from "react";
import { View } from "react-native";
import { errorText } from "../../../../api";
import { CostEstimate, CostQuestions, costReady } from "../../../../components/costs";
import { Message } from "../../../../components/forms";
import { ResultPage } from "../../../../components/ResultPage";
import { Card, T } from "../../../../components/ui";
import { useAuth, type Prefs } from "../../../../state/auth";
import { useServer } from "../../../../state/server";
import { C } from "../../../../theme";

export default function CostStep() {
  const { user, update } = useAuth();
  const { meta } = useServer();
  const [prefs, setPrefs] = useState<Prefs>(user?.prefs ?? {});
  const [error, setError] = useState<string | null>(null);
  const change = (p: Prefs) => {
    setPrefs((cur) => ({ ...cur, ...p }));
    setError(null);
    update({ prefs: p }).catch((e) => setError(errorText(e)));
  };
  return (
    <ResultPage step={6} title="What it may cost" intro="Answer three short questions for prices after subsidies.">
      {(result, layout) => (meta?.features && !meta.features.cost
        ? <Message>Cost estimates aren't available on this server. You can carry on to find a clinic.</Message>
        : (
          <View style={{ flexDirection: layout.wide ? "row" : "column", gap: layout.narrow ? 20 : 32, alignItems: layout.wide ? "flex-start" : "stretch" }}>
            <Card narrow={layout.narrow} style={[{ gap: 20 }, layout.wide && { flex: 1 }]}>
              <CostQuestions prefs={prefs} onChange={change} />
              {error ? <Message tone="error">Your answers weren't saved for next time. {error}</Message>
                : <T size={14} color={C.ink3}>We remember your answers. You can change them in Account.</T>}
            </Card>
            <View style={layout.wide && { flex: 1.3, minWidth: 0 }}>
              {costReady(prefs) ? <CostEstimate condition={result.key} prefs={prefs} layout={layout} />
                : <T color={C.ink2}>Your estimate shows here once you've answered.</T>}
            </View>
          </View>
        ))}
    </ResultPage>
  );
}
