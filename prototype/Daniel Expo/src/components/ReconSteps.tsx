/* The 3D pipeline, shown as a live checklist: one row per server stage with its own bar.
   Fed by /api/recon/<id>/status → {stages:[{key,state,done,total,message}], overall}. */
import { StyleSheet, Text, View } from "react-native";
import { C, FONT } from "../theme";
import type { ReconStage } from "../recon";

export const STAGE_LABEL: Record<string, string> = {
  extract: "Picking the sharpest frames",
  preview: "Assembling the point cloud",
  detect: "Checking frames for possible findings",
  poses: "Working out where each frame was taken",
  mask: "Masking the mouth region",
  geometry: "Estimating dense scene geometry",
  train: "Building the 3D model (gaussian splats)",
  mesh: "Converting it into a solid 3D mesh",
  surface: "Building the 3D surface",
  lift: "Placing the boxes in 3D",
};

export function ReconSteps({ stages, overall }: { stages: ReconStage[]; overall?: number }) {
  const pct = Math.max(0, Math.min(100, Math.round(overall || 0)));
  return (
    <View>
      {typeof overall === 'number' && <View style={st.ovRow} accessibilityRole="progressbar" accessibilityLabel="Overall build progress" accessibilityValue={{ min: 0, max: 100, now: pct }}>
        <Text style={st.ovPct}>{pct}%</Text>
        <View style={st.ovTrack}>
          <View style={[st.ovFill, { width: `${pct}%` }]} />
        </View>
      </View>}
      {stages.map((sg) => {
        const frac = sg.total ? Math.max(0, Math.min(1, (sg.done || 0) / sg.total)) : null;
        const running = sg.state === "running";
        const dim = sg.state === "pending" || sg.state === "skipped";
        return (
          <View key={sg.key} style={st.row}>
            <View style={[st.dot,
              sg.state === "done" && st.dotDone, sg.state === "failed" && st.dotFail,
              running && st.dotRun, sg.state === "skipped" && st.dotSkip]}>
              {sg.state === "done" && <Text style={st.dotTick}>✓</Text>}
              {sg.state === "failed" && <Text style={st.dotCross}>✕</Text>}
              {sg.state === "skipped" && <Text style={st.dotSkipMark}>–</Text>}
            </View>
            <View style={{ flex: 1 }}>
              <View style={st.nameRow}>
                <Text style={[st.name, dim && st.nameDim]}>
                  {STAGE_LABEL[sg.key] || sg.key}
                </Text>
                <Text style={st.pc}>
                  {sg.state === "skipped" ? "skipped"
                    : running && frac != null ? `${Math.round(frac * 100)}%` : ""}
                </Text>
              </View>
              {!!(running && sg.message) && <Text style={st.msg}>{sg.message}</Text>}
              {running && (
                <View style={st.track}>
                  {frac != null
                    ? <View style={[st.fill, { width: `${Math.round(frac * 100)}%`}]} />
                    : <View style={[st.fill, st.fillIndeterminate]} />}
                </View>
              )}
            </View>
          </View>
        );
      })}
    </View>
  );
}

const st = StyleSheet.create({
  ovRow: { flexDirection: "row", alignItems: "center", gap: 12, marginBottom: 14 },
  ovPct: { fontSize: 20, fontWeight: "700", color: C.check, width: 52, fontFamily: FONT[600] },
  ovTrack: { flex: 1, height: 10, borderRadius: 99, backgroundColor: C.surface2, overflow: "hidden" },
  ovFill: { height: "100%", borderRadius: 99, backgroundColor: C.check },
  row: { flexDirection: "row", gap: 10, alignItems: "flex-start", paddingVertical: 7 },
  dot: {
    width: 20, height: 20, borderRadius: 99, borderWidth: 2, borderColor: C.surface2,
    alignItems: "center", justifyContent: "center", marginTop: 1,
  },
  dotDone: { borderColor: C.normal, backgroundColor: C.normal },
  dotTick: { color: "#fff", fontSize: 11, fontWeight: "800" },
  dotFail: { borderColor: C.u4, backgroundColor: C.u4 },
  dotCross: { color: "#fff", fontSize: 10, fontWeight: "800" },
  dotRun: { borderColor: C.check },
  dotSkip: { borderStyle: "dashed", borderColor: C.surface2 },
  dotSkipMark: { color: C.ink3, fontSize: 10 },
  nameRow: { flexDirection: "row", justifyContent: "space-between", gap: 8 },
  name: { fontSize: 14, color: C.ink, fontWeight: "600", flexShrink: 1, fontFamily: FONT[500] },
  nameDim: { color: C.ink3, fontWeight: "400" },
  pc: { fontSize: 13, color: C.ink2, width: 56, textAlign: "right" },
  msg: { fontSize: 12.5, color: C.ink3, marginTop: 1 },
  track: { height: 6, borderRadius: 99, backgroundColor: C.surface2, overflow: "hidden", marginTop: 6 },
  fill: { height: "100%", borderRadius: 99, backgroundColor: C.check },
  fillIndeterminate: { width: "35%" },
});
