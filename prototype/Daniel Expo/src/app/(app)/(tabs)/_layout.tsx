import { Tabs } from "expo-router/js-tabs";
import { TabBar } from "../../../components/Shell";
import { C } from "../../../theme";

export default function TabsLayout() {
  return (
    <Tabs tabBar={() => <TabBar />} screenOptions={{ headerShown: false, sceneStyle: { backgroundColor: C.bg } }}>
      <Tabs.Screen name="index" />
      <Tabs.Screen name="history" />
      <Tabs.Screen name="clinics" />
      <Tabs.Screen name="account" />
    </Tabs>
  );
}
