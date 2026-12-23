/* Small values that outlive the app: the sign-in session and the server address.
   The phone's encrypted store on native, localStorage on the web. */
import * as SecureStore from "expo-secure-store";
import { Platform } from "react-native";

export async function load(key: string): Promise<string | null> {
  try {
    return Platform.OS === "web" ? window.localStorage.getItem(key) : await SecureStore.getItemAsync(key);
  } catch {
    return null; // storage blocked (private browsing): the app still works, it just forgets
  }
}

export async function store(key: string, value: string | null): Promise<void> {
  try {
    if (Platform.OS === "web") {
      if (value === null) window.localStorage.removeItem(key);
      else window.localStorage.setItem(key, value);
    } else if (value === null) await SecureStore.deleteItemAsync(key);
    else await SecureStore.setItemAsync(key, value);
  } catch { /* see load() */ }
}
