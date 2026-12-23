/* The signed-in user. The token is kept in storage, so people stay signed in between visits. */
import { createContext, use, useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import { ApiError, api, setOnExpired, setToken } from "../api";
import { useServer } from "./server";
import { load, store } from "./storage";

export type Prefs = { residency?: "citizen" | "pr" | "foreigner"; tier?: string; age?: "under60" | "60plus" };
export type User = { email: string; name: string; prefs: Prefs; created_at: number };
type Session = { token: string; user: User };
type Reply = Session & { recovery_code?: string };

type Auth = {
  ready: boolean;
  user: User | null;
  /* Shown once, after sign-up or a password reset. The app opens when it has been acknowledged. */
  recoveryCode: string | null;
  codeSaved: () => void;
  expired: boolean;
  signUp: (name: string, email: string, password: string) => Promise<void>;
  signIn: (email: string, password: string) => Promise<void>;
  recover: (email: string, code: string, password: string) => Promise<void>;
  signOut: () => Promise<void>;
  /* Forgets the session here without telling the server (account deleted, server changed). */
  forget: () => void;
  update: (change: { name?: string; prefs?: Prefs }) => Promise<void>;
};
const Ctx = createContext<Auth | null>(null);
export const useAuth = () => use(Ctx)!;

const KEY = "smilecheck.session";

export function AuthProvider({ children }: { children: ReactNode }) {
  const server = useServer();
  const [session, setSession] = useState<Session | null>(null);
  const [ready, setReady] = useState(false);
  const [recoveryCode, setRecoveryCode] = useState<string | null>(null);
  const [expired, setExpired] = useState(false);

  const apply = useCallback((s: Session | null) => {
    setToken(s?.token ?? null);
    setSession(s);
    store(KEY, s ? JSON.stringify(s) : null);
  }, []);

  useEffect(() => {
    setOnExpired(() => { setRecoveryCode(null); setExpired(true); apply(null); });
  }, [apply]);

  // Restore the session, then refresh the profile. Being offline doesn't sign anyone out.
  useEffect(() => {
    if (!server.ready) return;
    load(KEY).then(async (raw) => {
      let s: Session | null = null;
      try { s = raw ? JSON.parse(raw) : null; } catch { /* unreadable: sign in again */ }
      if (s?.token && s.user) {
        setToken(s.token);
        setSession(s);
      }
      setReady(true);
      if (!s?.token) return;
      const { token } = s;
      try {
        const user = await api<User>("GET", "/api/me");
        setSession((cur) => (cur?.token === token ? { token, user } : cur));
      } catch { /* a 401 has already signed out through setOnExpired */ }
    });
  }, [server.ready]);

  const accept = useCallback((r: Reply) => {
    setExpired(false);
    setRecoveryCode(r.recovery_code ?? null);
    apply({ token: r.token, user: r.user });
  }, [apply]);

  const value = useMemo<Auth>(() => ({
    ready,
    user: session?.user ?? null,
    recoveryCode,
    codeSaved: () => setRecoveryCode(null),
    expired,
    signUp: async (name, email, password) => accept(await api("POST", "/api/auth/sign-up", { name, email, password })),
    signIn: async (email, password) => accept(await api("POST", "/api/auth/sign-in", { email, password })),
    recover: async (email, code, password) => accept(await api("POST", "/api/auth/recover", { email, code, password })),
    signOut: async () => {
      setExpired(false);
      const done = api("POST", "/api/auth/sign-out").catch((e) => { if (!(e instanceof ApiError)) throw e; });
      apply(null);
      await done;
    },
    forget: () => { setExpired(false); setRecoveryCode(null); apply(null); },
    update: async (change) => {
      if (!session) return;
      const user = await api<User>("PATCH", "/api/me", change);
      apply({ token: session.token, user });
    },
  }), [ready, session, recoveryCode, expired, accept, apply]);
  return <Ctx value={value}>{children}</Ctx>;
}
