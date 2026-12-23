/* Which server the app talks to, whether it answers, and what it offers. */
import { createContext, use, useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import { api, checkHealth, defaultApiBase, normaliseBase, setBase } from "../api";
import { isWeb } from "../components/ui";
import { load, store } from "./storage";

export type ServerStatus = "checking" | "ok" | "down";
export type ClassifierChoice = null | "on" | "off";
export type Meta = { recon?: any; task?: string; metrics?: any; features?: { cost: boolean; ask: boolean } };

// Read once, before the router rewrites the address. ?demo=calculus opens a sample after sign-in;
// ?classifier=on|off overrides the server's issue-classifier setting.
const query = isWeb && typeof window !== "undefined" ? new URLSearchParams(window.location.search) : null;
let demoParam = query?.get("demo") ?? null;
export const takeDemoParam = () => { const d = demoParam; demoParam = null; return d; };

type Server = {
  ready: boolean;
  base: string;
  status: ServerStatus;
  meta: Meta | null;
  classifier: ClassifierChoice;
  setClassifier: (c: ClassifierChoice) => void;
  connect: (input: string) => string;
  recheck: () => void;
};
const Ctx = createContext<Server | null>(null);
export const useServer = () => use(Ctx)!;

const KEY = "smilecheck.server";

export function ServerProvider({ children }: { children: ReactNode }) {
  const [base, setBaseState] = useState(defaultApiBase);
  const [ready, setReady] = useState(false);
  const [status, setStatus] = useState<ServerStatus>("checking");
  const [meta, setMeta] = useState<Meta | null>(null);
  const [tries, setTries] = useState(0);
  const [classifier, setClassifier] = useState<ClassifierChoice>(() => {
    const p = query?.get("classifier");
    return p === "on" || p === "off" ? p : null;
  });

  useEffect(() => {
    load(KEY).then((saved) => {
      const b = saved ?? defaultApiBase();
      setBase(b);
      setBaseState(b);
      setReady(true);
    });
  }, []);

  useEffect(() => {
    if (!ready) return;
    let live = true;
    setStatus("checking");
    checkHealth().then(async (ok) => {
      if (!live) return;
      setStatus(ok ? "ok" : "down");
      if (!ok) return;
      const m = await api<Meta>("GET", "/api/meta").catch(() => null);
      if (live && m) setMeta(m);
    });
    return () => { live = false; };
  }, [ready, base, tries]);

  // A server that was down (or a VPN that came up late) is picked up without restarting the app.
  useEffect(() => {
    if (status !== "down") return;
    const t = setTimeout(() => setTries((n) => n + 1), 8000);
    return () => clearTimeout(t);
  }, [status, tries]);

  const connect = useCallback((input: string) => {
    const b = normaliseBase(input);
    setBase(b);
    setMeta(null);
    setBaseState(b);
    setTries((n) => n + 1);
    store(KEY, input.trim() ? b : null);
    return b;
  }, []);
  const recheck = useCallback(() => setTries((n) => n + 1), []);

  const value = useMemo(() => ({ ready, base, status, meta, classifier, setClassifier, connect, recheck }),
    [ready, base, status, meta, classifier, connect, recheck]);
  return <Ctx value={value}>{children}</Ctx>;
}
