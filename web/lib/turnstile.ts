"use client";

// Cloudflare Turnstile: proof that a question came from a person, checked by
// the API before it spends anything. Invisible unless Cloudflare has doubts.

import { useCallback, useEffect, useRef, useState } from "react";

const SITE_KEY = process.env.NEXT_PUBLIC_TURNSTILE_SITE_KEY;
const SCRIPT = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";

type Turnstile = {
  render: (el: HTMLElement, options: Record<string, unknown>) => string;
  reset: (id: string) => void;
  remove: (id: string) => void;
};
declare global {
  interface Window {
    turnstile?: Turnstile;
  }
}

let loading: Promise<void> | null = null;
function load(): Promise<void> {
  loading ??= new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = SCRIPT;
    script.async = true;
    script.onload = () => resolve();
    script.onerror = () => reject();
    document.head.append(script);
  });
  return loading;
}

/** `needed` is false when the API asks for no check or no site key was built in. */
export function useTurnstile(required: boolean) {
  // A callback ref, not useRef: the page moves its question box between layouts
  // (the empty page, then the bar under a conversation), and the widget must be
  // drawn again into whichever box is mounted. With a plain ref the effect never
  // re-ran, the new box stayed empty, and no follow-up question got a token.
  const [box, setBox] = useState<HTMLDivElement | null>(null);
  const widget = useRef<string | null>(null);
  const [token, setToken] = useState<string | null>(null);
  const needed = required && Boolean(SITE_KEY);

  useEffect(() => {
    if (!needed) return;
    let cancelled = false;
    load()
      .then(() => {
        if (cancelled || !box || !window.turnstile) return;
        widget.current = window.turnstile.render(box, {
          sitekey: SITE_KEY,
          appearance: "interaction-only",
          callback: (t: string) => setToken(t),
          "expired-callback": () => setToken(null),
          "error-callback": () => setToken(null),
        });
      })
      .catch(() => setToken(null));
    return () => {
      cancelled = true;
      if (widget.current) window.turnstile?.remove(widget.current);
      widget.current = null;
      setToken(null);
    };
  }, [needed, box]);

  // A token is good for one question.
  const reset = useCallback(() => {
    setToken(null);
    if (widget.current) window.turnstile?.reset(widget.current);
  }, []);

  return { box: setBox, token, reset, needed };
}
