"use client";

import { useEffect, useState } from "react";
import { errorText, getMeta, type Meta } from "./api";

/**
 * What the API can do right now. Also the page's first request, so a server
 * that scaled to zero starts waking the moment the page opens, not when
 * someone presses Ask.
 */
export function useMeta() {
  const [state, setState] = useState<{ meta?: Meta; error?: string; slow?: boolean }>({});
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let live = true;
    // Past two seconds it is a cold start, and worth saying so.
    const timer = setTimeout(() => live && setState((s) => ({ ...s, slow: true })), 2000);
    getMeta()
      .then(
        (meta) => live && setState({ meta }),
        (e) => live && setState({ error: errorText(e) }),
      )
      .finally(() => clearTimeout(timer));
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [attempt]);

  const retry = () => {
    setState({});
    setAttempt((a) => a + 1);
  };
  return { ...state, retry };
}
