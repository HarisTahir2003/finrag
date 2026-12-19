// The finrag HTTP API, as the browser sees it. The site is static; every
// request goes straight to the API (Cloud Run in production).

import type { Calculation, Source } from "./tie";

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "");

export type Meta = {
  coverage: Record<string, number[]>;
  examples: string[];
  backend: string | null;
  model: string | null;
  fallback: boolean;
  budget_left: number | null;
  turnstile: boolean;
};

export type Answer = {
  answer: string;
  sources: Source[];
  calculations: Calculation[];
  backend: string;
  model: string;
  fallback: boolean;
  budget_left: number | null;
  elapsed_seconds: number;
};

export type Step = { text: string; tool: string | null };
export type Turn = { question: string; answer: string };

export type Passage = { text: string; ticker: string; fiscal_year: number };
export type SearchResult = { passages: Passage[]; count: number; elapsed_seconds: number };

/** An error the API phrased for a person; shown as-is. */
export class ApiError extends Error {}

export function errorText(e: unknown): string {
  return e instanceof ApiError ? e.message : "Something went wrong on this page. Reload it and try again.";
}

async function detail(response: Response): Promise<string> {
  try {
    const body = await response.json();
    if (typeof body.detail === "string") return body.detail;
  } catch {
    // fall through
  }
  return `The server answered ${response.status}. Try again in a moment.`;
}

async function call(path: string, init?: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, init);
  } catch {
    throw new ApiError("Could not reach the server. Check your connection and try again.");
  }
  if (!response.ok) throw new ApiError(await detail(response));
  return response;
}

export async function getMeta(): Promise<Meta> {
  return (await call("/meta")).json();
}

export async function search(query: string, ticker: string, fiscalYear: number): Promise<SearchResult> {
  const response = await call("/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, ticker, fiscal_year: fiscalYear }),
  });
  return response.json();
}

/**
 * Ask a question and follow the run as it happens. Steps arrive as the agent
 * takes them; the promise resolves with the final answer.
 */
export async function ask(
  question: string,
  history: Turn[],
  turnstileToken: string | null,
  onStep: (step: Step) => void,
): Promise<Answer> {
  const response = await call("/ask/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, history, turnstile_token: turnstileToken }),
  });
  const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    // Server-sent events are separated by a blank line.
    let end: number;
    while ((end = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      const event = /^event: (.*)$/m.exec(block)?.[1];
      const data = /^data: (.*)$/m.exec(block)?.[1];
      if (!event || data === undefined) continue;
      const payload = JSON.parse(data);
      if (event === "step") onStep(payload);
      else if (event === "answer") return payload;
      else if (event === "error") throw new ApiError(payload.detail);
    }
  }
  throw new ApiError("The answer stopped before it finished. Ask again.");
}

/** "gemini-2.5-flash" -> "Gemini 2.5 Flash"; "openai/gpt-oss-120b" -> "GPT-OSS 120B". */
export function modelName(model: string | null): string {
  if (!model) return "no model";
  const known: Record<string, string> = {
    "gemini-2.5-flash": "Gemini 2.5 Flash",
    "openai/gpt-oss-120b": "GPT-OSS 120B",
  };
  return known[model] ?? model;
}
