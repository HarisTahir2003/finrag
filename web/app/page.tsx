"use client";

import { useRef, useState, type FormEvent } from "react";
import { ServerStatus } from "@/components/server-status";
import { Turn, type TurnState } from "@/components/turn";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { ask, errorText, modelName, type Meta } from "@/lib/api";
import { useMeta } from "@/lib/use-meta";
import { useTurnstile } from "@/lib/turnstile";

// The API's caps: six earlier turns, each answer up to 6,000 characters.
const HISTORY_TURNS = 6;
const HISTORY_ANSWER_CHARS = 6000;

export default function AskPage() {
  const { meta, error, slow, retry } = useMeta();
  const turnstile = useTurnstile(Boolean(meta?.turnstile));
  const [turns, setTurns] = useState<TurnState[]>([]);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const nextId = useRef(0);

  const canAsk = Boolean(meta?.model) && !busy && (!turnstile.needed || Boolean(turnstile.token));

  async function submit(text: string) {
    const q = text.trim();
    if (!q || !canAsk) return;
    const id = nextId.current++;
    // Only answered turns: a failed one would teach the model nothing but the failure.
    const history = turns
      .filter((t) => t.answer)
      .slice(-HISTORY_TURNS)
      .map((t) => ({ question: t.question, answer: t.answer!.answer.slice(0, HISTORY_ANSWER_CHARS) }));
    const patch = (change: (t: TurnState) => Partial<TurnState>) =>
      setTurns((all) => all.map((t) => (t.id === id ? { ...t, ...change(t) } : t)));

    setTurns((all) => [...all, { id, question: q, steps: [] }]);
    setQuestion("");
    setBusy(true);
    try {
      const answer = await ask(q, history, turnstile.token, (step) => patch((t) => ({ steps: [...t.steps, step] })));
      patch(() => ({ answer }));
    } catch (e) {
      patch(() => ({ error: errorText(e) }));
    } finally {
      setBusy(false);
      if (turnstile.needed) turnstile.reset();
    }
  }

  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    submit(question);
  };

  return (
    <>
      <section className="max-w-[65ch]">
        <h1 className="text-3xl leading-tight font-semibold tracking-tight">
          Questions about 10-K filings, answered with the evidence
        </h1>
        <p className="mt-3 text-lg">
          finrag reads the annual reports companies file with the SEC. Each figure it found in a filing or worked out
          with its calculator gets a red pencil tick
          <svg aria-hidden viewBox="0 0 12 10" className="mx-1 inline-block h-[0.7em] w-[0.85em]">
            <path d="M1 5.5 4.2 8.5 11 1" fill="none" stroke="var(--pencil)" strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          and a letter. Point at a ticked figure to see where it came from.
        </p>
        <div className="mt-4">{meta ? <Coverage meta={meta} /> : <ServerStatus error={error} slow={slow} retry={retry} />}</div>
      </section>

      <div className="mt-8 space-y-8">
        {turns.map((t) => (
          <Turn key={t.id} turn={t} />
        ))}
      </div>

      <section aria-label="Ask a question" className={turns.length ? "mt-8 border-t border-rule pt-6" : "mt-8"}>
        <form onSubmit={onSubmit} className="flex max-w-3xl gap-2">
          <label htmlFor="question" className="sr-only">
            Question
          </label>
          <Input
            id="question"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            maxLength={1000}
            autoComplete="off"
            placeholder={turns.length ? "Ask a follow-up" : "What was Apple's current ratio in fiscal 2024?"}
            className="h-11 bg-paper text-base"
          />
          <Button type="submit" disabled={!canAsk || !question.trim()} className="h-11 px-5 text-base">
            {busy ? "Answering…" : "Ask"}
          </Button>
        </form>
        <div ref={turnstile.box} className="mt-2" />
        {turnstile.needed && !turnstile.token && meta && (
          <p className="mt-2 text-sm text-slate">Checking that you’re a person…</p>
        )}
        {meta && turns.length === 0 && meta.examples.length > 0 && (
          <div className="mt-5">
            <p className="text-sm text-slate">Or try one of these:</p>
            <ul className="mt-2 flex flex-wrap gap-2">
              {meta.examples.map((ex) => (
                <li key={ex}>
                  <Button variant="outline" disabled={!canAsk} onClick={() => submit(ex)} className="h-auto py-1.5 text-left whitespace-normal">
                    {ex}
                  </Button>
                </li>
              ))}
            </ul>
          </div>
        )}
        {turns.length > 0 && !busy && (
          <Button variant="ghost" onClick={() => setTurns([])} className="mt-3 -ml-2.5 text-slate">
            Start a new conversation
          </Button>
        )}
      </section>
    </>
  );
}

function Coverage({ meta }: { meta: Meta }) {
  const tickers = Object.keys(meta.coverage).sort();
  const years = Object.values(meta.coverage).flat();
  const span = years.length ? `fiscal years ${Math.min(...years)} to ${Math.max(...years)}` : "no fiscal years yet";
  return (
    <p className="text-slate">
      It has read {tickers.length} companies’ 10-Ks, {span}: {tickers.join(", ")}.{" "}
      {meta.model
        ? meta.fallback
          ? `The main model is unavailable, so answers come from ${modelName(meta.model)}, the free fallback.`
          : `Answers come from ${modelName(meta.model)}.`
        : "No model is available to answer right now; Search still works."}
    </p>
  );
}
