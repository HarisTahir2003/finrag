"use client";

import { useRef, useState, type FormEvent } from "react";
import { ServerStatus } from "@/components/server-status";
import { Turn, type TurnState } from "@/components/turn";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { ask, errorText, modelName, type Meta } from "@/lib/api";
import { useMeta } from "@/lib/use-meta";
import { COMPANIES } from "@/lib/companies";
import { useTurnstile } from "@/lib/turnstile";

// The API's caps: six earlier turns, each answer up to 6,000 characters.
const HISTORY_TURNS = 6;
const HISTORY_ANSWER_CHARS = 6000;

// /meta sends tickers only; the names are for people.
function Tick({ className = "mx-1 inline-block h-[0.7em] w-[0.85em]" }: { className?: string }) {
  return (
    <svg aria-hidden viewBox="0 0 12 10" className={className}>
      <path d="M1 5.5 4.2 8.5 11 1" fill="none" stroke="var(--pencil)" strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export default function AskPage() {
  const { meta, error, slow, retry } = useMeta();
  const turnstile = useTurnstile(Boolean(meta?.turnstile));
  const [turns, setTurns] = useState<TurnState[]>([]);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const nextId = useRef(0);
  const input = useRef<HTMLInputElement>(null);

  const canAsk = Boolean(meta?.model) && !busy && (!turnstile.needed || Boolean(turnstile.token));
  const started = turns.length > 0;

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

  const composer = (
    <>
      <form onSubmit={onSubmit} className="flex gap-2">
        <label htmlFor="question" className="sr-only">
          Question
        </label>
        <Input
          ref={input}
          id="question"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          maxLength={1000}
          autoComplete="off"
          placeholder={started ? "Ask a follow-up" : "What was Apple's current ratio in fiscal 2024?"}
          className="h-12 bg-white px-3.5 text-base md:text-base"
        />
        <Button type="submit" disabled={!canAsk || !question.trim()} className="h-12 px-6 text-base">
          {busy ? "Answering…" : "Ask"}
        </Button>
      </form>
      {/* Turnstile draws here only when it needs a click; otherwise it stays invisible. */}
      <div ref={turnstile.box} />
      {turnstile.needed && !turnstile.token && meta && (
        <p className="mt-2 text-sm text-slate">Checking that you’re a person…</p>
      )}
    </>
  );

  if (!started) {
    return (
      <div className="grid gap-12 lg:grid-cols-[minmax(0,1fr)_23rem] lg:gap-16">
        <section aria-label="Ask a question">
          <h1 className="max-w-[20ch] text-4xl leading-[1.1] font-semibold tracking-tight text-balance sm:text-5xl">
            Ask a 10-K. See where every figure came from.
          </h1>
          <p className="mt-5 max-w-[58ch] text-lg">
            finrag reads the annual reports companies file with the SEC and answers in plain language. Each figure it
            found in a filing, or worked out with its calculator, gets a red pencil tick
            <Tick />
            and a letter. Point at a ticked figure to see the passage behind it.
          </p>

          <div className="mt-8 max-w-2xl">{composer}</div>

          {meta && meta.examples.length > 0 && (
            <div className="mt-8 max-w-2xl">
              <h2 className="text-sm font-semibold text-slate">Or try one of these</h2>
              <ul className="mt-2 border-t border-rule">
                {meta.examples.map((ex) => (
                  <li key={ex} className="border-b border-rule">
                    <button
                      type="button"
                      disabled={!canAsk}
                      onClick={() => submit(ex)}
                      className="group flex w-full items-center justify-between gap-4 rounded-sm px-2 py-3 text-left transition-colors hover:bg-ledger/70 disabled:cursor-not-allowed disabled:opacity-60"
                    >
                      <span>{ex}</span>
                      <span
                        aria-hidden
                        className="shrink-0 text-sm font-medium text-slate opacity-0 transition-opacity group-hover:opacity-100 group-focus-visible:opacity-100"
                      >
                        Ask this
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </section>

        <aside aria-label="What it has read" className="lg:pt-2">
          {meta ? <Coverage meta={meta} /> : <ServerStatus error={error} slow={slow} retry={retry} />}
        </aside>
      </div>
    );
  }

  return (
    <>
      <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1 border-b border-rule pb-4">
        <h1 className="text-xl font-semibold tracking-tight">Your questions</h1>
        {meta && <ModelLine meta={meta} />}
      </div>

      <div className="mt-8 space-y-10">
        {turns.map((t) => (
          <Turn key={t.id} turn={t} />
        ))}
      </div>

      {/* Pinned, so the next question is always at hand however long the answer runs. */}
      <section
        aria-label="Ask a follow-up"
        className="sticky bottom-0 z-20 -mx-5 mt-10 border-t border-rule bg-paper/95 px-5 pt-4 pb-4 backdrop-blur-sm"
      >
        <div className="max-w-3xl">
          {composer}
          {!busy && (
            <Button
              variant="ghost"
              onClick={() => {
                setTurns([]);
                input.current?.focus();
              }}
              className="mt-1.5 -ml-2.5 text-slate"
            >
              Start a new conversation
            </Button>
          )}
        </div>
      </section>
    </>
  );
}

function ModelLine({ meta }: { meta: Meta }) {
  if (!meta.model) return <p className="text-sm text-pencil">No model is available right now; Search still works.</p>;
  return (
    <p className="text-sm text-slate">
      {meta.fallback ? "Main model unavailable, answering with " : "Answers by "}
      <span className="font-medium text-graphite">{modelName(meta.model)}</span>
    </p>
  );
}

function Coverage({ meta }: { meta: Meta }) {
  const tickers = Object.keys(meta.coverage).sort();
  const all = Object.values(meta.coverage).flat();
  if (!all.length) return <p className="text-slate">Nothing is indexed yet.</p>;
  const first = Math.min(...all);
  const years = Array.from({ length: Math.max(...all) - first + 1 }, (_, i) => first + i);

  return (
    <div className="workpaper rounded-md p-5">
      <h2 className="font-semibold">What it has read</h2>
      <p className="mt-1 text-sm text-slate">
        Annual reports for {tickers.length} companies. A filled dot is a fiscal year on file ({first}–{years.at(-1)}).
      </p>
      <table className="figures mt-4 w-full text-sm">
        <caption className="sr-only">Fiscal years indexed for each company</caption>
        <thead>
          <tr className="border-b border-rule text-slate">
            <th scope="col" className="pb-1.5 text-left font-medium">
              Company
            </th>
            {years.map((y) => (
              <th key={y} scope="col" className="w-8 pb-1.5 text-center font-medium">
                <span aria-hidden>{String(y).slice(2)}</span>
                <span className="sr-only">{y}</span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {tickers.map((t) => (
            <tr key={t} className="border-b border-rule/60 last:border-0">
              <th scope="row" className="py-1.5 pr-2 text-left font-normal">
                <span className="font-semibold">{t}</span> <span className="text-slate">{COMPANIES[t] ?? ""}</span>
              </th>
              {years.map((y) => (
                <td key={y} className="py-1.5 text-center">
                  {meta.coverage[t].includes(y) ? (
                    <>
                      <span aria-hidden className="inline-block size-2 rounded-full bg-graphite/80" />
                      <span className="sr-only">indexed</span>
                    </>
                  ) : (
                    <>
                      <span aria-hidden className="inline-block size-2 rounded-full border border-slate/40" />
                      <span className="sr-only">not indexed</span>
                    </>
                  )}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <div className="mt-4 border-t border-rule pt-3">
        <ModelLine meta={meta} />
      </div>
    </div>
  );
}
