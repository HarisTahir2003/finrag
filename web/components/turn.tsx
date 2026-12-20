"use client";

import { useMemo, useState, type CSSProperties, type ReactNode } from "react";
import { Markdown } from "@/components/markdown";
import { modelName, type Answer, type Step } from "@/lib/api";
import {
  findFigures,
  isCited,
  keyForAnswerFigure,
  keyForInput,
  keyForPassageNumber,
  tieFigures,
  type Figure,
  type Tie,
  type TiedFigure,
} from "@/lib/tie";

export type TurnState = { id: number; question: string; steps: Step[]; answer?: Answer; error?: string };

/** One question, its answer with each cited figure ticked, and the evidence beside it. */
export function Turn({ turn }: { turn: TurnState }) {
  const { id, question, steps, answer, error } = turn;
  // The figure the reader is pointing at; its evidence lights up in the margin.
  const [active, setActive] = useState<string | null>(null);
  const tied = useMemo(
    () => (answer ? tieFigures(answer.answer, answer.sources, answer.calculations) : []),
    [answer],
  );
  const tieByKey = new Map(tied.map((t) => [t.key, t.tie]));

  const renderTie = (key: string, tick: number, children: ReactNode) => {
    const tie = tieByKey.get(key)!;
    return (
      <a
        href={anchor(id, tie)}
        className="tied-figure"
        onMouseEnter={() => setActive(key)}
        onMouseLeave={() => setActive(null)}
        onFocus={() => setActive(key)}
        onBlur={() => setActive(null)}
      >
        {children}
        <TickMark index={tick} />
        <sup className="font-semibold text-pencil">
          <span className="sr-only">, evidence </span>
          {key}
        </sup>
      </a>
    );
  };

  return (
    <article className="border-t border-rule pt-8 first:border-t-0 first:pt-0">
      <h2 className="max-w-[65ch] text-xl leading-snug font-semibold tracking-tight">{question}</h2>
      <div className="mt-4 grid gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,26rem)]">
        <div>
          {!answer && !error && <Steps steps={steps} working />}
          {error && (
            <p role="alert" className="text-pencil">
              {error}
            </p>
          )}
          {answer && (
            <>
              <Markdown
                className="answer figures max-w-[65ch]"
                text={answer.answer}
                keyFor={(f) => (isCited(f) ? keyForAnswerFigure(f, tied) : undefined)}
                renderTie={renderTie}
              />
              <p className="mt-5 text-sm text-slate">{provenance(answer)}</p>
              {steps.length > 0 && (
                <details className="mt-2 text-sm">
                  <summary className="cursor-pointer text-slate hover:text-graphite">
                    Show the {steps.length} {steps.length === 1 ? "step" : "steps"} taken
                  </summary>
                  <Steps steps={steps} />
                </details>
              )}
            </>
          )}
        </div>
        {answer && (answer.sources.length > 0 || answer.calculations.length > 0) && (
          <Evidence id={id} answer={answer} tied={tied} active={active} />
        )}
      </div>
    </article>
  );
}

function Steps({ steps, working }: { steps: Step[]; working?: boolean }) {
  return (
    <ol aria-live={working ? "polite" : undefined} className="mt-2 space-y-1.5 border-l-2 border-rule pl-3 text-slate">
      {steps.map((s, i) => (
        <li key={i}>
          <Markdown inline text={s.text} />
        </li>
      ))}
      {working && (
        <li className="flex items-center gap-2">
          <span aria-hidden className="inline-block size-1.5 rounded-full bg-slate motion-safe:animate-pulse" />
          {steps.length ? "Working…" : "Deciding where to look…"}
        </li>
      )}
    </ol>
  );
}

function Evidence({ id, answer, tied, active }: { id: number; answer: Answer; tied: TiedFigure[]; active: string | null }) {
  const keysAt = (tie: Tie) => [...new Set(tied.filter((t) => sameTie(t.tie, tie)).map((t) => t.key))];
  return (
    <aside aria-label="Evidence" className="workpaper self-start rounded-md p-4">
      <h3 className="font-semibold">Where the figures come from</h3>
      {tied.length === 0 && (
        <p className="mt-1 text-sm text-slate">
          No figure in this answer matches a passage or a calculation, so none is ticked.
        </p>
      )}
      {answer.sources.map((source, s) => {
        const passages = source.passages.map((text, p) => ({ text, p, keys: keysAt({ kind: "filing", source: s, passage: p }) }));
        const cited = passages.filter((x) => x.keys.length);
        const rest = passages.filter((x) => !x.keys.length);
        const show = (x: (typeof passages)[number]) => (
          <Passage
            key={x.p}
            id={`p${id}-${s}-${x.p}`}
            text={x.text}
            keys={x.keys}
            active={active}
            keyFor={(n) => keyForPassageNumber(n, s, x.p, tied)}
          />
        );
        return (
          <section key={s} className="mt-4">
            <h4 className="font-semibold">{source.filing}</h4>
            <p className="text-sm text-slate">Searched for “{source.query}”</p>
            {cited.map(show)}
            {rest.length > 0 && (
              <details className="mt-2">
                <summary className="cursor-pointer text-sm text-slate hover:text-graphite">
                  {rest.length} {cited.length ? "other " : ""}
                  {rest.length === 1 ? "passage" : "passages"} retrieved
                </summary>
                {rest.map(show)}
              </details>
            )}
          </section>
        );
      })}
      {answer.calculations.length > 0 && (
        <section className="mt-4">
          <h4 className="font-semibold">Calculations</h4>
          <ul className="figures mt-1 space-y-1">
            {answer.calculations.map((c, i) => {
              const keys = keysAt({ kind: "calc", calculation: i });
              return (
                <li
                  key={i}
                  id={`c${id}-${i}`}
                  className="passage border-l-2 border-rule pl-3 data-[active=true]:bg-pencil-wash"
                  data-active={keys.includes(active ?? "")}
                >
                  <Inputs text={c.expression} keyFor={(f) => keyForInput(f, i, tied)} active={active} /> ={" "}
                  <strong>{c.result}</strong>
                  {keys.length > 0 && <span className="ml-2 font-semibold text-pencil">{keys.join(", ")}</span>}
                </li>
              );
            })}
          </ul>
        </section>
      )}
    </aside>
  );
}

/**
 * A retrieved passage. One the answer cites opens on the stretch around its
 * cited figures: a chunk is up to 3,000 characters of flattened table, and the
 * reader came for one number in it.
 */
function Passage(props: {
  id: string;
  text: string;
  keys: string[];
  active: string | null;
  keyFor: (n: Figure) => string | undefined;
}) {
  const { id, text, keys, active, keyFor } = props;
  const [whole, setWhole] = useState(false);
  const part = excerpt(text, findFigures(text).filter((n) => keyFor(n)));
  return (
    <div id={id} className="passage mt-3 border-l-2 border-rule pl-3">
      {keys.length > 0 && (
        <p className="text-sm font-semibold text-pencil">
          <span className="sr-only">Evidence </span>
          {keys.join(", ")}
        </p>
      )}
      <Markdown
        className="filing overflow-x-auto"
        text={whole ? text : part}
        keyFor={keyFor}
        renderTie={(key, _tick, children) => (
          <mark className="tied" data-active={active === key}>
            {children}
          </mark>
        )}
      />
      {part !== text && (
        <button type="button" onClick={() => setWhole(!whole)} className="mt-1 text-sm text-slate underline underline-offset-2 hover:text-graphite">
          {whole ? "Show less" : "Show the whole passage"}
        </button>
      )}
    </div>
  );
}

/** A calculation's expression, each input read from a filing marked with its key. */
function Inputs({ text, keyFor, active }: { text: string; keyFor: (f: Figure) => string | undefined; active: string | null }) {
  const parts: ReactNode[] = [];
  let at = 0;
  for (const f of findFigures(text)) {
    const key = keyFor(f);
    if (!key) continue;
    parts.push(
      text.slice(at, f.index),
      <mark key={f.index} className="tied" data-active={active === key}>
        {f.text}
        <sup className="ml-0.5 font-semibold text-pencil">{key}</sup>
      </mark>,
    );
    at = f.index + f.text.length;
  }
  parts.push(text.slice(at));
  return <>{parts}</>;
}

/** The stretch of `text` from a little before the first hit to a little after the last. */
function excerpt(text: string, hits: Figure[], pad = 260): string {
  if (!hits.length) return text;
  let start = Math.max(0, Math.min(...hits.map((h) => h.index)) - pad);
  let end = Math.min(text.length, Math.max(...hits.map((h) => h.index + h.text.length)) + pad);
  if (start > 0) start = text.indexOf(" ", start) + 1;
  if (end < text.length) end = Math.max(text.lastIndexOf(" ", end), start);
  if (start === 0 && end === text.length) return text;
  return `${start > 0 ? "… " : ""}${text.slice(start, end)}${end < text.length ? " …" : ""}`;
}

/** The red-pencil tick, drawn in as the answer lands. */
function TickMark({ index }: { index: number }) {
  return (
    <svg
      aria-hidden
      viewBox="0 0 12 10"
      className="tick tick-draw ml-0.5 inline-block h-[0.7em] w-[0.85em]"
      style={{ "--tick-index": index } as CSSProperties}
    >
      <path d="M1 5.5 4.2 8.5 11 1" fill="none" stroke="var(--pencil)" strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function sameTie(a: Tie, b: Tie): boolean {
  return a.kind === "filing" && b.kind === "filing"
    ? a.source === b.source && a.passage === b.passage
    : a.kind === "calc" && b.kind === "calc" && a.calculation === b.calculation;
}

function anchor(id: number, tie: Tie): string {
  return tie.kind === "filing" ? `#p${id}-${tie.source}-${tie.passage}` : `#c${id}-${tie.calculation}`;
}

function provenance(a: Answer): string {
  const by = `Answered by ${modelName(a.model)}${a.fallback ? ", the free fallback model," : ""}`;
  const credit = a.budget_left === null ? "" : ` $${a.budget_left.toFixed(2)} of demo credit left.`;
  return `${by} in ${a.elapsed_seconds.toFixed(1)} s.${credit}`;
}
