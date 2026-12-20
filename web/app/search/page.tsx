"use client";

import { useState, type FormEvent } from "react";
import { Markdown } from "@/components/markdown";
import { ServerStatus } from "@/components/server-status";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { errorText, search, type SearchResult } from "@/lib/api";
import { useMeta } from "@/lib/use-meta";
import { COMPANIES } from "@/lib/companies";

export default function SearchPage() {
  const { meta, error, slow, retry } = useMeta();
  const [ticker, setTicker] = useState("");
  const [year, setYear] = useState("");
  const [query, setQuery] = useState("");
  const [busy, setBusy] = useState(false);
  const [found, setFound] = useState<{ result: SearchResult; label: string } | null>(null);
  const [failure, setFailure] = useState<string | null>(null);

  const tickers = Object.keys(meta?.coverage ?? {}).sort();
  const years = ticker && meta ? [...meta.coverage[ticker]].sort() : [];

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    if (!ticker || !year || !query.trim()) return;
    setBusy(true);
    setFailure(null);
    try {
      setFound({ result: await search(query.trim(), ticker, Number(year)), label: `${ticker} FY${year}` });
    } catch (err) {
      setFailure(errorText(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <section className="max-w-[65ch]">
        <h1 className="text-3xl leading-tight font-semibold tracking-tight">Search a filing</h1>
        <p className="mt-3 text-lg">
          See exactly what the model would be given to read. Search runs the same retrieval as Ask, without a model:
          passages come back ranked, best match first.
        </p>
      </section>

      <div className="mt-6">
        {!meta ? (
          <ServerStatus error={error} slow={slow} retry={retry} />
        ) : (
          <form onSubmit={onSubmit} className="max-w-3xl space-y-5">
            <fieldset>
              <legend className="font-semibold">Company</legend>
              <ToggleGroup
                type="single"
                variant="outline"
                value={ticker}
                onValueChange={(v) => {
                  setTicker(v);
                  setYear("");
                }}
                className="mt-2 flex-wrap justify-start"
              >
                {tickers.map((t) => (
                  <ToggleGroupItem key={t} value={t} title={COMPANIES[t]} className="data-[state=on]:bg-graphite data-[state=on]:text-paper">
                    {t}
                  </ToggleGroupItem>
                ))}
              </ToggleGroup>
            </fieldset>
            <fieldset disabled={!ticker}>
              <legend className="font-semibold">Fiscal year</legend>
              {ticker ? (
                <ToggleGroup
                  type="single"
                  variant="outline"
                  value={year}
                  onValueChange={setYear}
                  className="figures mt-2 flex-wrap justify-start"
                >
                  {years.map((y) => (
                    <ToggleGroupItem key={y} value={String(y)} className="data-[state=on]:bg-graphite data-[state=on]:text-paper">
                      {y}
                    </ToggleGroupItem>
                  ))}
                </ToggleGroup>
              ) : (
                <p className="mt-1 text-sm text-slate">Pick a company to see the years filed.</p>
              )}
            </fieldset>
            <div className="flex gap-2">
              <label htmlFor="query" className="sr-only">
                What to look for
              </label>
              <Input
                id="query"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                maxLength={1000}
                autoComplete="off"
                placeholder="total current assets"
                className="h-12 bg-white px-3.5 text-base md:text-base"
              />
              <Button type="submit" disabled={busy || !ticker || !year || !query.trim()} className="h-12 px-6 text-base">
                {busy ? "Searching…" : "Search"}
              </Button>
            </div>
          </form>
        )}
      </div>

      {failure && (
        <p role="alert" className="mt-6 text-pencil">
          {failure}
        </p>
      )}
      {found && (
        <section aria-label="Passages" className="mt-8 border-t border-rule pt-6">
          <p className="text-slate">
            {found.result.count} {found.result.count === 1 ? "passage" : "passages"} from {found.label} in{" "}
            {found.result.elapsed_seconds.toFixed(1)} s.
          </p>
          <ol className="mt-4 max-w-3xl space-y-4">
            {found.result.passages.map((p, i) => (
              <li key={i} className="workpaper grid grid-cols-[2rem_minmax(0,1fr)] rounded-md p-4">
                <span className="figures font-semibold text-slate">{i + 1}</span>
                <Markdown className="filing overflow-x-auto" text={p.text} />
              </li>
            ))}
          </ol>
        </section>
      )}
    </>
  );
}
