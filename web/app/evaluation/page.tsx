import type { Metadata } from "next";
import eval_ from "@/data/eval.json";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";

export const metadata: Metadata = { title: "Evaluation" };

// Regenerate with `python scripts/export_eval.py` after an evaluation run.
const { agent, retrieval, ragas } = eval_;
const m = agent.metrics;
const cases = agent.cases;
const count = (rate: number, n: number) => Math.round(rate * n);

export default function EvaluationPage() {
  return (
    <>
      <section className="max-w-[65ch]">
        <h1 className="text-3xl leading-tight font-semibold tracking-tight">How well it works</h1>
        <p className="mt-3 text-lg">
          Measured {agent.date} with the configuration this demo serves: {agent.config.resolved_model}
          {agent.config.thinking_budget === "0" ? " with thinking turned off" : ""}, hybrid keyword and vector search
          with reranking, {agent.config.retrieval_k} passages per search. The samples are small, so the counts matter
          more than the decimals: one question changing its answer moves a score by 0.07.
        </p>
      </section>

      <section className="mt-10 max-w-3xl">
        <h2 className="text-xl font-semibold">Answers</h2>
        <p className="mt-1 text-slate">
          Twenty questions run end to end. Fifteen ask for a figure, which is checked against the one the filing
          supports.
        </p>
        <div className="mt-4 space-y-3">
          <Meter
            label="Right figure"
            title={`answer_accuracy ${m.answer_accuracy}`}
            rate={m.answer_accuracy}
            figure={`${count(m.answer_accuracy, m.quantitative_cases)} of ${m.quantitative_cases}`}
          />
          <Meter
            label="Searched and calculated as expected"
            title={`tool_path_accuracy ${m.tool_path_accuracy}`}
            rate={m.tool_path_accuracy}
            figure={`${count(m.tool_path_accuracy, m.cases)} of ${m.cases}`}
          />
          <Meter
            label="Used the calculator for arithmetic"
            title={`calculator_compliance ${m.calculator_compliance}`}
            rate={m.calculator_compliance}
            figure={`${count(m.calculator_compliance, m.cases)} of ${m.cases}`}
          />
        </div>
        <p className="mt-4 text-slate">
          It asked for something the question already said in {count(m.clarification_requests, m.cases)} of{" "}
          {m.cases} questions, and {m.errors === 0 ? "no question failed with an error" : `${m.errors} failed with an error`}.
        </p>
      </section>

      <section className="mt-10">
        <h2 className="text-xl font-semibold">Each question</h2>
        <p className="mt-1 max-w-[65ch] text-slate">
          The five narrative questions have no single figure to check, so they are not scored for one.
        </p>
        <Table className="figures mt-4">
          <TableHeader>
            <TableRow>
              <TableHead className="w-[45%]">Question and finrag’s answer</TableHead>
              <TableHead>What the filing supports</TableHead>
              <TableHead>Figure</TableHead>
              <TableHead>Tools</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {cases.map((c) => (
              <TableRow key={c.id} className="align-top">
                <TableCell className="whitespace-normal">
                  {c.question}
                  <details className="mt-1 text-sm">
                    <summary className="cursor-pointer text-slate hover:text-graphite">finrag’s answer</summary>
                    <p className="mt-1 whitespace-pre-line">{c.answer}</p>
                  </details>
                </TableCell>
                <TableCell className="whitespace-normal text-slate">{c.reference}</TableCell>
                <TableCell>
                  <Verdict ok={c.correct} />
                </TableCell>
                <TableCell>
                  <Verdict ok={c.tool_path_ok && c.calculator_ok} yes="As expected" no="Missed a step" />
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </section>

      <section className="mt-10 max-w-3xl">
        <h2 className="text-xl font-semibold">Retrieval</h2>
        <p className="mt-1 text-slate">
          {retrieval.metrics.cases} probes, three per company, each looking for a passage known to hold the answer.
          No model is involved, so this costs nothing and CI runs it on every change.
        </p>
        <div className="mt-4 space-y-3">
          <Meter
            label="Right passage among those returned"
            title={`hit_rate ${retrieval.metrics.hit_rate}`}
            rate={retrieval.metrics.hit_rate}
            figure={`${count(retrieval.metrics.hit_rate, retrieval.metrics.cases)} of ${retrieval.metrics.cases}`}
          />
          <Meter
            label="How high it ranks (MRR)"
            title={`mrr ${retrieval.metrics.mrr}`}
            rate={retrieval.metrics.mrr}
            figure={retrieval.metrics.mrr.toFixed(2)}
          />
          <Meter
            label="From the right company and year"
            title={`filter_accuracy ${retrieval.metrics.filter_accuracy}`}
            rate={retrieval.metrics.filter_accuracy}
            figure={retrieval.metrics.filter_accuracy === 1 ? "all" : retrieval.metrics.filter_accuracy.toFixed(2)}
          />
        </div>
        <p className="mt-4 text-slate">
          An MRR of {retrieval.metrics.mrr.toFixed(2)} means the right passage usually comes first, and otherwise
          second.
        </p>
      </section>

      <section className="mt-10 max-w-3xl">
        <h2 className="text-xl font-semibold">RAGAS</h2>
        <p className="mt-1 text-slate">
          A model judges each answer against the passages it was given: once with the passages search found, once with
          the passage known to hold the figure. {ragas.retrieved.metrics.samples} questions, judged by{" "}
          {ragas.retrieved.metrics.judge}, on {ragas.retrieved.date}.
        </p>
        <Table className="figures mt-4 max-w-xl">
          <TableHeader>
            <TableRow>
              <TableHead>Measure</TableHead>
              <TableHead className="text-right">Passages found</TableHead>
              <TableHead className="text-right">Known passage</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {(
              [
                ["Faithfulness", "ragas_faithfulness"],
                ["Answer relevancy", "ragas_answer_relevancy"],
                ["Context precision", "ragas_context_precision"],
              ] as const
            ).map(([label, key]) => (
              <TableRow key={key}>
                <TableCell>{label}</TableCell>
                <TableCell className="text-right">{ragas.retrieved.metrics[key].toFixed(2)}</TableCell>
                <TableCell className="text-right">{ragas.gold.metrics[key].toFixed(2)}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
        <p className="mt-4 max-w-[65ch]">
          Read faithfulness with care. Two of the five answers from found passages say the passages do not hold the
          answer, and this judge scores such a refusal 0 one day and 1 another: that alone is the difference between
          0.5 and 0.95. Context precision is low because twenty passages come back and about two are needed. Whether
          the answer is right is what the figure check above measures.
        </p>
      </section>
    </>
  );
}

/** A ratio against its whole: name, bar, figure. The figure carries the value; the bar shows it at a glance. */
function Meter({ label, title, rate, figure }: { label: string; title: string; rate: number; figure: string }) {
  return (
    <div title={title} className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-4 gap-y-1 sm:grid-cols-[17rem_minmax(0,1fr)_5rem]">
      <span>{label}</span>
      <span className="figures text-right font-semibold sm:order-last">{figure}</span>
      <span aria-hidden className="col-span-2 h-2 rounded-full bg-ledger sm:col-span-1">
        <span className="block h-full rounded-full bg-slate" style={{ width: `${rate * 100}%` }} />
      </span>
    </div>
  );
}

function Verdict({ ok, yes = "Right", no = "Wrong" }: { ok: boolean | null; yes?: string; no?: string }) {
  if (ok === null) return <span className="text-slate">Not scored</span>;
  return ok ? (
    <span className="whitespace-nowrap">
      <svg aria-hidden viewBox="0 0 12 10" className="mr-1 inline-block h-[0.7em] w-[0.85em]">
        <path d="M1 5.5 4.2 8.5 11 1" fill="none" stroke="var(--pencil)" strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round" />
      </svg>
      {yes}
    </span>
  ) : (
    <span className="whitespace-nowrap font-semibold text-pencil">
      <svg aria-hidden viewBox="0 0 10 10" className="mr-1 inline-block h-[0.65em] w-[0.65em]">
        <path d="M1.5 1.5 8.5 8.5M8.5 1.5 1.5 8.5" fill="none" stroke="currentColor" strokeWidth={1.8} strokeLinecap="round" />
      </svg>
      {no}
    </span>
  );
}
