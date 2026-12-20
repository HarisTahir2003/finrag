import type { Metadata } from "next";
import Link from "next/link";

export const metadata: Metadata = { title: "About" };

const STEPS = [
  {
    title: "The question goes to the model",
    body: "Gemini 2.5 Flash gets the question, the earlier turns of the conversation, and the list of companies and fiscal years it can search. It decides what to look up.",
  },
  {
    title: "It searches one filing at a time",
    body: "Each search names a company, a fiscal year and what to look for. Keyword search (BM25) and vector search (MiniLM embeddings in Chroma) each rank the filing’s passages; their rankings are merged, and a cross-encoder rereads the top 20 and puts the most relevant first.",
  },
  {
    title: "It calculates rather than recalls",
    body: "Ratios, margins and growth rates go through a calculator tool, so the arithmetic is done, not remembered. The model may search again or calculate again before it answers.",
  },
  {
    title: "The page ties the answer to its evidence",
    body: "Each figure in the answer is checked against the passages and calculations the model was given, at the precision it was written. A figure that agrees gets a tick and a letter; one that agrees with nothing gets none.",
  },
];

export default function AboutPage() {
  return (
    <div className="max-w-[65ch]">
      <h1 className="text-3xl leading-tight font-semibold tracking-tight">About finrag</h1>
      <p className="mt-3 text-lg">
        finrag answers questions about the annual reports (10-K filings) that ten large US companies file with the SEC,
        from fiscal 2021 onwards. It is an academic project about retrieval-augmented generation: making a language
        model answer from documents, and showing which parts of the documents it used.
      </p>

      <h2 className="mt-10 text-xl font-semibold">How an answer is made</h2>
      <ol className="mt-4 space-y-5">
        {STEPS.map((step, i) => (
          <li key={step.title} className="grid grid-cols-[2rem_minmax(0,1fr)] border-l-2 border-rule pl-4">
            <span className="figures font-semibold text-slate">{i + 1}</span>
            <div>
              <h3 className="font-semibold">{step.title}</h3>
              <p className="mt-1">{step.body}</p>
            </div>
          </li>
        ))}
      </ol>
      <p className="mt-5">
        <Link href="/search" className="underline underline-offset-2">
          Search
        </Link>{" "}
        runs step 2 on its own, so you can see what the model would read.
      </p>

      <h2 className="mt-10 text-xl font-semibold">What it costs</h2>
      <p className="mt-3">
        Nothing, by design. The server runs on Google Cloud’s free tier and sleeps when no one is using it, which is why
        the first question after a quiet spell can take up to a minute. Gemini runs on a fixed amount of promotional
        credit; when that runs out, answers come from GPT-OSS 120B on Groq’s free tier instead, and each answer says
        which model wrote it. Questions are limited per visitor and per day to keep it that way.
      </p>

      <h2 className="mt-10 text-xl font-semibold">What it cannot do</h2>
      <ul className="mt-3 list-disc space-y-2 pl-5">
        <li>It knows only the filings it has indexed: ten companies, five fiscal years each, between 2021 and 2026. It cannot look anything up on the web.</li>
        <li>It can be wrong. A tick says a figure agrees with a passage the model was given, not that the passage is the right one for the question. Read the passage.</li>
        <li>A figure without a tick may still be right: it may be rounded differently, or come from a step the page cannot match. It is a reason to check, not proof of an error.</li>
        <li>Most passages are tables flattened into text, so a figure’s row and column are not always clear.</li>
        <li>
          Correctness is measured only for figures. The narrative questions in the{" "}
          <Link href="/evaluation" className="underline underline-offset-2">
            evaluation
          </Link>{" "}
          are not scored for being right.
        </li>
        <li>Questions and answers pass through Google or Groq to be answered. Do not ask anything private.</li>
      </ul>

      <h2 className="mt-10 text-xl font-semibold">Source</h2>
      <p className="mt-3">
        The code, the evaluation sets and the write-up of every measurement are in the{" "}
        <a href="https://github.com/HarisTahir2003/finrag" className="underline underline-offset-2">
          finrag repository
        </a>
        .
      </p>
    </div>
  );
}
