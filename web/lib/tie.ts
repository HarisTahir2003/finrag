// Tick and tie: find the figures in an answer, and the evidence each came from.
//
// An auditor ticks a figure once it is agreed to its source document. Here a
// figure is agreed to a retrieved passage of the filing, or to the calculator
// step that produced it. A figure that agrees to neither gets no tick: the
// absence is the information.

export type Source = { filing: string; query: string; passages: string[] };
export type Calculation = { expression: string; result: string };

export type Figure = {
  text: string;
  index: number; // where it starts in the text it was found in
  value: number; // magnitude as written: "$134.90 billion" -> 134.9
  decimals: number; // digits after the point, as written
  scale: number; // billion 1000, million 1, thousand 0.001, none 1
  percent: boolean;
  explicit: boolean; // carries $, %, a comma, a decimal point or a scale word
};

export type Tie = { kind: "filing"; source: number; passage: number } | { kind: "calc"; calculation: number };

// `from`: the answer, or the index of the calculation whose input it was.
export type TiedFigure = Figure & { tie: Tie; key: string; from: "answer" | number };

const SCALES: Record<string, number> = { billion: 1000, million: 1, thousand: 0.001 };

// A number not glued to a word ("FY2023", "10-K"), with its money sign,
// separators, decimals, percent and scale word. Parentheses are how filings
// write negatives; magnitudes are compared, so only their presence matters.
const NUMBER =
  /(?<![\w.])(\$\s?)?\(?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\)?(\s?%| percent\b)?(?:\s(billion|million|thousand)\b)?/gi;

export function findFigures(text: string): Figure[] {
  const figures: Figure[] = [];
  for (const m of text.matchAll(NUMBER)) {
    const [whole, dollar, int, frac = "", pct, scaleWord] = m;
    const value = Number(`${int.replace(/,/g, "")}${frac ? `.${frac}` : ""}`);
    const explicit = Boolean(dollar || pct || scaleWord || frac || int.includes(","));
    figures.push({
      text: whole,
      index: m.index,
      value,
      decimals: frac.length,
      scale: scaleWord ? SCALES[scaleWord.toLowerCase()] : 1,
      percent: Boolean(pct),
      explicit,
    });
  }
  return figures;
}

/** Worth tying: not a year, not a count like "3 segments". */
export function isCited(f: Figure): boolean {
  if (f.explicit) return true;
  return f.value >= 100 && !(f.value >= 1900 && f.value <= 2100);
}

/** Does `n`, found in evidence, agree with `f` at the precision `f` was written to? */
export function agrees(f: Figure, n: Figure): boolean {
  if (f.percent !== n.percent) return false;
  const tolerance = 0.5 * 10 ** -f.decimals + 1e-9;
  if (Math.abs(n.value - f.value) <= tolerance) return true;
  // "$134.90 billion" against a table in millions reading 134,902.
  return !f.percent && Math.abs(n.value * n.scale - f.value * f.scale) <= tolerance * f.scale;
}

function agreesWithResult(f: Figure, result: string): boolean {
  const r = Math.abs(Number(result.trim()));
  if (!Number.isFinite(r)) return false;
  const tolerance = 0.5 * 10 ** -f.decimals + 1e-9;
  // A percentage is often computed as a ratio and multiplied in prose.
  return Math.abs(r - f.value) <= tolerance || (f.percent && Math.abs(r * 100 - f.value) <= tolerance);
}

function findTie(f: Figure, sources: Source[], calculations: Calculation[]): Tie | null {
  // The filing first: a figure read from the document is stronger evidence
  // than one the calculator happens to reproduce.
  for (const [s, source] of sources.entries()) {
    for (const [p, passage] of source.passages.entries()) {
      if (findFigures(passage).some((n) => agrees(f, n))) return { kind: "filing", source: s, passage: p };
    }
  }
  for (const [c, calc] of calculations.entries()) {
    if (agreesWithResult(f, calc.result)) return { kind: "calc", calculation: c };
  }
  return null;
}

function tieId(t: Tie): string {
  return t.kind === "filing" ? `f${t.source}.${t.passage}` : `c${t.calculation}`;
}

/**
 * Every cited figure in `answer` that agrees with the evidence, keyed a, b, c by
 * source; then each calculator input, tied to the passage it was read from.
 * Without the second, a ratio ties to its calculation and stops there.
 */
export function tieFigures(answer: string, sources: Source[], calculations: Calculation[]): TiedFigure[] {
  const keys = new Map<string, string>();
  const tied: TiedFigure[] = [];
  const add = (f: Figure, from: TiedFigure["from"], tie: Tie | null) => {
    if (!tie) return;
    const id = tieId(tie);
    if (!keys.has(id)) keys.set(id, String.fromCharCode(97 + (keys.size % 26)));
    tied.push({ ...f, tie, key: keys.get(id)!, from });
  };
  for (const f of findFigures(answer)) {
    if (isCited(f)) add(f, "answer", findTie(f, sources, calculations));
  }
  for (const [c, calc] of calculations.entries()) {
    for (const f of findFigures(calc.expression)) {
      // "* 100" turns a ratio into a percentage; it was never read from a filing.
      if (!isCited(f) || f.value === 100) continue;
      // An input can be an earlier calculation's result, never a later one's.
      add(f, c, findTie(f, sources, calculations.slice(0, c)));
    }
  }
  return tied;
}

/** The key of the tied figure a piece of answer text is, if any. */
export function keyForAnswerFigure(f: Figure, tied: TiedFigure[]): string | undefined {
  return tied.find((t) => t.from === "answer" && t.text === f.text)?.key;
}

/** The key of calculation `c`'s input `f`, if it is tied. */
export function keyForInput(f: Figure, c: number, tied: TiedFigure[]): string | undefined {
  return tied.find((t) => t.from === c && t.index === f.index)?.key;
}

/** The key under which a number in passage (source, passage) is cited, if any. */
export function keyForPassageNumber(n: Figure, source: number, passage: number, tied: TiedFigure[]): string | undefined {
  return tied.find(
    (t) => t.tie.kind === "filing" && t.tie.source === source && t.tie.passage === passage && agrees(t, n),
  )?.key;
}
