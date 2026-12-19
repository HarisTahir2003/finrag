// Run: npm test  (node's own runner; no test framework)
import assert from "node:assert/strict";
import { test } from "node:test";

import { findFigures, isCited, keyForInput, keyForPassageNumber, tieFigures } from "./tie.ts";

const BALANCE_SHEET = "| Total current assets | $ 143,566 | $ 135,405 |\n| Total current liabilities | 145,308 | 153,982 |";

test("an answer's figures tie to the passage, its ratio to the calculation", () => {
  const answer =
    "Apple's current ratio in 2023 was 0.988, dividing total current assets ($143,566 million) " +
    "by total current liabilities ($145,308 million).";
  const tied = tieFigures(
    answer,
    [{ filing: "AAPL FY2023", query: "current assets", passages: ["unrelated text", BALANCE_SHEET] }],
    [{ expression: "143566 / 145308", result: "0.9880116" }],
  );
  assert.deepEqual(
    tied.map((t) => [t.text, t.key, t.from, t.tie]),
    [
      ["0.988", "a", "answer", { kind: "calc", calculation: 0 }],
      ["$143,566 million", "b", "answer", { kind: "filing", source: 0, passage: 1 }],
      ["$145,308 million", "b", "answer", { kind: "filing", source: 0, passage: 1 }],
      ["143566", "b", 0, { kind: "filing", source: 0, passage: 1 }],
      ["145308", "b", 0, { kind: "filing", source: 0, passage: 1 }],
    ],
  );
});

test("a calculator's inputs tie to the filing even when the answer states only the result", () => {
  const sources = [{ filing: "MSFT FY2023", query: "", passages: ["Total debt | 47,237", "Total equity | 206,223 | 100"] }];
  const calcs = [{ expression: "47237 / 206223 * 100", result: "22.9" }];
  const tied = tieFigures("The ratio was 22.9%.", sources, calcs);
  const [debt, equity, hundred] = findFigures(calcs[0].expression);
  assert.deepEqual(
    [keyForInput(debt, 0, tied), keyForInput(equity, 0, tied), keyForInput(hundred, 0, tied)],
    ["b", "c", undefined],
  );
});

test("a figure with no evidence gets no tick", () => {
  assert.deepEqual(tieFigures("Revenue was $999 million.", [{ filing: "X", query: "", passages: [BALANCE_SHEET] }], []), []);
});

test("billions in prose agree with millions in a table, at the precision written", () => {
  const sources = [{ filing: "META FY2023", query: "", passages: ["Revenue | 134,902 | 116,609"] }];
  assert.equal(tieFigures("Revenue was $134.90 billion.", sources, []).length, 1);
  assert.equal(tieFigures("Revenue was $134.95 billion.", sources, []).length, 0);
});

test("a percentage agrees with a ratio the calculator returned", () => {
  const tied = tieFigures("The margin was -0.53%.", [], [{ expression: "-2722/513983", result: "-0.005296" }]);
  assert.equal(tied[0]?.tie.kind, "calc");
});

test("a percentage never ties to a bare number", () => {
  const sources = [{ filing: "MSFT FY2023", query: "", passages: ["operations in 22 countries"] }];
  assert.deepEqual(tieFigures("Growth was 22%.", sources, []), []);
});

test("years and counts are not figures to tie", () => {
  const [year, count, fy] = [findFigures("in 2023")[0], findFigures("3 segments")[0], findFigures("FY2023")];
  assert.equal(isCited(year), false);
  assert.equal(isCited(count), false);
  assert.deepEqual(fy, [], "a number glued to a word is not a figure");
});

test("the passage highlights the number the answer cited", () => {
  const sources = [{ filing: "AAPL FY2023", query: "", passages: [BALANCE_SHEET] }];
  const tied = tieFigures("Assets were $143,566 million.", sources, []);
  const [assets, prior] = findFigures(BALANCE_SHEET);
  assert.equal(keyForPassageNumber(assets, 0, 0, tied), "a");
  assert.equal(keyForPassageNumber(prior, 0, 0, tied), undefined);
});
