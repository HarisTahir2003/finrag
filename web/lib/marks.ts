// A rehype plugin that wraps figures in rendered markdown, so an answer can
// tick the figures it cites and a passage can highlight the ones it supplied.

import type { Element, ElementContent, Root } from "hast";
import { findFigures, type Figure } from "./tie";

/** Wrap each figure `keyFor` names in <span data-tie={key} data-tick={n}>. Code is left alone. */
export function markFigures(keyFor: (f: Figure) => string | undefined) {
  return () => (tree: Root) => {
    let n = 0;
    const split = (value: string): ElementContent[] => {
      const parts: ElementContent[] = [];
      let at = 0;
      for (const f of findFigures(value)) {
        const key = keyFor(f);
        if (!key) continue;
        if (f.index > at) parts.push({ type: "text", value: value.slice(at, f.index) });
        parts.push({
          type: "element",
          tagName: "span",
          properties: { dataTie: key, dataTick: n++ },
          children: [{ type: "text", value: f.text }],
        });
        at = f.index + f.text.length;
      }
      if (at < value.length) parts.push({ type: "text", value: value.slice(at) });
      return parts;
    };
    const walk = (node: Root | Element) => {
      if (node.type === "element" && (node.tagName === "code" || node.tagName === "pre")) return;
      (node as Element).children = node.children.flatMap((child) => {
        if (child.type === "element") walk(child);
        return child.type === "text" ? split(child.value) : [child as ElementContent];
      });
    };
    walk(tree);
  };
}
