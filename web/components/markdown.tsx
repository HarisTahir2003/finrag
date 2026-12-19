import type { ComponentProps, ReactNode } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { markFigures } from "@/lib/marks";
import type { Figure } from "@/lib/tie";

type Props = {
  text: string;
  className?: string;
  /** The key a figure is cited under, if it is. */
  keyFor?: (f: Figure) => string | undefined;
  /** How to draw a cited figure. */
  renderTie?: (key: string, tick: number, children: ReactNode) => ReactNode;
  inline?: boolean;
};

/**
 * Markdown from a model or a filing, rendered inert. Raw HTML is shown as text
 * (react-markdown's default) and images are reduced to their alt text: a model
 * talked into emitting <img src="https://tracker/?q=..."> must not make the
 * reader's browser fetch it.
 */
export function Markdown({ text, className, keyFor, renderTie, inline }: Props) {
  const components: Components = {
    img: ({ alt }) => <span className="text-slate">[image{alt ? `: ${alt}` : ""}]</span>,
    a: ({ href, children }) => (
      <a href={href} target="_blank" rel="noreferrer nofollow" className="underline underline-offset-2">
        {children}
      </a>
    ),
    // `node` is react-markdown's hast node: not a DOM attribute, so kept off the span.
    // eslint-disable-next-line @typescript-eslint/no-unused-vars
    span: ({ node, ...props }: ComponentProps<"span"> & { node?: unknown }) => {
      const data = props as Record<string, unknown>;
      const key = data["data-tie"];
      if (typeof key === "string" && renderTie) return renderTie(key, Number(data["data-tick"]), props.children);
      return <span {...props} />;
    },
    ...(inline ? { p: ({ children }) => <>{children}</> } : {}),
  };
  const body = (
    <ReactMarkdown
      remarkPlugins={[remarkGfm]}
      rehypePlugins={keyFor ? [markFigures(keyFor)] : []}
      components={components}
    >
      {text}
    </ReactMarkdown>
  );
  return inline ? body : <div className={className}>{body}</div>;
}
