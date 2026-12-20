"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const PAGES = [
  { href: "/", label: "Ask" },
  { href: "/search", label: "Search" },
  { href: "/evaluation", label: "Evaluation" },
  { href: "/about", label: "About" },
];

export function SiteNav() {
  const path = usePathname().replace(/\/$/, "") || "/";
  return (
    <nav aria-label="Pages" className="-mb-px">
      <ul className="flex gap-1 text-[0.95rem]">
        {PAGES.map(({ href, label }) => (
          <li key={href}>
            {/* The current page sits on a graphite rule, like the totalled line of a ledger. */}
            <Link
              href={href}
              aria-current={path === href ? "page" : undefined}
              className="block border-b-2 border-transparent px-2.5 py-3 text-slate transition-colors hover:text-graphite aria-[current=page]:border-graphite aria-[current=page]:font-semibold aria-[current=page]:text-graphite"
            >
              {label}
            </Link>
          </li>
        ))}
      </ul>
    </nav>
  );
}
