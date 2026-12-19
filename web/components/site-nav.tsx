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
    <nav aria-label="Pages">
      <ul className="flex gap-5 text-[0.95rem]">
        {PAGES.map(({ href, label }) => (
          <li key={href}>
            <Link
              href={href}
              aria-current={path === href ? "page" : undefined}
              className="text-slate hover:text-graphite aria-[current=page]:font-semibold aria-[current=page]:text-graphite"
            >
              {label}
            </Link>
          </li>
        ))}
      </ul>
    </nav>
  );
}
