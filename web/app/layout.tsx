import type { Metadata } from "next";
import Link from "next/link";
import { Public_Sans, STIX_Two_Text } from "next/font/google";
import { SiteNav } from "@/components/site-nav";
import "./globals.css";

const publicSans = Public_Sans({ variable: "--font-public-sans", subsets: ["latin"] });
const stix = STIX_Two_Text({ variable: "--font-stix", subsets: ["latin"] });

const REPO = "https://github.com/HarisTahir2003/finrag";

export const metadata: Metadata = {
  title: { default: "finrag — answers from SEC 10-K filings", template: "%s | finrag" },
  description:
    "Ask questions about companies' SEC 10-K filings. Every figure in an answer is ticked against the passage it came from.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${publicSans.variable} ${stix.variable} antialiased`}>
      <body className="flex min-h-dvh flex-col">
        <a
          href="#main"
          className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded focus:bg-graphite focus:px-3 focus:py-2 focus:text-paper"
        >
          Skip to content
        </a>
        <header className="sticky top-0 z-30 border-b border-rule bg-paper/95 backdrop-blur-sm">
          <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-8 gap-y-1 px-5">
            <Link href="/" className="flex items-center gap-1.5 py-3 text-xl font-bold tracking-tight" aria-label="finrag home">
              finrag
              <svg aria-hidden viewBox="0 0 12 10" className="h-3 w-3.5">
                <path d="M1 5.5 4.2 8.5 11 1" fill="none" stroke="var(--pencil)" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </Link>
            <SiteNav />
            <a
              href={REPO}
              className="ml-auto hidden py-3 text-sm text-slate hover:text-graphite sm:block"
            >
              Source on GitHub
            </a>
          </div>
        </header>
        <main id="main" className="mx-auto w-full max-w-6xl flex-1 px-5 py-8 sm:py-10">
          {children}
        </main>
        <footer className="border-t border-rule bg-ledger/40">
          <div className="mx-auto flex max-w-6xl flex-wrap items-baseline justify-between gap-x-8 gap-y-2 px-5 py-5 text-sm text-slate">
            <p className="max-w-[70ch]">
              An academic project on retrieval-augmented generation. Answers can be wrong: check the ticked passages
              before relying on a figure.
            </p>
            <p className="flex gap-5">
              <Link href="/about" className="hover:text-graphite">
                How it works
              </Link>
              <a href={REPO} className="hover:text-graphite">
                Source code
              </a>
            </p>
          </div>
        </footer>
      </body>
    </html>
  );
}
