import type { Metadata } from "next";
import Link from "next/link";
import { Public_Sans, STIX_Two_Text } from "next/font/google";
import { SiteNav } from "@/components/site-nav";
import "./globals.css";

const publicSans = Public_Sans({ variable: "--font-public-sans", subsets: ["latin"] });
const stix = STIX_Two_Text({ variable: "--font-stix", subsets: ["latin"] });

export const metadata: Metadata = {
  title: { default: "finrag", template: "%s | finrag" },
  description:
    "Ask questions about companies' SEC 10-K filings. Every figure in an answer is ticked against the passage it came from.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${publicSans.variable} ${stix.variable} antialiased`}>
      <body className="flex min-h-dvh flex-col">
        <header className="border-b border-rule">
          <div className="mx-auto flex max-w-6xl flex-wrap items-baseline gap-x-8 gap-y-2 px-5 py-4">
            <Link href="/" className="text-xl font-bold tracking-tight">
              finrag
            </Link>
            <SiteNav />
          </div>
        </header>
        <main className="mx-auto w-full max-w-6xl flex-1 px-5 py-8">{children}</main>
        <footer className="border-t border-rule">
          <p className="mx-auto max-w-6xl px-5 py-4 text-sm text-slate">
            An academic project. Answers can be wrong: check the ticked passages before relying on a figure.{" "}
            <a href="https://github.com/HarisTahir2003/finrag" className="underline underline-offset-2">
              Source code
            </a>
          </p>
        </footer>
      </body>
    </html>
  );
}
