import { Button } from "@/components/ui/button";

/** Shown until /meta answers: connecting, waking from cold, or unreachable. */
export function ServerStatus({ error, slow, retry }: { error?: string; slow?: boolean; retry: () => void }) {
  if (error) {
    return (
      <div role="alert" className="flex flex-wrap items-center gap-3 rounded-md border border-pencil/40 bg-pencil-wash/60 px-4 py-3 text-pencil">
        <p>{error}</p>
        <Button variant="outline" onClick={retry}>
          Try again
        </Button>
      </div>
    );
  }
  return (
    <p aria-live="polite" className="flex items-center gap-2.5 text-slate">
      <span aria-hidden className="relative flex size-2.5">
        <span className="absolute inline-flex size-full rounded-full bg-slate/50 motion-safe:animate-ping" />
        <span className="relative inline-flex size-2.5 rounded-full bg-slate" />
      </span>
      {slow
        ? "Waking the server. After a quiet spell the first request takes up to a minute."
        : "Connecting to the server…"}
    </p>
  );
}
