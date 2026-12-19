import { Button } from "@/components/ui/button";

/** Shown until /meta answers: connecting, waking from cold, or unreachable. */
export function ServerStatus({ error, slow, retry }: { error?: string; slow?: boolean; retry: () => void }) {
  if (error) {
    return (
      <div role="alert" className="flex flex-wrap items-center gap-3 text-pencil">
        <p>{error}</p>
        <Button variant="outline" onClick={retry}>
          Try again
        </Button>
      </div>
    );
  }
  return (
    <p aria-live="polite" className="text-slate">
      {slow
        ? "Waking the server. After a quiet spell the first request takes up to a minute."
        : "Connecting to the server…"}
    </p>
  );
}
