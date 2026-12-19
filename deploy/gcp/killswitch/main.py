"""Turn off Vertex AI when the project's budget is spent.

Cloud Billing publishes the budget's state to Pub/Sub several times a day, and
a push subscription delivers each message here. Once the cost so far reaches
the budget -- the budget counts cost before credits -- this disables
aiplatform.googleapis.com, so every Vertex call in the project fails from then
on: the demo's, whose router then answers on the free fallback, and any
evaluation run's. It is the backstop behind the spend ledger, for the day the
ledger is wrong. Turn Vertex back on by hand, once the reason is understood:

    gcloud services enable aiplatform.googleapis.com --project PROJECT

Standard library only. It is deployed with --no-build, so nothing is installed
and no image is built or stored.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

SERVICE = "aiplatform.googleapis.com"
METADATA = "http://metadata.google.internal/computeMetadata/v1"

log = logging.getLogger("killswitch")


def over_budget(push: dict) -> bool:
    """Whether a Pub/Sub push of a budget notification says the budget is spent."""
    state = json.loads(base64.b64decode(push["message"]["data"]))
    return float(state["costAmount"]) >= float(state["budgetAmount"])


def _metadata(path: str) -> str:
    request = urllib.request.Request(f"{METADATA}/{path}", headers={"Metadata-Flavor": "Google"})
    with urllib.request.urlopen(request, timeout=5) as reply:
        return reply.read().decode()


def disable_vertex() -> None:
    token = json.loads(_metadata("instance/service-accounts/default/token"))["access_token"]
    project = _metadata("project/project-id")
    request = urllib.request.Request(
        f"https://serviceusage.googleapis.com/v1/projects/{project}/services/{SERVICE}:disable",
        # Dependents too: a budget emergency is no time to refuse over them.
        data=json.dumps({"disableDependentServices": True}).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as reply:
        reply.read()


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802 - the name http.server calls
        try:
            push = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            spent = over_budget(push)
        except (KeyError, ValueError, TypeError) as exc:
            # Acknowledged: a malformed message will not improve with retries.
            log.error("not a budget notification (%s)", exc)
            self._reply(204)
            return
        if spent:
            try:
                disable_vertex()
                log.warning("budget spent: %s disabled", SERVICE)
            except Exception:  # noqa: BLE001 - not acknowledged, so Pub/Sub redelivers
                log.exception("budget spent, but disabling %s failed", SERVICE)
                self._reply(500)
                return
        self._reply(204)

    def _reply(self, status: int) -> None:
        self.send_response(status)
        self.end_headers()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    HTTPServer(("", int(os.environ.get("PORT", "8080"))), Handler).serve_forever()
