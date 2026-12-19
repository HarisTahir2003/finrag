"""What Vertex calls have cost, counted against a fixed ceiling of credit.

Vertex bills the project's promotional credits, and once those run out or
expire it bills the card. So every Vertex chat model carries a callback that
refuses a call once its scope has reached its cap, and adds each call's price
to a ledger afterwards. The scopes are separate so one cannot eat the other:
``evals`` (FINRAG_EVAL_CAP_USD, $5) and ``demo`` (FINRAG_DEMO_CAP_USD, $10),
which the API answers past by switching to its fallback backend.

The ledger lives in Firestore, so every process -- a laptop running evals, a
Cloud Run instance serving the demo -- adds to the same total with an atomic
increment. Tests swap in ``MemoryLedger`` with ``set_ledger``.

Two ways this could undercount, both closed: Gemini reports thinking tokens
outside ``output_tokens`` but bills them as output, and a response without
usage metadata is charged a flat ``UNKNOWN_CALL_USD`` rather than nothing.
Cache hits are free and skipped -- LangChain marks them ``total_cost: 0``.
"""

from __future__ import annotations

import logging
import threading

from langchain_core.callbacks import BaseCallbackHandler

from .config import Settings

log = logging.getLogger(__name__)

# USD per million tokens: (input, output). Thinking tokens bill as output.
# https://cloud.google.com/vertex-ai/generative-ai/pricing, standard tier,
# prompts under 200K tokens; checked 2026-12-19.
PRICES = {"gemini-2.5-flash": (0.30, 2.50)}

# A typical agent step costs under a cent, so this overcounts a call whose
# response carried no usage -- the safe direction for a ceiling.
UNKNOWN_CALL_USD = 0.01


class SpendCapReached(RuntimeError):
    """The scope has spent its cap; no further Vertex call is made."""


class MemoryLedger:
    def __init__(self) -> None:
        self._totals: dict[str, float] = {}
        self._lock = threading.Lock()

    def add(self, scope: str, usd: float) -> None:
        with self._lock:
            self._totals[scope] = self._totals.get(scope, 0.0) + usd

    def total(self, scope: str) -> float:
        return self._totals.get(scope, 0.0)


class FirestoreLedger:
    COLLECTION = "finrag_spend"

    def __init__(self, project: str) -> None:
        try:
            from google.cloud import firestore
        except ImportError as exc:
            raise ImportError(
                "Vertex spend is tracked in Firestore: pip install 'finrag[vertex]'"
            ) from exc
        self._firestore = firestore
        self._client = firestore.Client(project=project)

    def _doc(self, scope: str):
        return self._client.collection(self.COLLECTION).document(scope)

    def add(self, scope: str, usd: float) -> None:
        self._doc(scope).set(
            {"usd": self._firestore.Increment(usd), "updated": self._firestore.SERVER_TIMESTAMP},
            merge=True,
        )

    def total(self, scope: str) -> float:
        snapshot = self._doc(scope).get()
        return float((snapshot.to_dict() or {}).get("usd", 0.0)) if snapshot.exists else 0.0


_ledger = None
_ledger_lock = threading.Lock()


def set_ledger(ledger) -> None:
    """Replace the ledger (tests), or reset it with None."""
    global _ledger
    _ledger = ledger


def get_ledger(settings: Settings):
    global _ledger
    with _ledger_lock:
        if _ledger is None:
            _ledger = FirestoreLedger(settings.gcp_project)
        return _ledger


def cost_usd(usage: dict, model: str) -> float:
    """Price one response from its usage metadata."""
    input_rate, output_rate = PRICES[model]
    inputs = usage.get("input_tokens", 0)
    thinking = (usage.get("output_token_details") or {}).get("reasoning", 0)
    # Whichever is larger, so a client that folds thinking into output_tokens
    # is not charged it twice and one that leaves it out of both is still charged.
    outputs = max(usage.get("output_tokens", 0) + thinking, usage.get("total_tokens", 0) - inputs)
    return (inputs * input_rate + outputs * output_rate) / 1_000_000


class SpendTracker(BaseCallbackHandler):
    # Without this LangChain logs a callback's exception and makes the call anyway.
    raise_error = True

    def __init__(self, model: str, settings: Settings, scope: str, cap: float) -> None:
        self.model = model
        self.settings = settings
        self.scope = scope
        self.cap = cap

    def on_chat_model_start(self, serialized, messages, **kwargs) -> None:
        spent = get_ledger(self.settings).total(self.scope)
        if spent >= self.cap:
            raise SpendCapReached(
                f"Vertex spend for {self.scope} is ${spent:.2f}, at its ${self.cap:.2f} cap; "
                "no further Vertex calls will be made"
            )

    def on_llm_end(self, response, **kwargs) -> None:
        ledger = get_ledger(self.settings)
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None)
                if usage and usage.get("total_cost") == 0:
                    continue  # served from the LLM cache
                if not usage:
                    log.warning(
                        "a Vertex response carried no usage; charging $%s", UNKNOWN_CALL_USD
                    )
                ledger.add(self.scope, cost_usd(usage, self.model) if usage else UNKNOWN_CALL_USD)


def callbacks_for(
    model: str, settings: Settings, scope: str = "evals", cap: float | None = None
) -> list[SpendTracker]:
    """The callback every Vertex chat model is built with.

    Charged to ``evals`` unless the caller names another scope -- the API passes
    ``demo`` and its own cap -- so no Vertex call is ever untracked.
    """
    if model not in PRICES:
        raise RuntimeError(
            f"no price for Vertex model {model!r}, so its spend could not be capped; "
            "add it to finrag.spend.PRICES"
        )
    return [SpendTracker(model, settings, scope, settings.eval_cap_usd if cap is None else cap)]


def spent(settings: Settings, scope: str = "evals") -> float:
    return get_ledger(settings).total(scope)
