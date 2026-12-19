"""The budget kill switch decides on cost before credits, and only on that."""

import base64
import importlib.util
import json
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parent.parent / "deploy" / "gcp" / "killswitch" / "main.py"
_spec = importlib.util.spec_from_file_location("killswitch", _PATH)
killswitch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(killswitch)


def _push(**state) -> dict:
    data = base64.b64encode(json.dumps(state).encode()).decode()
    return {"message": {"data": data}, "subscription": "projects/p/subscriptions/s"}


@pytest.mark.parametrize(
    ("cost", "budget", "spent"),
    [(14.99, 15.0, False), (15.0, 15.0, True), (16.2, 15.0, True), (0.0, 15.0, False)],
)
def test_it_trips_when_cost_reaches_the_budget(cost, budget, spent):
    # The fields Cloud Billing sends; threshold alerts are not what decides.
    push = _push(costAmount=cost, budgetAmount=budget, currencyCode="USD")
    assert killswitch.over_budget(push) is spent


def test_a_message_without_the_amounts_is_rejected_not_guessed():
    with pytest.raises(KeyError):
        killswitch.over_budget(_push(budgetDisplayName="finrag"))
