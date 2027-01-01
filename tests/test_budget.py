"""Daily spending caps: visitors, the public pool, code holders and the hard ceiling."""

import json

import pytest
from fastapi.testclient import TestClient

from roomfit import agent, budget, ledger
from roomfit.config import get_settings


@pytest.fixture(autouse=True)
def _caps(monkeypatch):
    monkeypatch.setenv("ROOMFIT_DAILY_CAP_USD", "5")
    monkeypatch.setenv("ROOMFIT_PUBLIC_CAP_USD", "3.5")
    monkeypatch.setenv("ROOMFIT_VISITOR_CAP_USD", "1")


def spend(owner, tier, usd):
    with budget.spending_as(owner, tier):
        budget.add(usd)


def test_one_visitor_cannot_use_everyones_share():
    assert budget.check("alice", "public", 0.6) is None
    spend("alice", "public", 1.0)
    assert budget.check("alice", "public", 0.6) == budget.VISITOR_DONE
    assert budget.check("bob", "public", 0.6) is None


def test_public_pool_stops_but_code_holders_carry_on():
    for i in range(4):
        spend(f"v{i}", "public", 0.9)  # 3.60 > 3.50
    assert budget.check("new", "public", 0.6) == budget.PUBLIC_DONE
    assert budget.check("judge", "code", 0.6) is None


def test_hard_cap_stops_everyone_with_headroom():
    spend("v", "public", 3.0)
    spend("j", "code", 1.6)  # 4.60 spent; one more chat (~0.60) would pass 5
    assert budget.check("j", "code", budget.CHAT_ESTIMATE) == budget.PAUSED
    spend("j", "code", 0.5)
    with pytest.raises(budget.BudgetExceeded):
        budget.guard()


def test_new_day_starts_from_zero():
    spend("v", "public", 5.0)
    path = get_settings().data_dir / "spend.json"
    data = json.loads(path.read_text())
    data["day"] = "2000-01-01"
    path.write_text(json.dumps(data))
    assert budget.check("v", "public", 0.6) is None
    budget.guard()


def test_usage_record_lands_in_todays_ledger():
    from types import SimpleNamespace
    from roomfit.usage import record
    msg = SimpleNamespace(model="claude-sonnet-5-5", usage=SimpleNamespace(input_tokens=100_000, output_tokens=10_000))
    with budget.spending_as("carol", "public"):
        record("agent", "claude-sonnet-5-5", msg)  # 0.2 + 0.1 = $0.30
    s = budget.status("carol", "public")
    assert s["your_spend_today"] == 0.3 and s["spent_today"] == 0.3


def test_chat_pauses_without_calling_claude(monkeypatch):
    from roomfit.web.app import app
    monkeypatch.setenv("ROOMFIT_ACCESS_TOKEN", "s3cret")
    called = []
    monkeypatch.setattr(agent, "create_message", lambda *a, **kw: called.append(1))
    c = TestClient(app)
    c.get("/")
    spend(c.cookies["rf_owner"], "public", 1.0)
    r = c.post("/api/chat", json={"message": "a desk under $200"}).json()
    assert r["paused"] and r["tier"] == "public" and r["text"] == budget.VISITOR_DONE
    assert not called
    assert c.post("/api/scan", files={"files": ("a.mp4", b"x")}).status_code == 429


def test_total_cap_stops_spending_across_days(monkeypatch):
    monkeypatch.setenv("ROOMFIT_TOTAL_CAP_USD", "2")
    spend("judge", "code", 1.5)
    assert budget.check("judge", "code", 0.6) == budget.SPENT
    # A new day resets the daily caps but not the all-time total.
    data = json.loads(ledger._path("spend").read_text(encoding="utf-8"))
    data["day"] = "2000-01-01"
    ledger._path("spend").write_text(json.dumps(data), encoding="utf-8")
    assert budget.status("judge", "code")["spent_today"] == 0
    assert budget.check("judge", "code", 0.6) == budget.SPENT
    spend("judge", "code", 0.6)
    with pytest.raises(budget.BudgetExceeded):
        budget.guard()
