"""The spend totals survive restarts when kept in MongoDB, and the caps fail closed."""

import pytest

from roomfit import budget, ledger, preview


class FakeCollection:
    """Enough of a pymongo collection for the ledger: one dict that outlives 'restarts'."""

    def __init__(self):
        self.docs = {}
        self.down = False

    def find_one(self, query):
        if self.down:
            raise ConnectionError("cluster unreachable")
        doc = self.docs.get(query["_id"])
        return dict(doc) if doc else None

    def replace_one(self, query, doc, upsert=False):
        if self.down:
            raise ConnectionError("cluster unreachable")
        self.docs[query["_id"]] = dict(doc)


@pytest.fixture
def mongo(monkeypatch):
    col = FakeCollection()
    monkeypatch.setenv("ROOMFIT_LEDGER_URI", "mongodb+srv://test")
    monkeypatch.setattr(ledger, "_collection", lambda: col)
    return col


def restart():
    """What a host restart does to RoomFit: in-memory state is gone (files too, on Spaces)."""
    budget._unsaved.clear()
    preview._unsaved.clear()


def test_totals_live_in_the_database_not_on_disk(mongo):
    with budget.spending_as("visitor-a", "public"):
        budget.add(0.2)
    assert "spend" in mongo.docs
    from roomfit.config import get_settings
    assert not (get_settings().data_dir / "spend.json").exists()
    assert ledger.backend() == "mongodb"


def test_all_time_cap_holds_after_a_restart(mongo, monkeypatch):
    monkeypatch.setenv("ROOMFIT_TOTAL_CAP_USD", "1.0")
    monkeypatch.setenv("ROOMFIT_DAILY_CAP_USD", "100")
    with budget.spending_as(None, "code"):
        budget.add(0.99)
    restart()
    assert budget.check(None, "code", 0.05) == budget.SPENT
    with budget.spending_as(None, "code"):
        budget.add(0.02)
    restart()
    with pytest.raises(budget.BudgetExceeded):
        budget.guard()


def test_visitor_share_holds_after_a_restart(mongo, monkeypatch):
    monkeypatch.setenv("ROOMFIT_VISITOR_CAP_USD", "0.30")
    with budget.spending_as("visitor-a", "public"):
        budget.add(0.31)
    restart()
    assert budget.check("visitor-a", "public", 0.0) == budget.VISITOR_DONE
    assert budget.check("visitor-b", "public", 0.0) is None


def test_unreachable_database_stops_spending(mongo):
    mongo.down = True
    assert budget.check("visitor-a", "public", 0.0) == budget.UNAVAILABLE
    with pytest.raises(budget.BudgetExceeded):
        budget.guard()
    assert budget.status("visitor-a", "public")["blocked"] == budget.UNAVAILABLE
    assert preview.blocked("visitor-a", "public") is not None


def test_cost_that_could_not_be_saved_is_kept_and_saved_later(mongo):
    mongo.down = True
    with budget.spending_as("visitor-a", "public"):
        budget.add(0.25)  # the call already happened; its cost must not be lost
    with pytest.raises(budget.BudgetExceeded):
        budget.guard()  # nothing new starts while a cost is unsaved
    mongo.down = False
    budget.guard()  # saves the waiting cost, then allows the call
    assert budget.status("visitor-a", "public")["your_spend_today"] == 0.25


def test_pictures_count_survives_a_restart(mongo, monkeypatch):
    monkeypatch.setenv("ROOMFIT_PICTURES_PER_VISITOR", "1")
    preview._record("visitor-a", 0.07)
    restart()
    assert preview.blocked("visitor-a", "public") is not None
    assert preview.blocked("visitor-b", "public") is None
