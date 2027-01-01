import pytest

from roomfit.room import Opening, Room, RoomObject


@pytest.fixture
def bedroom() -> Room:
    """A 360 x 400 cm bedroom: door on the south wall, window on the north wall."""
    return Room(
        name="Test bedroom",
        width=360,
        depth=400,
        height=250,
        openings=[
            Opening(id="door", kind="door", wall="south", offset=20, width=85, height=205),
            Opening(id="win", kind="window", wall="north", offset=120, width=120, height=120, sill=90),
        ],
        objects=[
            RoomObject(id="bed", name="Queen bed", category="bed", x=100, y=197, w=160, d=203, h=55),
            RoomObject(id="ns", name="Nightstand", category="nightstand", x=50, y=355, w=45, d=45, h=60),
            RoomObject(id="wardrobe", name="Wardrobe", category="wardrobe", x=300, y=0, w=60, d=120,
                       h=200, facing="west"),
            RoomObject(id="chair", name="Armchair", category="chair", x=10, y=120, w=70, d=70, h=90),
        ],
    ).sanitize()


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path, monkeypatch):
    """Every test gets its own DATA_DIR so nothing touches ./data."""
    from roomfit import config

    from roomfit import budget, ledger, preview

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("ROOMFIT_LEDGER_URI", raising=False)  # spend totals go to files in tests
    config.get_settings.cache_clear()
    ledger._collection.cache_clear()
    budget._unsaved.clear()
    preview._unsaved.clear()
    yield
    config.get_settings.cache_clear()
    getattr(ledger._collection, "cache_clear", lambda: None)()  # a test may have swapped it out
