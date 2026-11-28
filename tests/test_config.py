import os

from roomfit.config import _load_dotenv


def test_dotenv_strips_inline_comments_and_quotes(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text('A_ONE=123   # my chat id\nA_TWO="x # not a comment"\n# A_THREE=no\n', encoding="utf-8")
    for k in ("A_ONE", "A_TWO", "A_THREE"):
        monkeypatch.delenv(k, raising=False)
    _load_dotenv(f)
    assert os.environ["A_ONE"] == "123"
    assert os.environ["A_TWO"] == "x # not a comment"
    assert "A_THREE" not in os.environ
