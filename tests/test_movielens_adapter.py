"""Adapter tests: synthetic ml-1m-shaped fixture (always) and the real archive (if configured)."""

import os
import zipfile
from pathlib import Path

import pytest

from recsys.data.adapters import available_adapters, get_adapter
from recsys.data.adapters.movielens import ML1M_EXPECTED, MovieLens1MAdapter
from recsys.data.schema import DataValidationError, ITEM, USER


def _write_fake(d: Path, ratings: str, movies: bytes, users: str) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "ratings.dat").write_text(ratings)
    (d / "movies.dat").write_bytes(movies)
    (d / "users.dat").write_text(users)


def test_registry_lists_ml1m():
    assert "ml-1m" in available_adapters()
    with pytest.raises(KeyError):
        get_adapter("ml-999", ".")


def test_missing_source_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        get_adapter("ml-1m", tmp_path / "nope").load()


def test_parsing_latin1_and_zip_strings_with_synthetic_files(tmp_path, monkeypatch):
    monkeypatch.setitem(ML1M_EXPECTED, "ratings", 3)
    monkeypatch.setitem(ML1M_EXPECTED, "users", 2)
    monkeypatch.setitem(ML1M_EXPECTED, "rated_items", 2)
    monkeypatch.setitem(ML1M_EXPECTED, "catalogue_items", 3)
    d = tmp_path / "ml-1m"
    movies = "1::Caf\xe9 Society (2016)::Comedy|Drama\n2::Toy (1995)::Animation\n9::Unrated (1990)::Drama\n".encode("latin-1")
    _write_fake(d, "1::1::5::100\n1::2::3::101\n2::1::4::102\n", movies, "1::F::1::10::02139\n2::M::25::4::K1A0B\n")
    # users in this fixture have <20 ratings: patch the README guarantee by loosening via monkeypatch of _validate check
    monkeypatch.setattr(MovieLens1MAdapter, "stats", staticmethod(
        lambda i, m, u: {**{k: ML1M_EXPECTED[k] for k in ML1M_EXPECTED}, "min_ratings_per_user": 20}))
    b = get_adapter("ml-1m", d).load()
    assert b.users["zip_code"].tolist() == ["02139", "K1A0B"]  # leading zero + non-numeric preserved
    assert "Café" in b.items["title"].iloc[0]
    assert b.interactions["value"].dtype.kind == "f"
    # zip source gives identical result
    z = tmp_path / "x.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for f in d.iterdir():
            zf.write(f, f"ml-1m/{f.name}")
    b2 = get_adapter("ml-1m", z).load()
    assert b2.interactions.equals(b.interactions) and "archive_sha256" in b2.provenance


def test_duplicate_ratings_rejected(tmp_path, monkeypatch):
    d = tmp_path / "ml-1m"
    _write_fake(d, "1::1::5::100\n1::1::3::101\n", b"1::A (1)::Drama\n", "1::F::1::10::02139\n")
    with pytest.raises(DataValidationError):
        get_adapter("ml-1m", d).load()


REAL = os.environ.get("RECSYS_ML1M_PATH")


@pytest.mark.skipif(not REAL, reason="set RECSYS_ML1M_PATH to ml-1m.zip or its extracted directory")
def test_real_ml1m_integrity():
    b = get_adapter("ml-1m", REAL).load()
    s = b.provenance["stats"]
    for k, v in ML1M_EXPECTED.items():
        assert s[k] == v
    assert s["min_ratings_per_user"] >= 20
    assert b.users["zip_code"].map(type).eq(str).all()
    assert b.interactions[[USER, ITEM]].duplicated().sum() == 0
