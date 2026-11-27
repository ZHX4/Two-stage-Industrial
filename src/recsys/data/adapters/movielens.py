"""MovieLens adapters. Each version has its own format; only ml-1m exists so far.

ml-1m facts (from the dataset's own README, re-verified against the archive):
``::`` delimiter, no header, ``movies.dat`` is ISO-8859-1 (not UTF-8), whole-star
ratings 1-5, Unix-second timestamps, zip codes must stay strings.
Other versions (100k, 10m, 20m, 25m, 32m) use different layouts and get their own
adapter classes after their READMEs are inspected.
"""

from __future__ import annotations

import hashlib
import io
import logging
import zipfile
from pathlib import Path

import pandas as pd

from recsys.data.adapters.base import DatasetAdapter, register
from recsys.data.schema import (
    EVENT, ITEM, TIME, USER, VALUE, DataValidationError, DatasetBundle, validate_interactions,
)

log = logging.getLogger(__name__)

# Published/verified ml-1m integrity numbers (README + inspection of the archive).
ML1M_EXPECTED = {"ratings": 1_000_209, "users": 6_040, "rated_items": 3_706, "catalogue_items": 3_883}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@register("ml-1m")
class MovieLens1MAdapter(DatasetAdapter):
    """Adapter for ``ml-1m`` given either the extracted directory or ``ml-1m.zip``."""

    name = "movielens"
    version = "ml-1m"
    _FILES = ("ratings.dat", "movies.dat", "users.dat")

    def _read_member(self, filename: str) -> bytes:
        """Return raw bytes of one dataset file from a directory or a zip archive."""
        if self.source.is_dir():
            for candidate in (self.source / filename, self.source / "ml-1m" / filename):
                if candidate.is_file():
                    return candidate.read_bytes()
            raise FileNotFoundError(f"{filename} not found under {self.source}")
        if self.source.is_file() and zipfile.is_zipfile(self.source):
            with zipfile.ZipFile(self.source) as zf:
                names = {Path(n).name: n for n in zf.namelist() if not n.endswith("/")}
                if filename not in names:
                    raise FileNotFoundError(f"{filename} not in archive {self.source}")
                return zf.read(names[filename])
        raise FileNotFoundError(f"source is neither a directory nor a zip archive: {self.source}")

    def load(self) -> DatasetBundle:
        """Parse ratings/movies/users, validate integrity and return the bundle."""
        raw = {f: self._read_member(f) for f in self._FILES}
        provenance = {
            "source": str(self.source),
            "files": {f: {"bytes": len(b), "sha256": _sha256(b)} for f, b in raw.items()},
            "encodings": {"ratings.dat": "ascii", "users.dat": "ascii", "movies.dat": "iso-8859-1"},
            "delimiter": "::",
            "license_notes": "GroupLens ml-1m: research use only, cite Harper & Konstan 2015, no redistribution.",
        }
        if self.source.is_file():
            provenance["archive_sha256"] = hashlib.sha256(self.source.read_bytes()).hexdigest()

        # ratings: purely numeric, so '::' -> tab is safe and allows the fast C parser.
        text = raw["ratings.dat"].decode("ascii").replace("::", "\t")
        r = pd.read_csv(
            io.StringIO(text), sep="\t", header=None, names=["u", "i", "r", "t"],
            dtype={"u": "int64", "i": "int64", "r": "float64", "t": "int64"},
        )
        n_lines = raw["ratings.dat"].count(b"\n")
        if len(r) != n_lines:
            raise DataValidationError(f"ratings.dat: parsed {len(r)} rows but file has {n_lines} lines")

        interactions = pd.DataFrame({
            USER: r["u"], ITEM: r["i"], EVENT: "rating", VALUE: r["r"], TIME: r["t"],
            "dataset_version": self.version,
        })

        # movies: Latin-1, titles are free text -> python engine, no header.
        movies = pd.read_csv(
            io.StringIO(raw["movies.dat"].decode("iso-8859-1")), sep="::", engine="python",
            header=None, names=[ITEM, "title", "genres"], dtype={ITEM: "int64"},
        )
        # users: zip code MUST remain a string (leading zeros, non-numeric Canadian codes).
        users = pd.read_csv(
            io.StringIO(raw["users.dat"].decode("ascii")), sep="::", engine="python", header=None,
            names=[USER, "gender", "age", "occupation", "zip_code"],
            dtype={USER: "int64", "gender": "str", "age": "int64", "occupation": "int64", "zip_code": "str"},
        )

        self._validate(interactions, movies, users)
        provenance["stats"] = self.stats(interactions, movies, users)
        return DatasetBundle(self.name, self.version, interactions, movies, users, provenance)

    @staticmethod
    def stats(inter: pd.DataFrame, movies: pd.DataFrame, users: pd.DataFrame) -> dict:
        """Basic verified counts used for provenance and the dataset inventory."""
        return {
            "ratings": int(len(inter)),
            "users": int(inter[USER].nunique()),
            "rated_items": int(inter[ITEM].nunique()),
            "catalogue_items": int(len(movies)),
            "unrated_catalogue_items": int(len(set(movies[ITEM]) - set(inter[ITEM]))),
            "min_user_id": int(inter[USER].min()), "max_user_id": int(inter[USER].max()),
            "min_item_id": int(inter[ITEM].min()), "max_item_id": int(inter[ITEM].max()),
            "item_ids_contiguous": bool(movies[ITEM].max() == len(movies)),
            "min_ratings_per_user": int(inter.groupby(USER).size().min()),
            "timestamp_min": int(inter[TIME].min()), "timestamp_max": int(inter[TIME].max()),
            "rating_counts": {int(k): int(v) for k, v in inter[VALUE].value_counts().sort_index().items()},
            "fraction_rating_ge_4": float((inter[VALUE] >= 4).mean()),
        }

    @staticmethod
    def _validate(inter: pd.DataFrame, movies: pd.DataFrame, users: pd.DataFrame) -> None:
        """Raise :class:`DataValidationError` on any integrity violation."""
        validate_interactions(inter)
        if inter.duplicated([USER, ITEM]).any():
            raise DataValidationError("duplicate (user, item) ratings found")
        if not set(inter[VALUE].unique()) <= {1.0, 2.0, 3.0, 4.0, 5.0}:
            raise DataValidationError("ratings outside whole-star range 1..5")
        if movies[ITEM].duplicated().any() or users[USER].duplicated().any():
            raise DataValidationError("duplicate ids in movies.dat or users.dat")
        if not set(inter[ITEM]) <= set(movies[ITEM]):
            raise DataValidationError("ratings reference movies absent from movies.dat")
        if not set(inter[USER]) <= set(users[USER]):
            raise DataValidationError("ratings reference users absent from users.dat")
        got = MovieLens1MAdapter.stats(inter, movies, users)
        for key, expected in ML1M_EXPECTED.items():
            if got[key] != expected:
                raise DataValidationError(f"ml-1m integrity: {key}={got[key]} but expected {expected}")
        if got["min_ratings_per_user"] < 20:
            raise DataValidationError("README promises >=20 ratings per user; violated")
        log.info("ml-1m validated: %s", {k: got[k] for k in ML1M_EXPECTED})
