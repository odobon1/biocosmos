"""
python -m pytest tests/unit/test_cid2commons.py
"""

import threading

import pytest

from preprocessing.common import cid2commons


class _Resp:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict:
        return self._payload


class _Session:
    """
    Canned GBIF: species/match answers `match`; a name record's vernacularNames answers its entry of
    `vernaculars` (record key -> names; none for a record without an entry); any species' synonyms answers
    `synonyms`.
    """

    def __init__(self, match: dict, vernaculars: dict[int, list[dict]], synonyms: list[dict] | None = None) -> None:
        self.match = match
        self.vernaculars = vernaculars
        self.synonyms = synonyms or []
        self.urls: list[str] = []
        self.params: list[dict | None] = []

    def get(self, url: str, params: dict | None = None, timeout: int | None = None) -> _Resp:
        self.urls.append(url)
        self.params.append(params)
        if url.endswith("/species/match"):
            return _Resp(self.match)
        if url.endswith("/synonyms"):
            return _Resp({"results": self.synonyms})
        return _Resp({"results": self.vernaculars.get(int(url.split("/")[-2]), [])})


def _common_name(monkeypatch: pytest.MonkeyPatch, session: _Session) -> str | None:
    monkeypatch.setattr(cid2commons, "_get_thread_session", lambda thread_local, max_workers: session)
    return cid2commons._gbif_common_name("danaus plexippus", thread_local=threading.local(), max_workers=1)


def test_species_rank_match_returns_most_used_english_vernacular(monkeypatch: pytest.MonkeyPatch) -> None:
    # GBIF lists one record per source, sorted by name across every language: the first English name listed
    # ("Milkweed") is not the one most sources use
    session = _Session(
        {"usageKey": 5133088, "speciesKey": 5133088, "rank": "SPECIES", "matchType": "EXACT"},
        {5133088: [
            {"vernacularName": "Milkweed", "language": "eng"},
            {"vernacularName": "Monarch", "language": "eng"},
            {"vernacularName": "Monarch", "language": "eng"},
            {"vernacularName": "Monarque", "language": "fra"},
            {"vernacularName": "Monarque", "language": "fra"},
            {"vernacularName": "Monarque", "language": "fra"},
        ]},
    )

    assert _common_name(monkeypatch, session) == "Monarch"
    # the whole list is asked for, not GBIF's default first page of 20 records
    assert session.params[1] == {"limit": 1000}
    # the matched record has a name: the species' other name records are not looked at
    assert session.urls == [
        "https://api.gbif.org/v1/species/match",
        "https://api.gbif.org/v1/species/5133088/vernacularNames",
    ]


def test_name_record_without_a_common_name_takes_the_species_other_records(monkeypatch: pytest.MonkeyPatch) -> None:
    # GBIF keeps vernacular names per name record. The directory's name (record 10, a synonym) has no English
    # one, so the species' other records are pooled: the accepted species (20) and its species-rank synonyms
    # (30). The name most of their sources use wins; a subspecies' name (40) is not the species' name.
    session = _Session(
        {"usageKey": 10, "speciesKey": 20, "rank": "SPECIES", "matchType": "EXACT"},
        {
            10: [{"vernacularName": "Schwarzer Zipfelfalter", "language": "deu"}],
            20: [{"vernacularName": "Sloe Hairstreak", "language": "eng"}],
            30: [{"vernacularName": "Black Hairstreak", "language": "eng"}] * 2,
            40: [{"vernacularName": "Eastern Black Hairstreak", "language": "eng"}] * 3,
        },
        synonyms=[
            {"key": 10, "rank": "SPECIES"},
            {"key": 30, "rank": "SPECIES"},
            {"key": 40, "rank": "SUBSPECIES"},
        ],
    )

    assert _common_name(monkeypatch, session) == "Black Hairstreak"
    assert session.urls == [
        "https://api.gbif.org/v1/species/match",
        "https://api.gbif.org/v1/species/10/vernacularNames",
        "https://api.gbif.org/v1/species/20/synonyms",
        "https://api.gbif.org/v1/species/20/vernacularNames",
        "https://api.gbif.org/v1/species/30/vernacularNames",
    ]


def test_species_without_a_common_name_under_any_record_has_none(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _Session(
        {"usageKey": 20, "speciesKey": 20, "rank": "SPECIES", "matchType": "EXACT"},
        {30: [{"vernacularName": "Monarque", "language": "fra"}]},
        synonyms=[{"key": 30, "rank": "SPECIES"}],
    )

    assert _common_name(monkeypatch, session) is None


def test_higher_rank_match_has_no_common_name(monkeypatch: pytest.MonkeyPatch) -> None:
    # GBIF falls back to the nearest rank it can place an unresolved name in -- as far up as the kingdom,
    # whose vernacular ("Animals") is not the species' common name
    session = _Session(
        {"usageKey": 1, "rank": "KINGDOM", "matchType": "HIGHERRANK"},
        {1: [{"vernacularName": "Animals", "language": "eng"}]},
    )

    assert _common_name(monkeypatch, session) is None
    assert session.urls == ["https://api.gbif.org/v1/species/match"]  # no vernacular lookup for it


def test_fuzzy_match_has_no_common_name(monkeypatch: pytest.MonkeyPatch) -> None:
    # GBIF matches a name it does not hold onto the nearest spelling it does hold, which may be another
    # species: the butterfly "pieris pallida" lands on the shrub Pieris polita (a synonym of Pieris japonica),
    # whose vernacular is not the butterfly's common name
    session = _Session(
        {"usageKey": 5684834, "speciesKey": 2882631, "rank": "SPECIES", "matchType": "FUZZY"},
        {
            5684834: [{"vernacularName": "Japanese pieris", "language": "eng"}],
            2882631: [{"vernacularName": "Japanese pieris", "language": "eng"}],
        },
    )

    assert _common_name(monkeypatch, session) is None
    assert session.urls == ["https://api.gbif.org/v1/species/match"]  # no vernacular lookup for it


def test_failed_lookup_fails_the_build(monkeypatch: pytest.MonkeyPatch) -> None:
    # A lookup GBIF does not answer is not a class without a common name: it stops the build, naming the class
    def lookup(scientific_name, **kwargs):
        if scientific_name == "colias hyale":
            raise ConnectionError("GBIF is down")
        return "Monarch"

    monkeypatch.setattr(cid2commons, "_gbif_common_name", lookup)

    with pytest.raises(RuntimeError, match="colias_hyale"):
        cid2commons.build_cids2commons(["danaus_plexippus", "colias_hyale"], max_workers=1)
