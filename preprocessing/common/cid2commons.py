from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from typing import Dict, Iterable

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from tqdm import tqdm


def _make_session(max_workers: int) -> requests.Session:
    session = requests.Session()

    retry = Retry(
        total=5,
        backoff_factor=0.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=max_workers, pool_maxsize=max_workers)
    session.mount("http://", adapter)
    session.mount("https://", adapter)

    session.headers.update({
        "User-Agent": "biocosmos-common-name-fetcher/1.0"
    })
    return session

def _get_thread_session(thread_local: threading.local, max_workers: int) -> requests.Session:
    if not hasattr(thread_local, "session"):
        thread_local.session = _make_session(max_workers)
    return thread_local.session

def _gbif_vernacular_names(session: requests.Session, key: int, lang: str, timeout: int) -> list[str]:
    """The vernacular names in `lang` of one GBIF name record, one per source."""
    # the whole list: GBIF pages it 20 records at a time by default, sorted by name across every language, so the
    # first page of a widely named species holds few of its names in `lang`, if any
    r = session.get(
        f"https://api.gbif.org/v1/species/{key}/vernacularNames",
        params={"limit": 1000},
        timeout=timeout,
    )
    r.raise_for_status()

    names = [
        (x.get("vernacularName") or "").strip()
        for x in r.json().get("results", [])
        if (x.get("language") or "").lower() == lang.lower()
    ]
    return [name for name in names if name]

def _gbif_common_name(
    scientific_name: str,
    thread_local: threading.local,
    max_workers: int,
    lang: str = "eng",
    timeout: int = 10,
) -> str | None:
    session = _get_thread_session(thread_local, max_workers)

    r1 = session.get(
        "https://api.gbif.org/v1/species/match",
        params={"name": scientific_name},
        timeout=timeout,
    )
    r1.raise_for_status()
    m = r1.json()

    # Only an exact species-rank match carries the species' own common name. GBIF matches a name it can't resolve
    # at the nearest rank it can place it in (as far up as the kingdom, vernacular "Animals"), and one it does
    # not hold onto the nearest spelling it does hold, which may be another species (the butterfly "pieris
    # pallida" lands on the shrub Pieris polita, "Japanese pieris")
    if m.get("rank") != "SPECIES" or m.get("matchType") != "EXACT":
        return None

    key = m.get("usageKey") or m.get("speciesKey") or m.get("acceptedUsageKey")
    if not key:
        return None

    names = _gbif_vernacular_names(session, key, lang, timeout)

    species_key = m.get("speciesKey")
    if not names and species_key:
        # GBIF keeps vernacular names per name record, and a species' records do not share them: the name
        # matched may have none while the species has one under another of its names. Those records are the
        # accepted species and its species-rank synonyms (a subspecies' vernacular is not the species').
        r2 = session.get(
            f"https://api.gbif.org/v1/species/{species_key}/synonyms",
            params={"limit": 1000},
            timeout=timeout,
        )
        r2.raise_for_status()
        other_keys = [species_key] + [x["key"] for x in r2.json().get("results", []) if x.get("rank") == "SPECIES"]
        names = [
            name
            for other_key in other_keys
            if other_key != key
            for name in _gbif_vernacular_names(session, other_key, lang, timeout)
        ]

    if not names:
        return None

    # one record per source: the name most sources use (the first listed on a tie)
    return Counter(names).most_common(1)[0][0]

def build_cids2commons(
    cids: Iterable[str],
    *,
    max_workers: int = 16,
    lang: str = "eng",
    timeout: int = 10,
    progress_desc: str = "Retrieving Common Names",
) -> Dict[str, str | None]:
    cids = sorted(cids)
    cids2commons: Dict[str, str | None] = {}
    thread_local = threading.local()

    def fetch_one(cid: str) -> tuple[str, str | None]:
        scientific_name = cid.replace("_", " ")
        try:
            common = _gbif_common_name(
                scientific_name,
                thread_local=thread_local,
                max_workers=max_workers,
                lang=lang,
                timeout=timeout,
            )
            return cid, common
        except Exception as exc:
            # a lookup the session's retries could not get through is not a class without a common name
            raise RuntimeError(f"GBIF lookup failed for {cid}") from exc

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_one, cid): cid for cid in cids}
        try:
            for future in tqdm(as_completed(futures), total=len(futures), desc=progress_desc):
                cid, common = future.result()
                cids2commons[cid] = common
        finally:
            # a failed lookup fails the step: the ones still queued behind it are not run
            executor.shutdown(cancel_futures=True)

    return cids2commons
