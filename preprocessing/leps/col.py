"""
python -m preprocessing.leps.col

Creates:
data/leps/col_names.csv

The Catalogue of Life is the ground truth for the taxonomy of the dataset: which names are one species, what
that species is called, and its family, subfamily, tribe and genus. This module pins one release of it and
keeps its answer for every name the dataset and the trees use, so that the pipeline reads a saved table and a
later run cannot be changed by a service that has moved on.

The table has one row per name -- an image directory's (all its parts), a name a specimen record is read under
(record_adjustments.csv), a tree tip's, a name the reviewed lists use (name_adjustments.py), and the genus of
each:

- `col_usage`, `col_id`, `col_status`: the name the release matched, with its author; that name's id in the
  release; and its status there.
- `species`, `species_id`: the accepted species the name belongs to, as genus_epithet, and its id in the
  release. A synonym goes to its accepted name, and a subspecies (or a synonym of one) to the species it
  belongs to: classes are species. Empty for a genus, and where the release does not hold the name (see
  resolve).
- `family`, `subfamily`, `tribe`: the release's classification of that species; in a genus' row, of the genus,
  which is what a name of that genus has where the release does not hold the name itself.

The ids say which entry of the release a row is, where a name and its author do not (it holds two authors'
names of one spelling): https://www.checklistbank.org/dataset/<COL_RELEASE>/taxon/<id>. The pipeline reads
neither id.

Building the table needs the network (ChecklistBank's API, about a quarter of an hour); the pipeline does not.
"""
from concurrent.futures import ThreadPoolExecutor
import re
import threading
from typing import Dict, List, Optional, Set

import pandas as pd
import requests
from tqdm import tqdm

from utils.paths import paths
from preprocessing.leps.name_adjustments import (
    CID_TO_TIP_ADJUSTMENTS,
    COL_ANOTHER_TAXON,
    COL_EXCEPTIONS,
    COL_GENUS_RANKS,
    NAME_ALIASES,
)

import pdb


# the release, by ChecklistBank's dataset key: Catalogue of Life 2026-10-16 XR, the eXtended Release, which is
# the taxonomy GBIF now runs on (doi:10.48580/dgzlf)
COL_RELEASE = 316691

FPATH_COL_NAMES = paths["data"]["leps"] / "col_names.csv"

RANKS = ["family", "subfamily", "tribe"]
STATUSES_ACCEPTED = ("accepted", "provisionally accepted")


def name_parts(name: str) -> List[str]:
    """The lowercase parts of a scientific name, without a subgenus in brackets or an author: genus, epithets."""
    words = re.sub(r"\(.*?\)", " ", name).split()
    parts = [words[0].lower()]
    for word in words[1:]:
        if not re.fullmatch(r"[a-z-]+", word):
            break
        parts.append(word)
    return parts

def match(name: str, session: requests.Session) -> Dict:
    """The release's answer for a name the dataset uses (genus_epithet, or with more parts)."""
    r = session.get(
        f"https://api.checklistbank.org/dataset/{COL_RELEASE}/match/nameusage",
        params={"q": name.replace("_", " ").capitalize(), "verbose": "true"},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()

def resolve(name: str, answer: Dict) -> Dict[str, str]:
    """
    The table's row for a name, from the release's answer for it.

    The release holds a name where it matches a name of that spelling, as an accepted name or a synonym, at
    species rank or below. The name's species is then the accepted species on the matched name's classification:
    itself, the species it is a synonym of, or the species its subspecies belongs to. A name of three parts
    that the release holds only the first two of is that species' too. The row has that species'
    classification.

    A genus (a name of one part) is held where the release matches a genus of that spelling; its row has the
    genus' classification, and no species.

    It does not hold a name -- the row is left empty but for what it matched -- where it matches
    - nothing, or the genus alone;
    - a name spelled another way: its matcher takes spellings a letter or two apart for one name, which joins
      different species (archaeoprepona_demophoon / demophon, boloria_selenis / selene). The reviewed list
      says which spellings are one name;
    - several names it cannot choose between, or one it marks as an ambiguous synonym or as misapplied;
    - a name outside Lepidoptera: another animal's or a plant's name of that spelling (its Sallya is a fossil
      snail's genus), or a butterfly it has hung under one (Capys, under a genus of bugs).
    """
    row = {"name": name, "col_usage": "", "col_id": "", "col_status": "", "species": "", "species_id": "", **{rank: "" for rank in RANKS}}
    usage = answer.get("usage")
    if usage is None:
        return row
    row["col_usage"] = f"{usage['name']} {usage.get('authorship') or ''}".strip()
    row["col_id"] = usage["id"]
    row["col_status"] = usage["status"]

    # the matched name's taxon and everything above it, nearest first
    taxa = ([usage] if usage["status"] in STATUSES_ACCEPTED else []) + usage.get("classification", [])
    if not any(taxon["rank"] == "order" and taxon["name"] == "Lepidoptera" for taxon in taxa):
        return row
    held = name_parts(usage["name"])
    if (
        held != name.split("_")[:len(held)]
        or answer["type"] == "ambiguous"
        or usage["status"] not in STATUSES_ACCEPTED + ("synonym",)
    ):
        return row
    if "_" in name:
        species = next((taxon for taxon in taxa if taxon["rank"] == "species"), None)
        if len(held) < 2 or species is None:
            return row
        row["species"] = "_".join(name_parts(species["name"])[:2])
        row["species_id"] = species["id"]
    elif usage["rank"] != "genus":
        return row

    for rank in RANKS:
        taxon = next((taxon for taxon in taxa if taxon["rank"] == rank), None)
        if taxon is not None:
            row[rank] = name_parts(taxon["name"])[0]
    return row

def dataset_names() -> Set[str]:
    """Every name the pipeline asks the table for."""
    from preprocessing.leps.phylo import build_tree_leps, build_tree_nymph
    from preprocessing.leps.species_ids import FPATH_RECORD_ADJUSTMENTS

    names = set(pd.read_csv(paths["csv"]["leps"]["imgs"], usecols=["mask_path"]).mask_path.str.strip().str.split("/").str[-2])
    names |= set(pd.read_csv(FPATH_RECORD_ADJUSTMENTS, usecols=["read_as"], dtype=str).read_as.dropna())
    for tree in (build_tree_leps(), build_tree_nymph()):
        names |= {tip.name for tip in tree.get_terminals()}
    for reviewed in (NAME_ALIASES, COL_EXCEPTIONS):
        names |= set(reviewed) | set(reviewed.values())
    names |= set(CID_TO_TIP_ADJUSTMENTS)
    # a name of three parts falls back on the species of its first two, and a name the release does not hold
    # on its genus for a classification
    names |= {"_".join(name.split("_")[:2]) for name in names}
    names |= {name.split("_")[0] for name in names}
    return names

def main() -> None:
    print("Resolving names against the Catalogue of Life...")
    names = sorted(dataset_names())
    thread_local = threading.local()

    def fetch(name: str) -> Dict[str, str]:
        if not hasattr(thread_local, "session"):
            thread_local.session = requests.Session()
            thread_local.session.headers.update({"Accept": "application/json", "User-Agent": "taxon-name-resolver/1.0"})
        return resolve(name, match(name, thread_local.session))

    with ThreadPoolExecutor(max_workers=4) as executor:
        rows = list(tqdm(executor.map(fetch, names), total=len(names), desc="Resolving names"))

    pd.DataFrame(rows).to_csv(FPATH_COL_NAMES, index=False)
    print(f"Catalogue of Life names complete: {sum(bool(row['species']) for row in rows):,} of {len(rows):,} names held as a species")

def load_col() -> Dict[str, Dict[str, Optional[str]]]:
    """
    The table as the pipeline reads it, {name: {"species", "family", "subfamily", "tribe"}}, None for what the
    release lacks. A name whose entry in the release is another taxon's is a name it does not hold
    (name_adjustments.COL_ANOTHER_TAXON). An accepted species no name of the table is spelled as is added
    under its own name, so that every species species_of gives has an entry.
    """
    df = pd.read_csv(FPATH_COL_NAMES, dtype=str, keep_default_na=False)
    col = {
        row["name"]: {key: row[key] or None for key in ["species"] + RANKS}
        for row in df.to_dict("records")
    }
    for name in COL_ANOTHER_TAXON:
        col[name] = dict.fromkeys(["species"] + RANKS)
    for entry in list(col.values()):
        if entry["species"] is not None:
            col.setdefault(entry["species"], entry)
    return col

def species_of(name: str, col: Dict[str, Dict[str, Optional[str]]]) -> str:
    """
    The species a name is, as genus_epithet: the class of an image that comes with that name, and of a tree tip
    labelled with it. `col` is the table (load_col); a name it lacks fails, and the table has to be rebuilt.

    1. A name the reviewed list knows the release not to settle is read as the name the list gives
       (name_adjustments.NAME_ALIASES).
    2. The name is the accepted species the release holds it under: a synonym goes to its accepted name, a
       subspecies to its species. A species the dataset does not take over as the release has it goes by the
       name the reviewed list keeps (name_adjustments.COL_EXCEPTIONS).
    3. A name the release does not hold stands as it is, at species level: the species of its first two
       parts, read the same way.

    A name is asked whole, so a subspecies goes where the release has it, which may be another species than
    its first two parts name: heliconius_erato_petiverana is the species heliconius_petiveranus there, and
    plebejus_anna_ricei a subspecies of plebejus_scudderii.
    """
    name = NAME_ALIASES.get(name, name)
    species = col[name]["species"]
    if species is None:
        parts = name.split("_")
        if len(parts) > 2:
            return species_of("_".join(parts[:2]), col)
        species = name
    return COL_EXCEPTIONS.get(species, species)

def taxonomy_of(species: str, col: Dict[str, Dict[str, Optional[str]]]) -> Dict[str, Optional[str]]:
    """
    The family, subfamily, tribe and genus of a species (species_of's). The genus is the first part of the
    species' name: the release hangs some species under a genus of another name than they carry. The other
    three are the release's classification of the species; of its genus, for a name the release does not
    hold; and the reviewed list's, for a genus the release misfiles or gives nothing below the family
    (name_adjustments.COL_GENUS_RANKS). None for what none of them gives.
    """
    genus = species.split("_")[0]
    if genus in COL_GENUS_RANKS:
        return {**dict(zip(RANKS, COL_GENUS_RANKS[genus])), "genus": genus}
    entry = col[species] if col[species]["family"] is not None else col[genus]
    return {**{rank: entry[rank] for rank in RANKS}, "genus": genus}


if __name__ == "__main__":
    main()
