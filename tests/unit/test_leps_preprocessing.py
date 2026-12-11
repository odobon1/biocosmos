"""
python -m pytest tests/unit/test_leps_preprocessing.py
"""

from io import StringIO

from Bio import Phylo
import pandas as pd
import pytest

from preprocessing.common import rank_encs as common_rank_encs
from preprocessing.leps import cids2commons as leps_cids2commons
from preprocessing.leps import class_data as leps_class_data
from preprocessing.leps import col as leps_col
from preprocessing.leps import name_adjustments
from preprocessing.leps import phylo as leps_phylo
from preprocessing.leps import species_ids
from preprocessing.leps import split_gen_utils
from preprocessing.leps import synonyms as leps_synonyms
from utils.utils import load_pickle, save_pickle


def _entry(species=None, family=None, subfamily=None, tribe=None):
    """A row of the Catalogue of Life table (col.load_col)."""
    return {"species": species, "family": family, "subfamily": subfamily, "tribe": tribe}

def _taxon(name, rank, status="accepted"):
    return {"id": name, "name": name, "authorship": None, "rank": rank, "status": status}

def _answer(usage, *classification, kind="exact", order="Lepidoptera"):
    """The release's answer for a name: the name matched, and the taxa above it (its accepted taxon first)."""
    return {"type": kind, "usage": {**usage, "classification": [*classification, _taxon(order, "order")]}}

POLYOMMATUS = [_taxon("Polyommatus", "genus"), _taxon("Polyommatini", "tribe"), _taxon("Polyommatinae", "subfamily"), _taxon("Lycaenidae", "family")]


def test_a_name_the_release_holds_is_its_accepted_species() -> None:
    # An accepted species is itself. A synonym is the species it is a synonym of, and a subspecies -- accepted,
    # or a synonym of one -- the species it belongs to: classes are species. A species the release holds under
    # a subgenus goes by genus and epithet. A name of three parts that the release holds the first two of is
    # that species'. The classification is the species': its family, subfamily and tribe (the genus is in its name).
    rows = {
        "polyommatus_icarus": _answer(_taxon("Polyommatus icarus", "species"), *POLYOMMATUS),
        "boloria_euphrosyne": _answer(
            _taxon("Boloria euphrosyne", "species", "synonym"),
            _taxon("Clossiana euphrosyne", "species"), _taxon("Clossiana", "genus"), _taxon("Nymphalidae", "family"),
        ),
        "polyommatus_icarus_mariscolore": _answer(
            _taxon("Polyommatus icarus mariscolore", "subspecies"), _taxon("Polyommatus icarus", "species"), *POLYOMMATUS,
        ),
        "plebejus_anna_ricei": _answer(
            _taxon("Plebejus anna ricei", "subspecies", "synonym"),
            _taxon("Plebejus scudderii ricei", "subspecies"), _taxon("Plebejus scudderii", "species"), _taxon("Plebejus", "genus"), _taxon("Lycaenidae", "family"),
        ),
        "lycaena_phlaeas_hypophlaeas": _answer(
            _taxon("Lycaena phlaeas hypophlaeas", "subspecies", "synonym"),
            _taxon("Lycaena (Lycaena) hypophlaeas", "species"), _taxon("Lycaena (Lycaena)", "subgenus"), _taxon("Lycaena", "genus"), _taxon("Lycaenidae", "family"),
        ),
        "lycorea_halia_discreta": _answer(
            _taxon("Lycorea halia", "species"), _taxon("Lycorea", "genus"), _taxon("Danaini", "tribe"), _taxon("Nymphalidae", "family"), kind="higherrank",
        ),
    }

    table = {name: leps_col.resolve(name, answer) for name, answer in rows.items()}

    assert {name: row["species"] for name, row in table.items()} == {
        "polyommatus_icarus": "polyommatus_icarus",
        "boloria_euphrosyne": "clossiana_euphrosyne",
        "polyommatus_icarus_mariscolore": "polyommatus_icarus",
        "plebejus_anna_ricei": "plebejus_scudderii",
        "lycaena_phlaeas_hypophlaeas": "lycaena_hypophlaeas",
        "lycorea_halia_discreta": "lycorea_halia",
    }
    assert table["polyommatus_icarus"] == {
        "name": "polyommatus_icarus", "col_usage": "Polyommatus icarus", "col_id": "Polyommatus icarus", "col_status": "accepted",
        "species": "polyommatus_icarus", "species_id": "Polyommatus icarus",
        "family": "lycaenidae", "subfamily": "polyommatinae", "tribe": "polyommatini",
    }
    # the ids are the release's: the matched name's own, and its accepted species'
    assert (table["boloria_euphrosyne"]["col_id"], table["boloria_euphrosyne"]["species_id"]) == ("Boloria euphrosyne", "Clossiana euphrosyne")
    assert (table["boloria_euphrosyne"]["family"], table["boloria_euphrosyne"]["tribe"]) == ("nymphalidae", "")


def test_a_name_the_release_does_not_hold_has_no_species() -> None:
    # The release holds nothing of the name; or its genus alone (the genus has a row of its own, with its
    # classification); or a name spelled another way, which its matcher takes for the name (demophoon and
    # demophon are two species);
    # or it cannot choose between several names, or marks the one it matched as ambiguous or misapplied; or
    # what it matched is no butterfly or moth: a fossil snail's genus of that spelling (Sallya), a butterfly it
    # has hung under a genus of bugs (Capys).
    rows = {
        "notaname_fakeus": {"type": "none", "usage": None},
        "icaricia_acmon": _answer(_taxon("Icaricia", "genus"), _taxon("Lycaenidae", "family"), kind="higherrank"),
        "archaeoprepona_demophoon": _answer(
            _taxon("Archaeoprepona demophon", "species", "synonym"), _taxon("Prepona demophon", "species"), _taxon("Prepona", "genus"), _taxon("Nymphalidae", "family"),
            kind="variant",
        ),
        "pieris_erutae": _answer(_taxon("Pieris erutae", "species"), _taxon("Pieris", "genus"), _taxon("Pieridae", "family"), kind="ambiguous"),
        "melitaea_athalia": _answer(
            _taxon("Melitaea athalia", "species", "ambiguous synonym"), _taxon("Mellicta athalia", "species"), _taxon("Mellicta", "genus"), _taxon("Nymphalidae", "family"),
        ),
        "vanessa_hippomene": _answer(
            _taxon("Vanessa hippomene", "species", "misapplied"), _taxon("Antanartia hippomene", "species"), _taxon("Antanartia", "genus"), _taxon("Nymphalidae", "family"),
        ),
        "sallya_amulia": _answer(_taxon("Sallya", "genus"), _taxon("Pseudophoridae", "family"), kind="higherrank", order="Pleurotomariida"),
        "capys_alpheus": _answer(
            _taxon("Capys alpheus", "species", "provisionally accepted"), _taxon("Capyella", "genus"), _taxon("Berytidae", "family"), order="Hemiptera",
        ),
    }

    table = {name: leps_col.resolve(name, answer) for name, answer in rows.items()}

    assert {name: row["species"] for name, row in table.items()} == {name: "" for name in rows}
    assert {name: row["family"] for name, row in table.items()} == {name: "" for name in rows}

    # a genus: held where the release matches a genus of that spelling, with its classification, a synonym's
    # being that of the genus it is a synonym of; not where what it matched is another group's genus
    genera = {
        "icaricia": _answer(_taxon("Icaricia", "genus"), _taxon("Lycaenidae", "family")),
        "actinote": _answer(_taxon("Actinote", "genus", "synonym"), _taxon("Acraea", "genus"), _taxon("Acraeini", "tribe"), _taxon("Heliconiinae", "subfamily"), _taxon("Nymphalidae", "family")),
        "sallya": _answer(_taxon("Sallya", "genus"), _taxon("Pseudophoridae", "family"), order="Pleurotomariida"),
    }
    table = {name: leps_col.resolve(name, answer) for name, answer in genera.items()}
    assert {name: (row["species"], row["family"], row["subfamily"], row["tribe"]) for name, row in table.items()} == {
        "icaricia": ("", "lycaenidae", "", ""),
        "actinote": ("", "nymphalidae", "heliconiinae", "acraeini"),
        "sallya": ("", "", "", ""),
    }


def test_the_species_of_a_name_is_the_release_s_unless_the_reviewed_lists_say(monkeypatch: pytest.MonkeyPatch) -> None:
    col = {
        "clossiana_euphrosyne": _entry("clossiana_euphrosyne"),
        "boloria_euphrosyne": _entry("clossiana_euphrosyne"),
        "charaxes_bernadus": _entry(),
        "charaxes_bernardus": _entry("charaxes_bernardus"),
        "mitoura_thornei": _entry(),
        "plebejus_acmon": _entry("plebejus_acmoin"),
        "poanes_zabulon": _entry("poanes_zabulon"),
        "lon_zabulon": _entry("lon_zabulon"),
        "pyrgus_albescens": _entry("burnsius_communis"),
        "burnsius_albezens": _entry("burnsius_albezens"),
    }
    monkeypatch.setattr(leps_col, "NAME_ALIASES", {"charaxes_bernadus": "charaxes_bernardus", "pyrgus_albescens": "burnsius_albezens"})
    monkeypatch.setattr(leps_col, "COL_EXCEPTIONS", {"plebejus_acmoin": "plebejus_acmon", "poanes_zabulon": "lon_zabulon"})

    # the release's accepted species, for a name it holds
    assert leps_col.species_of("boloria_euphrosyne", col) == "clossiana_euphrosyne"
    # a name the release does not hold: what the reviewed list says it is, else the name itself
    assert leps_col.species_of("charaxes_bernadus", col) == "charaxes_bernardus"
    assert leps_col.species_of("mitoura_thornei", col) == "mitoura_thornei"
    # a name the museums use for another species than the release files it under
    assert leps_col.species_of("pyrgus_albescens", col) == "burnsius_albezens"
    # a species the dataset does not take over as the release has it: a misspelled accepted name, and one of
    # two accepted names of one species
    assert leps_col.species_of("plebejus_acmon", col) == "plebejus_acmon"
    assert leps_col.species_of("poanes_zabulon", col) == "lon_zabulon"
    # a name the table lacks is not guessed at
    with pytest.raises(KeyError):
        leps_col.species_of("colias_croceus", col)


def test_a_subspecies_goes_where_the_release_has_it(monkeypatch: pytest.MonkeyPatch) -> None:
    col = {
        "heliconius_erato": _entry("heliconius_erato"),
        "heliconius_erato_petiverana": _entry("heliconius_petiveranus"),
        "heliconius_erato_hydara": _entry("heliconius_erato"),
        "heliconius_erato_notaname": _entry(),
        "plebejus_anna_ricei": _entry("plebejus_scudderii"),
        "philotes_battoides": _entry(),
        "philotes_battoides_bernardino": _entry(),
        "troides_aeacus": _entry("troides_aeacus"),
        "troides_aeacus_formosanus": _entry("papilio_castor"),
    }
    monkeypatch.setattr(leps_col, "NAME_ALIASES", {})
    monkeypatch.setattr(leps_col, "COL_EXCEPTIONS", {})

    # a subspecies of the species its first two parts name
    assert leps_col.species_of("heliconius_erato_hydara", col) == "heliconius_erato"
    # one the release holds as a species of its own, or under another species than its first two parts name
    assert leps_col.species_of("heliconius_erato_petiverana", col) == "heliconius_petiveranus"
    assert leps_col.species_of("plebejus_anna_ricei", col) == "plebejus_scudderii"
    # one the release does not hold: the species of its first two parts, held or not
    assert leps_col.species_of("heliconius_erato_notaname", col) == "heliconius_erato"
    assert leps_col.species_of("philotes_battoides_bernardino", col) == "philotes_battoides"

    # the release has confused Troides aeacus formosanus with a subspecies of Papilio castor: read to the
    # letter, the name is that swallowtail's, and it takes the reviewed list to read it as its own species
    assert leps_col.species_of("troides_aeacus_formosanus", col) == "papilio_castor"
    monkeypatch.setattr(leps_col, "NAME_ALIASES", {"troides_aeacus_formosanus": "troides_aeacus"})
    assert leps_col.species_of("troides_aeacus_formosanus", col) == "troides_aeacus"


def test_the_table_is_read_with_the_reviewed_lists_and_answers_for_every_species(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    # - erebia_gorgone: the one name of that spelling in the release is another author's, a synonym of another
    #   species. The reviewed list says so, and the name is one the release does not hold: it has its genus'
    #   classification, as aricoris_gauchoana has, a name the release holds nothing of but the genus.
    # - lethe_appalachia: the accepted species of satyrodes_appalachia, a name no row is spelled as, has an
    #   entry all the same; its family, subfamily and tribe are the release's, its genus the one in its name.
    # - ninguta_schrenkii: the release has it in a family Satyridae. The reviewed list gives the genus'
    #   classification, as it does for icaricia, a genus the release gives a family and nothing below it.
    # - notagenus_fakeus: the release holds nothing of it, and nothing gives it a family.
    rows = [
        ("erebia_gorgone", "Erebia gorgone Herrich-Schäffer, 1844", "synonym", "erebia_montanus", "nymphalidae", "satyrinae", "satyrini"),
        ("erebia", "Erebia Dalman, 1816", "accepted", "", "nymphalidae", "satyrinae", "satyrini"),
        ("aricoris_gauchoana", "Aricoris gauchoanus (Stichel, 1910)", "synonym", "", "", "", ""),
        ("aricoris", "Aricoris Westwood, 1851", "accepted", "", "riodinidae", "riodininae", "nymphidiini"),
        ("satyrodes_appalachia", "Satyrodes appalachia (R. Chermock, 1947)", "synonym", "lethe_appalachia", "nymphalidae", "satyrinae", "elymniini"),
        ("ninguta_schrenkii", "Ninguta schrenkii Menetries", "accepted", "ninguta_schrenkii", "satyridae", "", ""),
        ("icaricia_icarioides", "Icaricia icarioides (Boisduval, 1852)", "accepted", "icaricia_icarioides", "lycaenidae", "", ""),
        ("notagenus_fakeus", "", "", "", "", "", ""),
        ("notagenus", "", "", "", "", "", ""),
    ]
    pd.DataFrame(rows, columns=["name", "col_usage", "col_status", "species", "family", "subfamily", "tribe"]).to_csv(tmp_path / "col_names.csv", index=False)
    monkeypatch.setattr(leps_col, "FPATH_COL_NAMES", tmp_path / "col_names.csv")
    monkeypatch.setattr(leps_col, "COL_ANOTHER_TAXON", ["erebia_gorgone"])
    monkeypatch.setattr(leps_col, "COL_GENUS_RANKS", {"ninguta": ("nymphalidae", "satyrinae", "satyrini"), "icaricia": ("lycaenidae", "polyommatinae", None)})
    monkeypatch.setattr(leps_col, "NAME_ALIASES", {})
    monkeypatch.setattr(leps_col, "COL_EXCEPTIONS", {})

    col = leps_col.load_col()

    assert col["erebia_gorgone"] == _entry()
    assert leps_col.species_of("erebia_gorgone", col) == "erebia_gorgone"
    assert col["lethe_appalachia"] == col["satyrodes_appalachia"] == _entry("lethe_appalachia", "nymphalidae", "satyrinae", "elymniini")
    assert {species: leps_col.taxonomy_of(species, col) for species in ["erebia_gorgone", "aricoris_gauchoana", "lethe_appalachia", "ninguta_schrenkii", "icaricia_icarioides", "notagenus_fakeus"]} == {
        "erebia_gorgone": {"family": "nymphalidae", "subfamily": "satyrinae", "tribe": "satyrini", "genus": "erebia"},
        "aricoris_gauchoana": {"family": "riodinidae", "subfamily": "riodininae", "tribe": "nymphidiini", "genus": "aricoris"},
        "lethe_appalachia": {"family": "nymphalidae", "subfamily": "satyrinae", "tribe": "elymniini", "genus": "lethe"},
        "ninguta_schrenkii": {"family": "nymphalidae", "subfamily": "satyrinae", "tribe": "satyrini", "genus": "ninguta"},
        "icaricia_icarioides": {"family": "lycaenidae", "subfamily": "polyommatinae", "tribe": None, "genus": "icaricia"},
        "notagenus_fakeus": {"family": None, "subfamily": None, "tribe": None, "genus": "notagenus"},
    }


def _write_imgs_csv(tmp_path, monkeypatch: pytest.MonkeyPatch, rows, records=None, col=None) -> None:
    """
    Point paths at an images CSV of (mask_path, mask_name, class_dv, confidence_dv, position, uuid) rows, the
    reviewed table of specimen records at one holding `records` (uuid -> the name the record is read under,
    None for a record that is left out), and the Catalogue of Life table at `col` -- with every name `col`
    does not give held as the species of its first two parts, and nothing held of a genus `col` does not
    give. No reviewed list applies.
    """
    df_imgs = pd.DataFrame(rows, columns=["mask_path", "mask_name", "class_dv", "confidence_dv", "position", "uuid"])
    df_imgs.to_csv(tmp_path / "imgs.csv", index=False)
    monkeypatch.setitem(species_ids.paths, "csv", {"leps": {"imgs": tmp_path / "imgs.csv"}})
    records = records or {}
    pd.DataFrame({"uuid": list(records), "read_as": list(records.values())}).to_csv(tmp_path / "record_adjustments.csv", index=False)
    monkeypatch.setattr(species_ids, "FPATH_RECORD_ADJUSTMENTS", tmp_path / "record_adjustments.csv")

    names = {row[0].split("/")[-2] for row in rows} | {name for name in records.values() if name is not None}
    names |= {"_".join(name.split("_")[:2]) for name in names}
    table = {**{name: _entry("_".join(name.split("_")[:2])) for name in names}, **(col or {})}
    # as col.load_col leaves it: an entry for every accepted species, and (as the table has it) for every genus
    for entry in list(table.values()):
        if entry["species"] is not None:
            table.setdefault(entry["species"], entry)
    for name in list(table):
        table.setdefault(name.split("_")[0], _entry())
    monkeypatch.setattr(species_ids, "load_col", lambda: table)
    monkeypatch.setattr(leps_col, "NAME_ALIASES", {})
    monkeypatch.setattr(leps_col, "COL_EXCEPTIONS", {})
    monkeypatch.setattr(leps_col, "COL_GENUS_RANKS", {})


def test_a_class_is_the_species_the_release_holds_a_directory_s_name_under(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Two directories whose names the release holds under one species are one class, under its accepted name
    # (boloria_euphrosyne is a synonym of clossiana_euphrosyne), and so is a subspecies directory of either.
    # A directory whose name the release does not hold is a class under its own name (mitoura_thornei). The
    # images are still found in the directories they sit in.
    root = "/data/masks"
    rows = [
        (f"{root}/nymphalidae/clossiana_euphrosyne/a_1.png", "a_1.png", "dorsal", 1.0, None, "s1"),
        (f"{root}/nymphalidae/boloria_euphrosyne/b_1.png", "b_1.png", "dorsal", 1.0, None, "s2"),
        (f"{root}/nymphalidae/boloria_euphrosyne_fingal/c_1.png", "c_1.png", "dorsal", 1.0, None, "s3"),
        (f"{root}/lycaenidae/mitoura_thornei/d_1.png", "d_1.png", "dorsal", 1.0, None, "s4"),
    ]
    col = {
        "boloria_euphrosyne": _entry("clossiana_euphrosyne"),
        "boloria_euphrosyne_fingal": _entry("clossiana_euphrosyne"),
        "mitoura_thornei": _entry(),
    }
    _write_imgs_csv(tmp_path, monkeypatch, rows, col=col)

    cids = species_ids.get_cids_leps()
    img_ptrs = split_gen_utils.build_img_ptrs(["clossiana_euphrosyne", "mitoura_thornei"])

    assert cids == {"lycaenidae": ["mitoura_thornei"], "nymphalidae": ["clossiana_euphrosyne"]}
    assert img_ptrs == {
        "clossiana_euphrosyne": {
            0: "nymphalidae/clossiana_euphrosyne/a_1.png",
            1: "nymphalidae/boloria_euphrosyne/b_1.png",
            2: "nymphalidae/boloria_euphrosyne_fingal/c_1.png",
        },
        "mitoura_thornei": {0: "lycaenidae/mitoura_thornei/d_1.png"},
    }


def test_a_reviewed_specimen_record_is_read_under_its_museum_s_name_or_left_out(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The reviewed table holds four specimen records whose museum names are, in the release, another species
    # than their directory's. Three are read under that name, and so are its images wherever they sit: one a
    # subspecies the release holds as a species no directory is named after (heliconius_petiveranus), one a
    # subspecies of a species a directory is named after (polyommatus_icarus), one a plain synonym. The fourth
    # has no name to be read under and is left out, with every image of the record.
    root = "/data/masks"
    rows = [
        (f"{root}/nymphalidae/tirumala_petiverana/a_1.png", "a_1.png", "dorsal", 1.0, None, "MCZ:Ent:1"),
        (f"{root}/nymphalidae/tirumala_petiverana/b_1.png", "b_1.png", "dorsal", 1.0, None, "MCZ:Ent:2"),
        (f"{root}/lycaenidae/polyommatus_icarus/c_1.png", "c_1.png", "dorsal", 1.0, None, "s3"),
        (f"{root}/lycaenidae/polyommatus_mariscolore/d_1.png", "d_1.png", "dorsal", 1.0, None, 77),
        (f"{root}/nymphalidae/lethe_eurydice/e_1.png", "e_1.png", "dorsal", 1.0, None, "MCZ:Ent:5"),
        (f"{root}/nymphalidae/brenthis_hecate/f_1.png", "f_1.png", "dorsal", 1.0, None, "MCZ:Ent:6"),
        (f"{root}/nymphalidae/brenthis_hecate/f_2.png", "f_2.png", "dorsal", 0.95, None, "MCZ:Ent:6"),
    ]
    records = {
        "MCZ:Ent:2": "heliconius_erato_petiverana",
        "77": "polyommatus_icarus_mariscolore",
        "MCZ:Ent:5": "satyrodes_appalachia",
        "MCZ:Ent:6": None,
    }
    col = {
        "heliconius_erato_petiverana": _entry("heliconius_petiveranus"),
        "polyommatus_icarus_mariscolore": _entry("polyommatus_icarus"),
        "satyrodes_appalachia": _entry("lethe_appalachia"),
    }
    _write_imgs_csv(tmp_path, monkeypatch, rows, records=records, col=col)

    df_imgs = species_ids.load_imgs()
    cids = species_ids.get_cids_leps()
    img_ptrs = split_gen_utils.build_img_ptrs([cid for cids_family in cids.values() for cid in cids_family])

    assert dict(zip(df_imgs.mask_name, df_imgs.read_as.fillna(""))) == {
        "a_1.png": "", "b_1.png": "heliconius_erato_petiverana", "c_1.png": "", "d_1.png": "polyommatus_icarus_mariscolore", "e_1.png": "satyrodes_appalachia",
    }
    assert cids == {
        "lycaenidae": ["polyommatus_icarus"],
        "nymphalidae": ["heliconius_petiveranus", "lethe_appalachia", "tirumala_petiverana"],
    }
    assert img_ptrs == {
        "heliconius_petiveranus": {0: "nymphalidae/tirumala_petiverana/b_1.png"},
        "lethe_appalachia": {0: "nymphalidae/lethe_eurydice/e_1.png"},
        "polyommatus_icarus": {0: "lycaenidae/polyommatus_icarus/c_1.png", 1: "lycaenidae/polyommatus_mariscolore/d_1.png"},
        "tirumala_petiverana": {0: "nymphalidae/tirumala_petiverana/a_1.png"},
    }


def test_a_species_of_a_family_that_is_not_the_butterflies_is_left_out(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The release has castnia_eudesmia in the moth family Castniidae: its images sit with the butterflies, in
    # nymphalidae/elina_eudesmia (Elina is a genus name of the castniids and of the satyrines), and are left out.
    # elina_montrolii, a satyrine of the same directory genus, stays; so does a species the release gives no
    # family, which takes its directory's.
    root = "/data/masks"
    rows = [
        (f"{root}/nymphalidae/elina_eudesmia/a_1.png", "a_1.png", "dorsal", 1.0, None, "s1"),
        (f"{root}/nymphalidae/elina_montrolii/b_1.png", "b_1.png", "dorsal", 1.0, None, "s2"),
        (f"{root}/lycaenidae/notagenus_fakeus/c_1.png", "c_1.png", "dorsal", 1.0, None, "s3"),
    ]
    col = {
        "elina_eudesmia": _entry("castnia_eudesmia", "castniidae", "castniinae"),
        "castnia_eudesmia": _entry("castnia_eudesmia", "castniidae", "castniinae"),
        "elina_montrolii": _entry("elina_montrolii", "nymphalidae", "satyrinae", "satyrini"),
        "notagenus_fakeus": _entry(),
    }
    _write_imgs_csv(tmp_path, monkeypatch, rows, col=col)

    assert species_ids.get_cids_leps() == {"lycaenidae": ["notagenus_fakeus"], "nymphalidae": ["elina_montrolii"]}


def test_img_ptrs_take_a_class_from_every_family_directory(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A class' family comes from the Catalogue of Life, so its images may sit under another family's directory
    # (emesis under lycaenidae/) or under two (biblis_hyperia): every one of them belongs to the class.
    root = "/data/masks"
    rows = [
        (f"{root}/nymphalidae/biblis_hyperia/a_1.png", "a_1.png", "dorsal", 1.0, None, "s1"),
        (f"{root}/nymphalidae/biblis_hyperia/b_1.png", "b_1.png", "ventral", 1.0, None, "s2"),  # not dorsal
        (f"{root}/pieridae/biblis_hyperia/c_1.png", "c_1.png", "dorsal", 1.0, "dorsal", "s3"),
        (f"{root}/lycaenidae/emesis_mandana_furor/d_1.png", "d_1.png", "dorsal", 1.0, None, "s4"),  # subspecies directory
        (f"{root}/pieridae/colias_croceus/e_1.png", "e_1.png", "dorsal", 1.0, None, "s5"),  # not a class
        (f"{root}/pieridae/biblis_hyperia/f_1.png", "f_1.png", "dorsal", 1.0, "ventral", "s6"),  # ventral by its source
        (f"{root}/pieridae/biblis_hyperia/g_1.png", "g_1.png", "dorsal", 0.5, None, "s7"),  # too unsure to be dorsal
    ]
    _write_imgs_csv(tmp_path, monkeypatch, rows)

    img_ptrs = split_gen_utils.build_img_ptrs(["biblis_hyperia", "emesis_mandana"])

    assert img_ptrs == {
        "biblis_hyperia": {0: "nymphalidae/biblis_hyperia/a_1.png", 1: "pieridae/biblis_hyperia/c_1.png"},
        "emesis_mandana": {0: "lycaenidae/emesis_mandana_furor/d_1.png"},
    }


def test_img_ptrs_keep_one_dorsal_image_per_specimen_record(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A specimen record's (uuid's) images are mostly near-duplicate photos: with two of them in the pool, the
    # split can put one in train and the other in an ID eval partition. The record keeps its most confidently
    # dorsal image (an underside taken for dorsal is usually the less confident one), the first by file name
    # among equals.
    root = "/data/masks/pieridae/colias_croceus"
    rows = [
        (f"{root}/c_1.png", "c_1.png", "dorsal", 0.7, None, "s1"),  # dropped: less confident than d_1.png
        (f"{root}/b_1.png", "b_1.png", "dorsal", 0.6, None, "s2"),
        (f"{root}/d_1.png", "d_1.png", "dorsal", 0.9, None, "s1"),
        (f"{root}/a_0.png", "a_0.png", "ventral", 1.0, None, "s1"),  # not dorsal, so it does not stand in for s1
        (f"{root}/f_1.png", "f_1.png", "dorsal", 0.8, None, "s3"),  # dropped: e_1.png ties and sorts first
        (f"{root}/e_1.png", "e_1.png", "dorsal", 0.8, None, "s3"),
        (f"{root}/g_1.png", "g_1.png", "dorsal", 1.0, "ventral", "s3"),  # ventral by its source: not considered
        (f"{root}/h_1.png", "h_1.png", "dorsal", 0.55, None, "s4"),  # too unsure to be dorsal: s4 has no image
    ]
    _write_imgs_csv(tmp_path, monkeypatch, rows)
    monkeypatch.setattr(species_ids, "CONF_DORSAL_MIN", 0.6)

    img_ptrs = split_gen_utils.build_img_ptrs(["colias_croceus"])

    assert img_ptrs == {
        "colias_croceus": {
            0: "pieridae/colias_croceus/b_1.png",
            1: "pieridae/colias_croceus/d_1.png",
            2: "pieridae/colias_croceus/e_1.png",
        },
    }


def test_cids_are_the_species_with_an_image_in_the_dataset(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A species none of whose images make the dataset (all ventral, or too unsure to be dorsal) is not a class:
    # as one, it would sit in class_data, the tree and rank_encs with no example in any split.
    root = "/data/masks"
    rows = [
        (f"{root}/pieridae/colias_croceus/a_1.png", "a_1.png", "dorsal", 1.0, None, "s1"),
        (f"{root}/pieridae/colias_hyale/b_1.png", "b_1.png", "ventral", 1.0, None, "s2"),  # only a ventral image
        (f"{root}/pieridae/colias_erate/c_1.png", "c_1.png", "dorsal", 0.5, None, "s3"),  # only an unsure one
        (f"{root}/pieridae/biblis_hyperia/d_1.png", "d_1.png", "dorsal", 1.0, None, "s4"),
        (f"{root}/nymphalidae/biblis_hyperia_hyperia/e_1.png", "e_1.png", "dorsal", 1.0, None, "s5"),  # subspecies directory
    ]
    _write_imgs_csv(tmp_path, monkeypatch, rows)

    assert species_ids.get_cids_leps() == {
        "nymphalidae": ["biblis_hyperia"],
        "pieridae": ["biblis_hyperia", "colias_croceus"],
    }


def test_a_class_s_common_name_is_the_one_gbif_has_under_its_directory_s_name(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    # GBIF keeps common names under the names its own backbone accepts, which the directories are named by; a
    # class's own name is often an older combination, under which GBIF has none, or another species'.
    # - pararge_megera: its images sit in lasiommata_megera ("Wall Brown") and lasiommata_paramegaera; under
    #   the class's own name GBIF has another butterfly's. The directory holding the most images speaks.
    # - heliconius_doris: GBIF has no name under its larger directory, laparus_doris, and takes the next one's.
    # - thecla_limenia: its two directories hold as many images each; the one named as the class is asked last.
    # - plebejus_acmon: none under its directory's name, icaricia_acmon: the class's own name is asked last.
    # - phyciodes_campestris: 2 of its 3 images are records read out of phyciodes_tharos, another species'
    #   directory, which is not asked for it.
    # - burnsius_adepta: only records read out of another directory: its own name alone is asked.
    # - anthocharis_flora: its images come as the subspecies anthocharis_sara_flora, whose name is not asked.
    # - dione_juno: no common name under any name.
    gbif = {
        "pararge_megera": "Madeiran Speckled Wood", "lasiommata_megera": "Wall Brown", "lasiommata_paramegaera": "Corsican Wall Brown",
        "heliconius_doris": "Doris Longwing", "laparus_doris": None,
        "thecla_limenia": "Hairstreak moth", "strymon_limenia": "Disguised Scrub-Hairstreak",
        "plebejus_acmon": "Acmon Blue", "icaricia_acmon": None,
        "phyciodes_campestris": "Field Crescent", "phyciodes_tharos": "Pearl Crescent",
        "burnsius_adepta": "Adepta Skipper", "pyrgus_communis": "Common Checkered-Skipper", "burnsius_communis": None,
        "anthocharis_flora": None,
        "dione_juno": None,
    }
    rows = [  # (directory, the name the record is read under, class)
        ("lasiommata_megera", None, "pararge_megera"), ("lasiommata_megera", None, "pararge_megera"), ("lasiommata_paramegaera", None, "pararge_megera"),
        ("laparus_doris", None, "heliconius_doris"), ("laparus_doris", None, "heliconius_doris"), ("heliconius_doris", None, "heliconius_doris"),
        ("thecla_limenia", None, "thecla_limenia"), ("strymon_limenia", None, "thecla_limenia"),
        ("icaricia_acmon", None, "plebejus_acmon"),
        ("phyciodes_campestris", None, "phyciodes_campestris"), ("phyciodes_tharos", "phyciodes_pulchella", "phyciodes_campestris"), ("phyciodes_tharos", "phyciodes_pulchella", "phyciodes_campestris"),
        ("phyciodes_tharos", None, "phyciodes_tharos"),
        ("pyrgus_communis", "pyrgus_adepta", "burnsius_adepta"), ("pyrgus_communis", None, "burnsius_communis"),
        ("anthocharis_sara_flora", None, "anthocharis_flora"),
        ("dione_juno", None, "dione_juno"),
    ]
    df_imgs = pd.DataFrame(rows, columns=["subdir", "read_as", "cid"])
    looked_up = []

    def build_cids2commons(cids, **kwargs):
        looked_up.append(sorted(cids))
        return {cid: gbif[cid] for cid in cids}

    monkeypatch.setattr(leps_cids2commons, "load_imgs", lambda: df_imgs)
    monkeypatch.setattr(leps_cids2commons, "build_cids2commons", build_cids2commons)
    monkeypatch.setitem(leps_cids2commons.paths, "preproc", {"leps": tmp_path})
    (tmp_path / "intermediaries").mkdir()

    leps_cids2commons.generate_cids2commons()

    assert looked_up == [sorted(gbif)]
    assert load_pickle(tmp_path / "intermediaries/cids2commons.pkl") == {
        "anthocharis_flora": None,
        "burnsius_adepta": "Adepta Skipper",
        "burnsius_communis": "Common Checkered-Skipper",
        "dione_juno": None,
        "heliconius_doris": "Doris Longwing",
        "pararge_megera": "Wall Brown",
        "phyciodes_campestris": "Field Crescent",
        "phyciodes_tharos": "Pearl Crescent",
        "plebejus_acmon": "Acmon Blue",
        "thecla_limenia": "Disguised Scrub-Hairstreak",
    }


def test_class_data_takes_its_taxonomy_from_the_release(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A class the release holds as a species has the release's family, subfamily and tribe for it, whichever
    # directory its images sit in (emesis under lycaenidae/). A name the release holds only the genus of has
    # the genus' classification, and one it holds nothing of the family of its image directory. The genus is
    # the one in the class's name, where the release has hung the species under another (cyllopsis_gemma under
    # Euptychia) as anywhere else.
    col = {
        "emesis_mandana": _entry("emesis_mandana", "riodinidae", "riodininae", "emesidini"),
        "cyllopsis_gemma": _entry("cyllopsis_gemma", "nymphalidae", "satyrinae", "satyrini"),
        "icaricia_lupini": _entry(),
        "icaricia": _entry(None, "lycaenidae"),
        "notagenus_fakeus": _entry(),
        "notagenus": _entry(),
    }
    cids = {"nymphalidae": ["cyllopsis_gemma"], "lycaenidae": ["emesis_mandana", "icaricia_lupini", "notagenus_fakeus"]}
    (tmp_path / "intermediaries").mkdir()
    save_pickle({"emesis_mandana": None, "icaricia_lupini": "Lupine Blue", "notagenus_fakeus": None, "cyllopsis_gemma": "Gemmed Satyr"}, tmp_path / "intermediaries/cids2commons.pkl")
    monkeypatch.setattr(leps_class_data, "get_cids_leps", lambda: cids)
    monkeypatch.setattr(leps_class_data, "load_col", lambda: col)
    monkeypatch.setattr(leps_col, "COL_GENUS_RANKS", {})
    monkeypatch.setitem(leps_class_data.paths, "preproc", {"leps": tmp_path})
    monkeypatch.setitem(leps_class_data.paths, "metadata", {"leps": tmp_path})

    leps_class_data.generate_class_data()

    assert load_pickle(tmp_path / "class_data.pkl") == {
        "emesis_mandana": {"family": "riodinidae", "subfamily": "riodininae", "tribe": "emesidini", "genus": "emesis", "species": "emesis_mandana", "common_name": None},
        "icaricia_lupini": {"family": "lycaenidae", "subfamily": None, "tribe": None, "genus": "icaricia", "species": "icaricia_lupini", "common_name": "Lupine Blue"},
        "notagenus_fakeus": {"family": "lycaenidae", "subfamily": None, "tribe": None, "genus": "notagenus", "species": "notagenus_fakeus", "common_name": None},
        "cyllopsis_gemma": {"family": "nymphalidae", "subfamily": "satyrinae", "tribe": "satyrini", "genus": "cyllopsis", "species": "cyllopsis_gemma", "common_name": "Gemmed Satyr"},
    }


def test_rank_encs_key_every_rank_by_its_sorted_values(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Every rank is keyed by its sorted distinct values: classes of one genus share its key, and each
    # class has a species key of its own.
    class_data = {
        "boloria_selene": {"genus": "boloria", "species": "boloria_selene"},
        "boloria_euphrosyne": {"genus": "boloria", "species": "boloria_euphrosyne"},
        "aglais_io": {"genus": "aglais", "species": "aglais_io"},
    }
    save_pickle(class_data, tmp_path / "class_data.pkl")
    monkeypatch.setitem(common_rank_encs.paths, "metadata", {"leps": tmp_path})

    common_rank_encs.build_rank_encs(dataset="leps", ranks=["genus", "species"])

    assert load_pickle(tmp_path / "rank_encs.pkl") == {
        "genus": {"aglais": 0, "boloria": 1},
        "species": {"aglais_io": 0, "boloria_euphrosyne": 1, "boloria_selene": 2},
    }


def test_a_class_with_several_tips_takes_the_one_named_as_it_or_carrying_its_epithet() -> None:
    # The release holds as one species many that a tree keeps apart, so several of a tree's tips can be one
    # class. Its tip is the only one; else the one labelled with the class's own name; else the only one
    # carrying its epithet (the species under another genus name). Nothing else tells tips apart: the step
    # fails rather than take the first by name.
    assert leps_synonyms.pick_tip("zaretis_itys", ["zaretis_isidora"]) == "zaretis_isidora"
    assert leps_synonyms.pick_tip("erebia_tyndarus", ["erebia_callias", "erebia_hispania", "erebia_tyndarus"]) == "erebia_tyndarus"
    assert leps_synonyms.pick_tip("limenitis_bredowii", ["adelpha_bredowii", "adelpha_californica"]) == "adelpha_bredowii"

    with pytest.raises(ValueError, match="taygetis_andromeda"):
        leps_synonyms.pick_tip("taygetis_andromeda", ["taygetis_cleopatra", "taygetis_leuctra"])
    with pytest.raises(ValueError, match="thecla_x"):
        leps_synonyms.pick_tip("thecla_x", ["callophrys_x", "strymon_x"])


def _tips(tmp_path, monkeypatch: pytest.MonkeyPatch, cids, tips_leps, tips_nymph, col, tips_reviewed, aliases=None):
    """The synonym step's {tree: {tip: cid}} for classes `cids`, the two trees' tips, the release's table and the reviewed tips."""
    monkeypatch.setattr(leps_synonyms, "load_imgs", lambda: pd.DataFrame({"cid": sorted(cids)}))
    monkeypatch.setattr(leps_synonyms, "load_col", lambda: col)
    monkeypatch.setattr(leps_synonyms, "get_raw_tree_tips", lambda: (set(tips_leps), set(tips_nymph)))
    monkeypatch.setattr(leps_synonyms, "CID_TO_TIP_ADJUSTMENTS", tips_reviewed)
    monkeypatch.setattr(leps_col, "NAME_ALIASES", aliases or {})
    monkeypatch.setattr(leps_col, "COL_EXCEPTIONS", {})
    monkeypatch.setitem(leps_synonyms.paths, "preproc", {"leps": tmp_path})
    (tmp_path / "intermediaries").mkdir()

    leps_synonyms.main()
    return load_pickle(tmp_path / "intermediaries/synonyms.pkl")


def test_a_tip_is_the_class_its_label_s_species_is(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A tip is the species its label is in the release, read as any other name:
    # - boloria_euphrosyne, on both trees, is the class clossiana_euphrosyne.
    # - abraximorpha_davidii_davidii is a subspecies label: the class of its species.
    # - mitoura_thornei is a name the release does not hold, the tip's and the class's alike.
    # - the two trees name one class differently (argynnis_aglaja, speyeria_aglaja): it stands on a tip of each.
    # - heliconius_erato is the species of two Lepidoptera-tree tips, and takes the one labelled with its name.
    # - colias_croceus is a tip whose species is no class: not used.
    cids = {"clossiana_euphrosyne", "abraximorpha_davidii", "mitoura_thornei", "fabriciana_aglaja", "heliconius_erato"}
    tips_leps = {"boloria_euphrosyne", "abraximorpha_davidii_davidii", "mitoura_thornei", "argynnis_aglaja", "heliconius_erato", "heliconius_erato_hydara", "colias_croceus"}
    tips_nymph = {"boloria_euphrosyne", "speyeria_aglaja"}
    col = {
        "boloria_euphrosyne": _entry("clossiana_euphrosyne"),
        "abraximorpha_davidii_davidii": _entry("abraximorpha_davidii"),
        "abraximorpha_davidii": _entry("abraximorpha_davidii"),
        "mitoura_thornei": _entry(),
        "argynnis_aglaja": _entry("fabriciana_aglaja"),
        "speyeria_aglaja": _entry("fabriciana_aglaja"),
        "heliconius_erato": _entry("heliconius_erato"),
        "heliconius_erato_hydara": _entry("heliconius_erato"),
        "colias_croceus": _entry("colias_croceus"),
    }

    tips = _tips(tmp_path, monkeypatch, cids, tips_leps, tips_nymph, col, tips_reviewed={})

    assert tips == {
        "leps": {
            "boloria_euphrosyne": "clossiana_euphrosyne",
            "abraximorpha_davidii_davidii": "abraximorpha_davidii",
            "mitoura_thornei": "mitoura_thornei",
            "argynnis_aglaja": "fabriciana_aglaja",
            "heliconius_erato": "heliconius_erato",
        },
        "nymph": {
            "boloria_euphrosyne": "clossiana_euphrosyne",
            "speyeria_aglaja": "fabriciana_aglaja",
        },
    }


def test_the_reviewed_list_says_what_a_tip_is_where_the_release_does_not(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    # - telchinia_acerata is a genus name the release does not hold: the list gives the tip to acraea_acerata.
    # - burnsius_albescens is labelled with a name the museums use for burnsius_albezens (the list reads
    #   pyrgus_albescens as that species, and gives it the tip).
    # - pareuptychia_hesione is the species of two tips; the list gives it one of them.
    # - taygetis_andromeda is the species of two tips and the list gives it none: it takes no tip.
    # - prepona_pheridamas is given none either, though no tip is its species in the release.
    cids = {"acraea_acerata", "burnsius_albezens", "pareuptychia_hesione", "taygetis_andromeda", "prepona_pheridamas"}
    tips_leps = {"telchinia_acerata", "burnsius_albescens"}
    tips_nymph = {"pareuptychia_ocirrhoe", "pareuptychia_lydia", "taygetis_cleopatra", "taygetis_leuctra", "mesoprepona_pheridamas"}
    col = {
        "acraea_acerata": _entry("acraea_acerata"),
        "telchinia_acerata": _entry(),
        "pyrgus_albescens": _entry("burnsius_communis"),
        "burnsius_albezens": _entry("burnsius_albezens"),
        "burnsius_albescens": _entry(),
        "pareuptychia_hesione": _entry("pareuptychia_hesione"),
        "pareuptychia_ocirrhoe": _entry("pareuptychia_hesione"),
        "pareuptychia_lydia": _entry("pareuptychia_hesione"),
        "taygetis_andromeda": _entry("taygetis_andromeda"),
        "taygetis_cleopatra": _entry("taygetis_andromeda"),
        "taygetis_leuctra": _entry("taygetis_andromeda"),
        "prepona_pheridamas": _entry("prepona_pheridamas"),
        "mesoprepona_pheridamas": _entry(),
    }
    tips_reviewed = {
        "acraea_acerata": "telchinia_acerata",
        "pyrgus_albescens": "burnsius_albescens",
        "pareuptychia_hesione": "pareuptychia_ocirrhoe",
        "taygetis_andromeda": None,
        "prepona_pheridamas": None,
    }

    tips = _tips(tmp_path, monkeypatch, cids, tips_leps, tips_nymph, col, tips_reviewed, aliases={"pyrgus_albescens": "burnsius_albezens"})

    assert tips == {
        "leps": {"telchinia_acerata": "acraea_acerata", "burnsius_albescens": "burnsius_albezens"},
        "nymph": {"pareuptychia_ocirrhoe": "pareuptychia_hesione"},
    }


def test_several_tips_of_a_class_that_no_rule_tells_apart_fail_the_step(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    col = {
        "taygetis_andromeda": _entry("taygetis_andromeda"),
        "taygetis_cleopatra": _entry("taygetis_andromeda"),
        "taygetis_leuctra": _entry("taygetis_andromeda"),
    }

    with pytest.raises(ValueError, match="taygetis_andromeda"):
        _tips(tmp_path, monkeypatch, {"taygetis_andromeda"}, set(), {"taygetis_cleopatra", "taygetis_leuctra"}, col, tips_reviewed={})


def test_a_reviewed_tip_cannot_stand_beside_a_tip_labelled_with_the_class_s_name(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The phylo step renames a class's tip to the class id: a tree that also has a tip labelled with that id
    # would carry it twice.
    col = {"pareuptychia_hesione": _entry("pareuptychia_hesione"), "pareuptychia_ocirrhoe": _entry("pareuptychia_hesione")}

    with pytest.raises(ValueError, match="pareuptychia_hesione"):
        _tips(tmp_path, monkeypatch, {"pareuptychia_hesione"}, set(), {"pareuptychia_hesione", "pareuptychia_ocirrhoe"}, col, tips_reviewed={"pareuptychia_hesione": "pareuptychia_ocirrhoe"})


def test_a_class_the_two_trees_give_different_tips_stands_once_on_the_tree(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The release holds poladryas_arachne under poladryas_minuta. The Lepidoptera tree has the one label, so the
    # class stands on it there; the Nymphalidae tree has both, on tips that are not sisters, and the class
    # stands on the one labelled with its name. Each tree's tips are renamed by its own map: with the
    # Lepidoptera tree's map as well, the Nymphalidae tree would carry the class on two tips, and the
    # covariance of the phylo targets would take both for its one row. Run through the synonym step and the
    # phylo step as they run: the finished tree has every class once, and poladryas_minuta where the
    # Nymphalidae tree has the tip of that name (beside aglais_io), not where it has poladryas_arachne.
    newicks = {
        "leps": "((poladryas_arachne:2,aglais_io:2):2,(pieris_rapae:1,pieris_napi:1):3);",
        "leps_nymph": "((poladryas_minuta:1,aglais_io:1):1,poladryas_arachne:2);",
    }
    for tree, newick in newicks.items():
        (tmp_path / f"{tree}.tre").write_text(newick)
    cids = {
        "poladryas_minuta": "nymphalidae", "aglais_io": "nymphalidae", "aglais_urticae": "nymphalidae",
        "pieris_rapae": "pieridae", "pieris_napi": "pieridae",
    }
    col = {cid: _entry(cid, family) for cid, family in cids.items()}
    col["poladryas_arachne"] = col["poladryas_minuta"]
    class_data = {
        cid: {"family": family, "subfamily": None, "tribe": None, "genus": cid.split("_")[0], "species": cid, "common_name": None}
        for cid, family in cids.items()
    }
    save_pickle(class_data, tmp_path / "class_data.pkl")
    (tmp_path / "intermediaries").mkdir()
    monkeypatch.setitem(leps_phylo.paths, "raw_tree", {tree: tmp_path / f"{tree}.tre" for tree in newicks})
    monkeypatch.setitem(leps_phylo.paths, "preproc", {"leps": tmp_path})
    monkeypatch.setitem(leps_phylo.paths, "metadata", {"leps": tmp_path})
    monkeypatch.setattr(leps_synonyms, "load_imgs", lambda: pd.DataFrame({"cid": sorted(cids)}))
    monkeypatch.setattr(leps_synonyms, "load_col", lambda: col)
    monkeypatch.setattr(leps_synonyms, "CID_TO_TIP_ADJUSTMENTS", {})
    monkeypatch.setattr(leps_phylo, "load_col", lambda: col)
    monkeypatch.setattr(leps_col, "NAME_ALIASES", {})
    monkeypatch.setattr(leps_col, "COL_EXCEPTIONS", {})
    monkeypatch.setattr(leps_col, "COL_GENUS_RANKS", {})

    leps_synonyms.main()
    leps_phylo.main()

    assert load_pickle(tmp_path / "intermediaries/synonyms.pkl") == {
        "leps": {"poladryas_arachne": "poladryas_minuta", "aglais_io": "aglais_io", "pieris_rapae": "pieris_rapae", "pieris_napi": "pieris_napi"},
        "nymph": {"poladryas_minuta": "poladryas_minuta", "aglais_io": "aglais_io"},
    }
    tree = load_pickle(tmp_path / "tree.pkl")
    assert sorted(tip.name for tip in tree.get_terminals()) == sorted(cids)
    assert tree.distance("poladryas_minuta", "aglais_io") == pytest.approx(2.0)
    assert load_pickle(tmp_path / "intermediaries/tree_placements.pkl") == {
        "poladryas_minuta": "tip", "aglais_io": "tip", "pieris_rapae": "tip", "pieris_napi": "tip", "aglais_urticae": "genus",
    }


def test_one_tree_s_tips_renamed_by_the_other_tree_s_map_fail_the_step() -> None:
    # One tree's map applied to the other tree: the Lepidoptera tree's map names a second tip of the Nymphalidae
    # tree after poladryas_minuta, and the step fails.
    tree = Phylo.read(StringIO("((poladryas_minuta:1,aglais_io:1):1,poladryas_arachne:2);"), "newick")

    with pytest.raises(ValueError, match="poladryas_minuta"):
        leps_phylo.rename_class_tips(tree, {"poladryas_minuta": "poladryas_minuta", "poladryas_arachne": "poladryas_minuta"})


def test_tip_data_is_the_class_s_taxonomy_or_the_release_s_for_the_label(monkeypatch: pytest.MonkeyPatch) -> None:
    # A tip a class stands on (renamed to the class id) has the class's taxonomy. Any other tip has the
    # release's for the species its label is, as a class of that species would: boloria_selenis counts for
    # Clossiana, the genus the release has it in. A tip it holds only the genus of has the genus'
    # classification; one it gives no family locates no taxon and gets no entry.
    class_data = {
        "clossiana_euphrosyne": {"family": "nymphalidae", "subfamily": "heliconiinae", "tribe": "heliconiini", "genus": "clossiana", "species": "clossiana_euphrosyne", "common_name": None},
    }
    selenis = _entry("clossiana_selenis", "nymphalidae", "heliconiinae", "heliconiini")
    col = {
        "boloria_selenis": selenis,
        "clossiana_selenis": selenis,
        "icaricia_acmon": _entry(),
        "icaricia": _entry(None, "lycaenidae"),
        "sp_2": _entry(),
        "sp": _entry(),
    }
    monkeypatch.setattr(leps_phylo, "load_col", lambda: col)
    monkeypatch.setattr(leps_col, "NAME_ALIASES", {})
    monkeypatch.setattr(leps_col, "COL_EXCEPTIONS", {})
    monkeypatch.setattr(leps_col, "COL_GENUS_RANKS", {})

    tip_data = leps_phylo.build_tip_data({"clossiana_euphrosyne", "boloria_selenis", "icaricia_acmon", "sp_2"}, class_data)

    assert tip_data == {
        "clossiana_euphrosyne": {"family": "nymphalidae", "subfamily": "heliconiinae", "tribe": "heliconiini", "genus": "clossiana"},
        "boloria_selenis": {"family": "nymphalidae", "subfamily": "heliconiinae", "tribe": "heliconiini", "genus": "clossiana"},
        "icaricia_acmon": {"family": "lycaenidae", "subfamily": None, "tribe": None, "genus": "icaricia"},
    }


# ---- the reviewed files as they stand

def test_a_name_is_in_one_group_of_a_reviewed_list_and_no_list_chains() -> None:
    # Each list is the merge of its groups, one per reason for an entry: a name entered in two groups would
    # silently keep the later one's. And a list is read once: a name it reads as another is not read on.
    for merged, groups in (
        (name_adjustments.NAME_ALIASES, ("NAME_MISSPELLED", "NAME_OTHER_NAME", "NAME_MISAPPLIED")),
        (name_adjustments.COL_EXCEPTIONS, ("COL_LISTED_TWICE", "COL_MISSPELLED")),
        (name_adjustments.COL_GENUS_RANKS, ("COL_GENUS_RANKS_MISFILED", "COL_GENUS_RANKS_MISSING")),
        (name_adjustments.CID_TO_TIP_ADJUSTMENTS, ("TIP_RESPELLED", "TIP_OTHER_GENUS", "TIP_NYMPH_TREE", "TIP_LEPS_TREE", "TIP_MUSEUM_NAMES", "TIP_NONE")),
    ):
        assert sum(len(getattr(name_adjustments, group)) for group in groups) == len(merged)
    assert not set(name_adjustments.NAME_ALIASES) & set(name_adjustments.NAME_ALIASES.values())
    assert not set(name_adjustments.COL_EXCEPTIONS) & set(name_adjustments.COL_EXCEPTIONS.values())


def test_the_reviewed_lists_only_say_what_the_release_does_not() -> None:
    # The release is the ground truth: an alias is for a name it does not hold, every part of it, and an
    # exception for a species it does hold -- twice, or in a spelling of its own. An alias for a name the
    # release holds would overrule it unseen: NAME_MISAPPLIED is where that is meant, each entry saying why,
    # and each read as a name the release holds under another species than it files the name itself.
    col = leps_col.load_col()
    table = pd.read_csv(leps_col.FPATH_COL_NAMES, dtype=str, keep_default_na=False).set_index("name")

    held = [
        name for group in (name_adjustments.NAME_MISSPELLED, name_adjustments.NAME_OTHER_NAME) for name in group
        if col[name]["species"] is not None and len(leps_col.name_parts(table.col_usage[name])) == len(name.split("_"))
    ]
    assert not held
    for name, read_as in name_adjustments.NAME_MISAPPLIED.items():
        assert col[name]["species"] not in (None, col[read_as]["species"])

    for species, kept in name_adjustments.COL_LISTED_TWICE.items():
        assert (col[species]["species"], col[kept]["species"]) == (species, kept)  # two accepted species
    for species, kept in name_adjustments.COL_MISSPELLED.items():
        assert (col[species]["species"], col[kept]["species"]) == (species, species)  # the kept spelling is its synonym

    # a name whose entry in the release is another taxon's has one there, which the pipeline does not read
    for name in name_adjustments.COL_ANOTHER_TAXON:
        assert table.species[name] != "" and col[name]["species"] is None

    # a genus is given its classification only where the release gives its species a family and nothing below
    # it, or another family than the list's
    released = {}
    for entry in col.values():
        if entry["species"] is not None:
            released.setdefault(entry["species"].split("_")[0], set()).add((entry["family"], entry["subfamily"], entry["tribe"]))
    for genus, (family, _, _) in name_adjustments.COL_GENUS_RANKS_MISSING.items():
        assert released[genus] == {(family, None, None)}
    for genus, (family, _, _) in name_adjustments.COL_GENUS_RANKS_MISFILED.items():
        assert family not in {ranks[0] for ranks in released.get(genus, set()) | {(col[genus]["family"],)}}


def test_a_species_the_release_holds_twice_goes_by_its_base_checklist_s_name() -> None:
    # Of two accepted entries of the release that are one species, the class goes by the base checklist's:
    # never by a name the eXtended Release merged in beside it. data/leps/audit/listed_twice.csv is what the
    # release records of both entries of every pair, by the ids the pinned table has for them.
    pairs = pd.read_csv(species_ids.paths["data"]["leps"] / "audit/listed_twice.csv", dtype=str, keep_default_na=False)
    table = pd.read_csv(leps_col.FPATH_COL_NAMES, dtype=str, keep_default_na=False).set_index("name")

    assert dict(zip(pairs.name, pairs.kept)) == name_adjustments.COL_LISTED_TWICE
    assert (table.col_id[pairs.name].values == pairs.name_id.values).all()
    assert (table.col_id[pairs.kept].values == pairs.kept_id.values).all()
    assert (pairs.kept_entry == "base").all()


def test_the_record_table_names_each_record_once() -> None:
    # The reviewed table of specimen records: a record is on it once, with the GBIF record its name was read
    # from, that name, and a name to be read under or none.
    records = pd.read_csv(species_ids.FPATH_RECORD_ADJUSTMENTS, dtype=str)

    assert records.uuid.is_unique and records.gbif_key.is_unique
    assert records[["uuid", "gbif_key", "directory", "identified_as", "label", "evidence"]].notna().all().all()
    assert records.read_as.dropna().str.fullmatch(r"[a-z]+(_[a-z-]+){1,2}").all()


def test_a_record_on_the_table_is_another_species_than_its_directory() -> None:
    # A record is read apart from its directory only where the release holds its museum's name under another
    # species than the directory's name: a row that reads it under the directory's own species does nothing,
    # and one that the release no longer supports must go. The name it is read under is one the release
    # holds, every part of it, or one the reviewed list reads: never a guess from the first two parts of a
    # subspecies the release does not hold.
    records = pd.read_csv(species_ids.FPATH_RECORD_ADJUSTMENTS, dtype=str).dropna(subset=["read_as"])
    col = leps_col.load_col()
    table = pd.read_csv(leps_col.FPATH_COL_NAMES, dtype=str, keep_default_na=False).set_index("name")

    same = [
        (row.uuid, row.directory, row.read_as)
        for row in records.itertuples()
        if leps_col.species_of(row.read_as, col) == leps_col.species_of(row.directory, col)
    ]
    in_part = [
        name for name in records.read_as.unique()
        if name not in name_adjustments.NAME_ALIASES
        and (col[name]["species"] is None or len(leps_col.name_parts(table.col_usage[name])) != len(name.split("_")))
    ]

    assert not same
    assert not in_part
