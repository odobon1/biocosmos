# Metadata Generation

Preprocessing turns raw image directories, their image metadata, and phylogenetic
trees into the per-dataset metadata artifacts consumed by training: `class_data.pkl`,
`tree.pkl`, `rank_encs.pkl`, and the split bundles under `splits/`.

The pipeline runs in five steps, in dependency order:

```
cids2commons  →  class_data  →  phylo  →  rank_encs  →  split_gen
```

(Lepidoptera runs an extra [synonyms](#synonyms) step first, before `cids2commons`.)

The Lepidoptera dataset's species, their names and their classification follow a
pinned release of the Catalogue of Life, with documented corrections and with other
checklists' evidence for names the release does not resolve: see [Catalogue of Life as
ground truth](#catalogue-of-life-as-ground-truth).

Each step is implemented in `preprocessing/common/` and invoked by a thin
per-dataset entry point under `preprocessing/DATASET/` that supplies
dataset-specific parameters and helpers (e.g. `species_ids.py`,
`split_gen_utils.py`). The sections below are organized by step; dataset-specific
nuances are called out within each section.

## Running

All metadata artifacts are committed to the repo, so the pipeline does not need to
be run for normal use. To regenerate everything from scratch, run the full pipeline
end-to-end for both datasets (in dependency order) with:
```
./setup.sh
```
The script stops at the first step that fails, so no step runs on another's stale
output.

To regenerate a single step on its own, run the `python -m ...` command listed in
that step's section below.

All commands below are run from the repo root.


# Catalogue of Life as ground truth

The Lepidoptera dataset's taxonomy is that of a pinned release of the Catalogue of
Life, with documented corrections for duplicate entries and misapplied names, and
evidence from other checklists for unresolved names and missing classification. A
name nothing resolves stands as it comes. (CUB is not affected: its 200 classes and
their names come with the dataset.)

## What

One pinned release of the Catalogue of Life decides three things for every name of the
dataset that it holds:

- **Which names are one species.** Every name the release holds under one accepted
  species belongs to that species' class, whichever image directory or museum record
  the name comes from. Classes are species: a subspecies, or a synonym of one, is
  merged into the species the release holds it in.
- **What the species is called.** The class id, which is also the name the text side
  of training uses, is the release's accepted name for the species
  (`genus_epithet`).
- **How the species is classified.** Its family, subfamily and tribe are the
  release's.

Three things stand beside the release, so not every class is one of its accepted
species as written ([the reviewed lists](#the-reviewed-lists)):

- **Documented corrections**, the listed cases where the dataset departs from the
  release read to the letter: an entry it holds twice, a name the museums use for
  another butterfly than the one the release files it under, a spelling, a misfiled
  genus.
- **Evidence from other checklists** for a name the release does not resolve, saying
  which of its names that is (another spelling, another genus name), and for
  classification it lacks.
- **Unresolved-name fallbacks.** A name the release does not hold, and no reviewed
  entry reads, stands as it comes. Its class is not a species of the release: whether
  the name is a species the release lacks, or one it holds under a name that no source
  ties to the dataset's, is unresolved. That is a limit of the coverage, not a
  judgement on the species.

A correction or a reconciled name applies to a name of 147 classes.

| The class id is | Classes | Images |
|---|---|---|
| an accepted species name of the release, as written | 8,101 | 440,709 |
| an accepted species name of the release, in the usual spelling of the name | 6 | 1,173 |
| a name the release does not hold | 553 | 4,714 |
| | 8,660 | 446,596 |

Two things are not taxonomy, and the release does not decide them:

- **What a specimen was identified as.** That is the museum's record of it. The image
  directories carry GBIF's reading of the museums' records, which is wrong for some; a
  reviewed table keeps the museum's own name for those ([specimen
  records](#specimen-records)).
- **Where a species sits on the tree.** That is the source trees' doing: a class
  stands on the tip whose label is its species, and is grafted by its classification
  where no tip is ([synonyms](#synonyms), [phylo](#phylo)).

## Why

- The project's biologists adopted the Catalogue of Life as the ground truth for
  taxonomy (head biologist, 2026-11-24), as GBIF has: GBIF's taxonomy is the Catalogue
  of Life's eXtended Release.
- The dataset's names come from sources that disagree: the image directories are named
  by GBIF's earlier backbone (2023), the trees by their builders. One authority
  settles every case the same way, and a departure from it has to be written down
  ([the reviewed lists](#the-reviewed-lists)).
- A pinned release, saved as a table in the repo, makes the classes reproducible: a
  rerun reads the table, not a service that has moved on since.

## How

### The release and its table

`preprocessing/leps/col.py` pins the release by its ChecklistBank key:
`COL_RELEASE = 316691`, the Catalogue of Life 2026-10-16 XR (the eXtended Release,
doi:10.48580/dgzlf), which is the one GBIF runs on. The eXtended Release is the base
release, whose checklist of the Lepidoptera is the Global Lepidoptera Index (with
GloBIS for some families), with names merged in from further sources: ITIS, TAXREF,
national checklists, journal articles.

`data/leps/col_names.csv` holds the release's answer for every name the
pipeline asks about: an image directory's (all its parts), a name a specimen record
is read under, a tree tip's label, a name the reviewed lists use, and the genus of
each — 11,380 names of species and subspecies, and 1,930 of genera. It is built by

```
python -m preprocessing.leps.col
```

(needs the network: ChecklistBank's name-matching API, about a quarter of an hour)
and committed. No step of the pipeline asks a service about taxonomy; they read the
table.

| Column | |
|---|---|
| `name` | the name asked about, in the dataset's form (`genus_epithet`, or with a third part) |
| `col_usage`, `col_id`, `col_status` | the name the release matched, with its author; that name's id in the release; and its status there |
| `species`, `species_id` | the accepted species the name belongs to, and its id in the release; empty for a genus, and where the release does not hold the name |
| `family`, `subfamily`, `tribe` | the release's classification of that species, or of the genus in a genus' row |

An id says which entry of the release a row is, where a name and its author do not (it
holds two authors' names of one spelling):
`https://www.checklistbank.org/dataset/316691/taxon/<id>`. The pipeline reads neither id.

### When the release holds a name

(`col.resolve`.) The release holds a name where it matches a name of that spelling,
as an accepted name, a provisionally accepted one or a synonym, at species rank or
below, in Lepidoptera. The name's species is then the accepted species the matched
name belongs to: itself, the species it is a synonym of, or the species its
subspecies belongs to. A three-part name it holds only the first two parts of is
that species' too. 9,911 of the 11,380 names are held. (A genus is held where the
release matches a genus of that spelling.)

It does not hold a name, and `species` is left empty, where it matches

- nothing, or the genus alone;
- a name spelled another way. Its matcher takes spellings a letter or two apart for
  one name, which joins different species (`archaeoprepona_demophoon` with
  *A. demophon*, `boloria_selenis` with *B. selene*). The reviewed list says which
  spellings are one name;
- several names it cannot choose between, or one it marks as an ambiguous synonym or
  as misapplied;
- a name outside Lepidoptera: another animal's or a plant's name of that spelling
  (its *Sallya* is a fossil snail's genus), or a butterfly it has hung under one
  (*Capys*, under a genus of bugs).

### The species of a name

`col.species_of` gives the species a name is — the class of an image that comes with
the name, and of a tree tip labelled with it:

1. A name the reviewed list reads as another is read as that one (`NAME_ALIASES`).
2. A name the release holds is the accepted species it holds it under, unless the
   reviewed list keeps another name for that species (`COL_EXCEPTIONS`).
3. A name the release does not hold stands as it is, at species level: the species of
   its first two parts, read the same way.

A name is asked whole, so a subspecies goes where the release has it, which may be
another species than its first two parts name: *Heliconius erato petiverana* is the
species `heliconius_petiveranus` there, and *Plebejus anna ricei* a subspecies of
`plebejus_scudderii`.

`data/leps/audit/classes.csv` says, class by class, which kind of name the
class id is ([What](#what)).

### Classification

`col.taxonomy_of` gives a species' family, subfamily, tribe and genus.

- The **genus** is the first part of the species' name. (The release hangs some
  species under a genus of another name than they carry: *Cyllopsis gemma* under
  *Euptychia*.)
- The **family, subfamily and tribe** are the release's classification of the
  species; for a name it does not hold, of its genus, where it holds that.
- For 14 genera the family and subfamily are the reviewed list's instead
  (`COL_GENUS_RANKS`, from NCBI's taxonomy): 4 that the release files with another
  group than their species belong to, and the 10 with the most images among those it
  gives a family and nothing below it ([the reviewed lists](#the-reviewed-lists)).
- A class that none of these gives a family takes its image directory's (46 classes,
  449 images).

8,614 of the 8,660 classes have a family this way, 6,885 a subfamily and 4,738 a
tribe. Family and genus are training targets ([rank_encs](#rank_encs)); subfamily
and tribe only serve to graft a class onto the tree where its genus has no tip
([phylo](#phylo)).

### The reviewed lists

`preprocessing/leps/name_adjustments.py` holds, reviewed by hand, where the dataset's
names are not read off the release as it stands. Each list is the merge of named
groups, one per reason for an entry, and every entry carries a note of what it rests on
(the module's docstring explains the notes' wording). An entry is one of three things:

- **a name reconciled with the release**: a name it does not hold is said to be one it
  does (`NAME_MISSPELLED`, `NAME_OTHER_NAME`), or a tree tip is said to be a species'
  place (`CID_TO_TIP_ADJUSTMENTS`);
- **information the release lacks**: the subfamily of a genus it gives none
  (`COL_GENUS_RANKS_MISSING`);
- **an exception**, where the dataset departs from the release read to the letter
  (`NAME_MISAPPLIED`, `COL_LISTED_TWICE`, `COL_MISSPELLED`, `COL_GENUS_RANKS_MISFILED`,
  `COL_ANOTHER_TAXON`).

**Other checklists.** NCBI, ITIS, GBIF's backbone and national checklists are the
evidence behind many entries. The pipeline queries none of them, but an entry is their
evidence written down, and shapes the classes all the same. They serve three purposes:

- **names the release does not resolve**: which of its names a name is (for 95 of the
  99 names of `NAME_OTHER_NAME` the release holds no entry at all), and which species
  a tree tip's label is;
- **classification the release lacks**: the ten subfamilies of
  `COL_GENUS_RANKS_MISSING`, which are NCBI's;
- **part of the evidence for an exception**, beside what the release itself records
  (the author and year of an entry, its synonyms, the source the entry came from). For
  8 pairs of `COL_LISTED_TWICE` NCBI's synonymy is what ties two entries the release
  holds apart.

Where another checklist only disagrees with the release about a species, the release
stands (`COL_HOLDS_APART`).

| List | Group | Entries | An entry says | Example |
|---|---|---|---|---|
| `NAME_ALIASES`<br>name → name | `NAME_MISSPELLED` | 25 | the name is another spelling of one the release holds | `charaxes_bernadus` → `charaxes_bernardus` |
| | `NAME_OTHER_NAME` | 99 | the name is a species the release holds under another name, mostly another genus name | `icaricia_acmon` → `plebejus_acmon` |
| | `NAME_MISAPPLIED` | 6 | the museums, or the trees, use the name for another butterfly than the one the release files it under | `phyciodes_pulchella` → `phyciodes_campestris` |
| `COL_EXCEPTIONS`<br>species → species | `COL_LISTED_TWICE` | 31 | the release lists the species twice, under two accepted names | `poanes_zabulon` → `lon_zabulon` |
| | `COL_MISSPELLED` | 6 | the release's accepted name is one of two spellings, and not the one in use | `plebejus_acmoin` → `plebejus_acmon` |
| `COL_ANOTHER_TAXON`<br>names | | 3 | the release's one entry of that spelling is another taxon's | `erebia_gorgone` |
| `COL_GENUS_RANKS`<br>genus → family, subfamily | `COL_GENUS_RANKS_MISFILED` | 4 | the release files the genus with another group | `rachana` → Lycaenidae, Theclinae |
| | `COL_GENUS_RANKS_MISSING` | 10 | the release gives the genus a family and nothing below it | `icaricia` → Lycaenidae, Polyommatinae |
| `CID_TO_TIP_ADJUSTMENTS`<br>name → tip, or `None` | `TIP_*` | 141 | which tree tip the species stands on ([synonyms](#synonyms)) | `heliconius_numatus` → `heliconius_numata` |

**Aliases.** `NAME_MISSPELLED` and `NAME_OTHER_NAME` are for names the release does
not hold; they say which name it does hold for the species, and the release then
decides as for any name. An entry is applied only where a source says the two names
are one species: a checklist that holds one as a synonym of the other (NCBI, ITIS,
GBIF's backbone, which filed the dataset's records), or the names in the museums'
own records of the directory's specimens. Two species often share an epithet, so a
shared epithet is no source, nor is a small difference in spelling, a shared author
and year, or a synonymy of the two genera. Entries without a source are kept in the
same file and not applied (`UNCONFIRMED_NAMES`, 67; `UNCONFIRMED_TIPS`, 18): those
names go through the pipeline as they are.

**The other groups.** Only the first two make a class another than the release, read
to the letter, would:

- **Which of the release's species a name is: `NAME_MISAPPLIED`** (6). The museums
  use the name for another butterfly than the one the release files it under: read
  to the letter, the release would put these specimens in a species it holds apart
  from their own. An entry reads the museums' usage of the name, on a source for that
  usage; the release's species stand as they are, and no entry rests on another
  checklist's preferring another species.

  | Name | Read as | The release has the name as | Why not |
  |---|---|---|---|
  | `pyrgus_albescens` | `burnsius_albezens` | a synonym in *Burnsius communis* | the type of *albescens* proved to be *B. communis*; the species long identified under the name is now *B. albezens* (Zhang, Cong, Burns & Grishin 2022), which the release holds (186 records of `pyrgus_communis`) |
  | `phyciodes_pulchella` | `phyciodes_campestris` | a synonym in *Phyciodes tharos*, the pearl crescent | the museums' *pulchella* is the field crescent, which the release holds as *P. campestris*. The name-bearing type of *pulchella* is another butterfly than that of *tharos*, so it cannot be its synonym (Kondla & Guppy 2002, J. Lepid. Soc. 56(3): 171–172); ITIS lists *campestris* as a synonym of *pulchella* (141 records of `phyciodes_tharos`) |
  | `euphydryas_editha_quino` | `euphydryas_editha` | a synonym in *Occidryas chalcedona* | Gunder (1929) put *quino* under *chalcedona*; Emmel, Emmel & Mattoon (1998), on Behr's descriptions and specimens, tied it to *E. editha*, with *E. editha wrighti* as its synonym (US Fish and Wildlife Service 2003, recovery plan, pp. 5–6). The release holds *E. editha wrighti* under *Occidryas editha* itself (210 records of `occidryas_chalcedona`) |
  | `papilio_agestor` | `chilasa_agestor` | the accepted species *Papilio agestor* Godart, 1824 | the museums' name is Gray's of 1831, the tawny mime, a swallowtail the release holds as *Chilasa agestor* (Gray, 1831). Godart's is another author's name, which GBIF's backbone files under a blue: two names of one spelling, not one species listed twice (12 records of `plebicula_escheri`) |
  | `troides_aeacus_formosanus` | `troides_aeacus` | a synonym in *Papilio castor* | the release has confused it with *Papilio castor formosanus*, another author's name (8 records) |
  | `limenitis_camilla` | `ladoga_camilla` | a synonym in *Limenitis reducta* | a tree tip: the white admiral, which the release holds as *Ladoga camilla*; its one *Limenitis camilla* is another author's name (915 images) |

  One such name stays with the release. It files *Hemiargus ceraunus gyas*, with its
  first form *Lycaena gyas*, under *Echinargus isola*, Reakirt's blue, where ITIS and
  the Butterflies of America list hold it as a subspecies of *Hemiargus ceraunus*, the
  Ceraunus blue. Another checklist's preference is no ground for an entry, so the 359
  records of `echinargus_isola` that the museums name *Hemiargus ceraunus gyas*, and
  the one image that comes as `hemiargus_ceraunus_gyas`, are in the class
  `echinargus_isola`: 360 of its 578 images. The pair is kept, unapplied, in
  `COL_HOLDS_APART`.

- **Two accepted entries taken as one species: `COL_LISTED_TWICE`** (31). The release
  holds some species twice, under two accepted names: one original name under two
  genus names (*Lon zabulon* and *Poanes zabulon*) or in two spellings (*Dryas iulia*
  and *Dryas julia*). Its own records say how. For 27 of the pairs, one entry is the
  base checklist's and the other was merged in by the eXtended Release from another
  source, without being matched with the first; for 4, both are the base checklist's.
  Left alone, the species would be two classes, by which of the two names each museum
  used.

  Once a pair is shown to be one name, the class goes by the base checklist's. An
  entry merged in beside a base entry of a similar name is not a duplicate for that,
  nor are two accepted names that share an epithet one species (*Papilio agestor*
  Godart is a blue, *Chilasa agestor* (Gray) a swallowtail). What shows it is in each
  pair's note:

  | The two entries are one name by | Pairs |
  |---|---|
  | the author and year the release gives both: the same, or the same author with the year a variant or missing in one | 20 |
  | the release's synonyms: a name it holds among the synonyms of both entries, or the base entry's name, under another author, as a homotypic synonym of the entry merged in | 3 |
  | NCBI, for an entry merged in without an author: it holds one name as a synonym of the other | 8 |

  These are the grounds of reviewed pairs, not rules that merge names: a shared author
  and year alone join nothing. `data/leps/audit/listed_twice.csv` lists what
  the release records of both entries of every pair: id, status, whether it is the
  base checklist's or merged in, its source, its homotypic synonyms. Two different
  names that the release holds as two species stay two species, even where every other
  checklist holds them as one.

- **The spelling of a species' name: `COL_MISSPELLED`** (6). The species is the
  release's. Its accepted name and one of its own homotypic synonyms are one name in
  two spellings, of one author and year, and the base checklist accepts the one that is
  not in use: *Plebejus acmoin* for *acmon*, *Anthanassa taxana* for *texana*,
  *Hypothyris noinonia* for *ninonia*, *Limenitis weidermeyerii* for *weidemeyerii*,
  *Memphis morvus* for *moruus*, *Quadrus cerealis* for *cerialis*. The class goes by
  the synonym's spelling, which the museums' records, GBIF's backbone and NCBI use (22
  of the 1,173 images come under the accepted one); the class table keeps the release's
  own.
- **A wrong match kept out: `COL_ANOTHER_TAXON`** (3). The release's one entry of that
  spelling is another author's name (`erebia_gorgone`, `papilio_telamon`), or files a
  nymphalid as a synonym of a skipper (`euryphura_chalcis`). This only keeps the name
  from another taxon's entry: it stays a name the release does not hold, and its class
  is not a species of the release.
- **The classification of a genus: `COL_GENUS_RANKS`** (14). Four entries overrule the
  release, whose own records show the genus misfiled. *Ninguta*, *Nosea* and
  *Sinonympha* were merged in from the Catalogue of Life China with a family
  Satyridae, which the base checklist has as the subfamily Satyrinae of Nymphalidae.
  The hairstreak *Rachana jalindra* is in Hesperiidae, while the release holds its
  original name in *Amblypodia*, a genus it has in Lycaenidae: Theclinae (the species'
  tip stands among the lycaenids). Ten add a subfamily, NCBI's, where the release gives
  the genus a family and nothing below it, and contradict nothing: none of these
  genera has a tip on the trees, and their species would be grafted at their family's
  root (*Icaricia*, *Helleia*, *Pseudoaricia*, *Plebicula* and six smaller ones).
  Without these ten the species are placed one rank coarser, and nothing else changes.
  No tribe is given: NCBI's tribes are not always the release's for the same
  butterflies.

`COL_HOLDS_APART` (50 entries, not applied) lists the pairs of names that a source of
ours holds as one species and the release as two: most are a subspecies that the
release holds as a species (`thecla_pudica`, which the museums record as *Strymon
melinus pudica*). The release decides, so they are two classes; the list is what to
put to the biologists if an exception is wanted.

### Specimen records

The image directories carry the species GBIF's earlier backbone accepted for the
name it filed a record under. That reading is not the release's, and not always the
museum's: the backbone lumped species the release holds apart (57 records of
`lethe_eurydice` are *Lethe appalachia*), filed subspecies under a species the
release does not have them in (125 records of `hesperia_comma` are *Hesperia
colorado leussleri*, of the release's `hesperia_harpalus`), and took one butterfly
for another of the same name (133 records of `tirumala_petiverana` are *Heliconius
erato petiverana*; 29 of the sooty copper's directory are *Brintesia circe*).

`data/leps/record_adjustments.csv` lists the 3,006 specimen records, in 51
directories, whose museum name is, in the release, another species than their
directory's. Each is read under its museum's name (`read_as`): its images belong to
that species' class, wherever they sit. Two records are left out (no `read_as`), for
want of a species their museum's name can be read as: *Brenthis morrisii*, a name no
checklist holds, which GBIF matched to *Brenthis mofidii* by spelling; and
*Acrophthalmia leuce* Doherty, 1891, where the one *Acrophtalmia leuce* the release
holds is Felder's of 1867.

- **Which records.** Every record of the dataset that GBIF filed under another name
  than its directory's was screened by that name
  (`data/leps/audit/gbif_record_names.csv`). Those whose name the
  release holds under another species than the directory's had their own record read
  at GBIF, which keeps each museum's record verbatim: 7,449 records.
- **How a museum's name is asked.** Whole, as any name. A subspecies the release does
  not hold as written is asked for under its genus alone (*Lycorea halia discreta* is
  held as *Lycorea discreta*, a subspecies of *L. cleobaea*), and failing that for
  its species. `read_as` is the name the release holds.
- **When a record is on the table.** Only where that gives another species than its
  directory's. A name the release does not hold, or holds only as another author's
  name of that spelling (the museum's record gives the author), is no ground to move
  a record: it stays with its directory.
- **Columns.** `uuid`, the images CSV's id of the record; `gbif_key`, the GBIF record
  its name was read from (`https://api.gbif.org/v1/occurrence/<gbif_key>/verbatim`);
  `directory`; `identified_as`, GBIF's name for the record; `label`, the name in the
  museum's own record (the `scientificName` GBIF keeps verbatim, not a reading of
  the paper label); `read_as`; `evidence`, what the release holds the name as, and
  for a name a reviewed list reads, which list, with what the release itself holds
  the name as.

`data/leps/audit/records_read.csv` keeps all 7,449 records that were read,
with the museum's name and the outcome, so that an identification is on record
whether or not it changes a class. What the release says, what a reviewed list does
to that, and the class are kept apart: `read_as`, the name the museum's is read as;
`col_usage` and `col_id`, the release's entry for that name; `col_species` and
`col_species_id`, the accepted species it holds it under; `reviewed`, the entries of
the reviewed lists applied on the way; `class`; and `outcome`:

- 3,004 are read apart from their directory, 549 of them by a reviewed list's reading of
  the museum's name;
- for 4,273 the release holds the museum's name under the directory's own species
  (1,856 records of `ochlodes_venata` are *Ochlodes sylvanus*, a synonym of
  *O. venata* there);
- for 11 it is a reviewed list that reads the name as the directory's species (the 8
  *Troides aeacus formosanus*, which the release itself files under *Papilio castor*);
- for 124 the release does not hold the name; for 34 it holds it as another
  author's; one has no species name; these stay with their directory;
- two are left out.

### What to expect of the release

- **Species are the release's.** Where the release holds the name, a class is a species
  as this pinned release draws it. That need not be the species of a museum's own
  determination, or of another checklist.
- **Old names.** The release keeps many older combinations as accepted names, and
  the classes go by them: `lysandra_coridon`, `eurodryas_aurinia`,
  `clossiana_euphrosyne`, `occidryas_editha`. A species the release holds twice goes by
  the base checklist's name, mostly the older one (`clossiana_frigga`, not
  `boloria_frigga`). 93.5% of the images keep the name of their directory as their
  class's.
- **Species the museums record as subspecies.** It holds as species many taxa that
  the museums, and other checklists, record as subspecies, so some familiar species
  are several classes: `strymon_melinus` and `thecla_pudica`, `limenitis_arthemis`
  and `limenitis_astyanax`, `lycaena_phlaeas` and `lycaena_hypophlaeas`.
- **Names it does not hold.** 553 classes (4,714 images, 1.1% of the dataset) go by a
  name the release does not hold; 555 image directories (4,697 images) are named by
  one that no reviewed alias reads. Each is a class under its own name, classified by
  its genus where the release holds that.
- **Finer genera than the trees'.** The trees were labelled with broad modern genera
  (*Lycaena*, *Callophrys*, *Satyrium*), where the release keeps older, narrower ones
  (*Tharsalea*, *Mitoura*, *Incisalia*, *Harkenclenus*). A class without a tip is
  grafted beside the tips of its genus ([phylo](#phylo)), and a tip counts for the
  genus the release has its species in, whatever genus its label carries: a species
  the release holds under another genus name than the trees is found by its tips all
  the same. What that cannot reach is a genus of the release that no tip's species is
  in: *Tharsalea* (15 classes, 1,897 images), *Mitoura* (9 classes, 978 images),
  *Incisalia* (7 classes, 610 images), *Harkenclenus* (1 class, 132 images). Their
  species are left to their tribe or subfamily, which the release gives unevenly: 349
  classes (11,176 images) are grafted above genus level. That is a coarser place on
  the tree, not a wrong one. Grafting such a genus among the tips of the broader genus
  it was split from would put its species inside the crown of that genus' sampled
  tips, which is a statement about the clade and not about names: no such bridge is
  made here, and one would need a source for the relationship, the tips that anchor
  it, and a record that the placement came from it.
- **A genus graft is as broad as the genus.** A class without a tip is grafted at the
  common ancestor of the tips whose species the release has in its genus, so `genus`
  in the class table names the rank that placed the class, not how narrow the place
  is. The base checklist's *Thecla* holds 125 of the classes; the 17 that stand on a
  tip carry the labels of 17 genera of the trees, and the other 108 are grafted at the
  ancestor those tips share. *Euptychia* is the same on a smaller scale (48 classes,
  13 tips under 7 genus labels). A tip counts for the genus of the class that stands
  on it: the tip `sloperia_proto` is the place of `syrichtus_proto` and anchors
  *Syrichtus*, and `muschampia_staudingeri`, with no tip of its genus, is placed by
  its subfamily.
- **Its matcher.** It joins spellings a letter apart and returns another author's
  name of the same spelling without saying so. `col.resolve` refuses the first. The
  second cannot be told from the table: the names the release files under a species
  of another epithet were compared by author with GBIF's backbone, which gave the
  three `COL_ANOTHER_TAXON` names and `limenitis_camilla`. That comparison does not
  see another author's name the release holds as an accepted species of its own
  (`papilio_agestor`, found by the authors in the museums' records).

### Moving to another release

Change `COL_RELEASE`, rebuild the table (`python -m preprocessing.leps.col`) and run
`tests/unit/test_leps_preprocessing.py`: its tests over the reviewed files fail for
an alias the new release makes needless, an exception it no longer has ground for,
a pair of `COL_LISTED_TWICE` whose entries are not the ones on record
(`data/leps/audit/listed_twice.csv`, to be read from the new release again), and a record on the
table that the release now holds under its directory's species. They do not find what
the new release adds: the records that GBIF filed under another name than their
directory's have to be screened against the new table again ([specimen
records](#specimen-records)). Then regenerate the metadata (`./setup.sh`, or its
Lepidoptera block).


# cids2commons

Resolves a common (vernacular) name for each class via the GBIF API.

**Shared:** `preprocessing/common/cid2commons.py` (`build_cids2commons`)

`build_cids2commons` matches each scientific name with GBIF
(`species/match` → `species/{key}/vernacularNames`) and keeps the English
vernacular name most of GBIF's sources use, out of the taxon's whole list (GBIF
holds one record per source, and serves them 20 at a time by default, sorted by
name across every language — a widely named species' first page has few of its
English names, if any). GBIF keeps vernacular names per name record, and a species'
records do not share them: when the record the name matches has no English name, the
species' other records are pooled instead — the accepted species and its species-rank
synonyms (*Fixsenia pruni* has none of its own and takes "Black Hairstreak" from
*Satyrium pruni*). Only an exact species-rank match counts: a name GBIF can't
resolve is matched at a higher rank (as far up as the kingdom), and a name it does
not hold is matched fuzzily onto the nearest spelling it does hold, which may be
another species (the butterfly `pieris_pallida` lands on the shrub *Pieris polita*,
"Japanese pieris"). Neither vernacular is the species' common name, so that class
gets no common name. A lookup that GBIF does not answer (after the session's retries)
fails the step: it is not recorded as a class without a common name.

**Only `leps` runs this step.** CUB resolves common names inside its
`class_data` step (from the dataset's `.mat` file + GBIF).

### Lepidoptera
```
python -m preprocessing.leps.cids2commons
```
- **Requires:** Lepidoptera images CSV; `data/leps/col_names.csv`;
  `data/leps/record_adjustments.csv`; internet access (GBIF API)
- **Produces:** `preprocessing/leps/intermediaries/cids2commons.pkl`

Classes are the species that hold at least one of the dataset's images
(`species_ids.get_cids_leps`). An image's species is the species its name is in the
Catalogue of Life ([Catalogue of Life as ground
truth](#catalogue-of-life-as-ground-truth)); the name an image comes with is its
directory's, all its parts, unless the reviewed table reads its specimen record
under the museum's own name ([specimen records](#specimen-records)). A species with
no such image is not a class, so every class in `class_data`, the tree, `rank_encs`
and the splits has an image.

The dataset's images (`species_ids.load_imgs`) are the images CSV's dorsal images,
one per specimen record, as the reviewed table of records leaves them:

- **Dorsal** — `class_dv` is `dorsal` with a `confidence_dv` of at least
  `CONF_DORSAL_MIN` = 0.9 (about half of the less confident ones are undersides),
  and the source's own `position`, where set, is not `ventral`.
- **One per specimen record (`uuid`)** — a record's images are mostly
  near-duplicate photos of the one specimen, which a split's per-image draw would
  otherwise put on both sides of the ID evaluation. A record keeps only its most
  confidently dorsal image (`confidence_dv`; ties go to the first file name):
  where its images are the specimen's two sides, the underside the classifier
  took for dorsal is usually the less confident one.
- **Read under its museum's name, or left out** — a record on the reviewed table.
- **Butterflies** — a species the release has in the moth family Castniidae is left
  out (`FAMILIES_LEFT_OUT` in `preprocessing/leps/species_ids.py`): four species, 242
  images. Their specimens came in with the butterflies under a genus name that is the
  castniids' and a butterfly's too (`nymphalidae/elina_*`, which the museums record as
  *Castnia*), and under `papilionidae/papilio_licus` (two records the museum names
  *Papilio linus* Cramer, 1779, another castniid). The trees are of butterflies: no
  tip is of the family, so its species would hang at the root of the tree, as far from
  one another as from any butterfly. Leaving the family out is the scope of the
  experiment, set by the trees; the release's classification of these species is taken
  as it is.

Common names are looked up under the names of a class's directories, the one holding
the most of its images first (of two holding as many, the one that is not named as
the class), and failing those under the class id. GBIF keeps a species' common names
under the name its own backbone accepts for the species, which is what the
directories are named by; a class id is mostly the Catalogue of Life's name, often an
older combination that GBIF holds as a synonym, with a poorer list of common names or
another species' (it has "Madeiran Speckled Wood" under *Pararge megera*, the wall
brown, whose images sit in `lasiommata_megera`). A directory that a record is only
read out of is another species' and is not asked for the class; nor is a name of
three parts: a subspecies' common name is not its species'.

`data/leps/audit/` holds the record of the scratch run that validated the
pipeline as it stands (446,596 images, 8,660 classes). `classes.csv` is its
class table. Each class has its images and the names read into it, and, each apart:

- `name`: whether the class id is an accepted species name of the release, one
  respelled (`COL_MISSPELLED`), or a name the release does not hold;
- `col_species`, `col_species_id`: the accepted species the release holds the class's
  names under, with their ids — empty for a class it holds no name of, and two for a
  class a reviewed list takes two of its species for;
- `reviewed`: the entries of the reviewed lists applied to its names;
- `placement` (`tip`, or the rank of the taxon it is grafted by, which is not a measure
  of how narrow its place is), with `tip_leps` and `tip_nymph`,
  the tip it stands on in each source tree: a class with a tip there and another
  placement lost it to the merge of the trees ([phylo](#phylo));
- its family, subfamily, tribe and common name.

`records_read.csv` is every specimen record whose museum name was read
([specimen records](#specimen-records)), and `gbif_record_names.csv` the screen
they came of: the name GBIF files a record under, mostly a synonym or a subspecies
name, for 69,647 records in 1,564 directories (`uuid`, `folder`,
`gbif_scientific_name`, `gbif_rank`, `gbif_status`). `listed_twice.csv` is what the release records
of the two entries of every `COL_LISTED_TWICE` pair ([the reviewed
lists](#the-reviewed-lists)). `validation.txt` gives the commands of the run and of its
tests, with their results. A regenerated `metadata/leps` can be
checked against the class table; a difference is a change to the reviewed files or
the pinned table.


# synonyms

**Only `leps` runs this step.** It finds the tree tips the classes stand on and
builds `preprocessing/leps/intermediaries/synonyms.pkl`, a map per source tree:
`{"leps": {tip: cid}, "nymph": {tip: cid}}`, consumed by the phylo step.

```
python -m preprocessing.leps.synonyms
```
- **Requires:** both raw trees (`data/leps/tree_renamed_full.tre`,
  `data/leps/tree_nymphalidae_chazot2021_all.tree`); Lepidoptera images CSV;
  `data/leps/col_names.csv`; `data/leps/record_adjustments.csv`
- **Produces:** `preprocessing/leps/intermediaries/synonyms.pkl`

A class goes by the Catalogue of Life's accepted name for its species, where the
release holds it; the trees were labelled by their builders, often with another name
of the species (the tree has `boloria_euphrosyne` where the class is
`clossiana_euphrosyne`). The phylo step renames each tip found here to its class id,
so that the class takes the tip's place on the tree instead of being grafted.

- **A tip is the species its label is in the release**, read as any other name is
  (`col.species_of`): a subspecies label is its species', and a label the release
  holds under another accepted name is that species'. A tip is used where its
  species is a class. 3,202 of the 8,660 classes stand on a tip of a source
  tree.
- **The reviewed list says it for a label the release does not hold**
  (`CID_TO_TIP_ADJUSTMENTS` in `preprocessing/leps/name_adjustments.py`, 141
  entries): the tree spells the name another way (`TIP_RESPELLED`:
  `heliconius_numatus` stands on `heliconius_numata`), or holds the species under a
  genus name the release lacks (`TIP_OTHER_GENUS`: mostly later splits, *Mycalesis*
  into *Mydosama*, *Acraea* into *Telchinia*), or the two trees name it differently
  and the release holds neither label (`TIP_NYMPH_TREE`, `TIP_LEPS_TREE`). One label
  is older than its species' name: the tip `burnsius_albescens` is the voucher
  NVG-7554, which Zhang, Cong, Burns & Grishin 2022 place in *Burnsius albezens*. As
  for an alias, an entry needs a source saying the tip is the species; the ones
  without are kept and not applied (`UNCONFIRMED_TIPS`).
- **Several tips of one class.** The release holds as one species many that the
  trees keep apart, so several tips of a tree can be one class. Its tip is the one
  the reviewed list gives it (`TIP_MUSEUM_NAMES`: the tip that the museums' names
  for the directory's records carry); else the one labelled with the class's own
  name; else the only one carrying its epithet (the species under another genus
  name). Where none of these singles one out, the step fails until the class is
  given a tip, or none, in the reviewed list: nothing picks among tips by the order
  of their names.
- **No tip.** The list can also give a class no tip (`TIP_NONE`, `None`): the
  release holds one or several tips under the species, and none is taken as its
  place on the tree (`taygetis_andromeda`, whose records carry the names of two
  tips). The class is grafted by its classification. This only withholds a
  placement; which species a name is stays the release's to say.
- **Two trees.** They are handled apart, and each has its own map: a class may stand
  on a tip of each, and the phylo step's merge of the trees decides which of the two
  places it. A tree's map is for that tree alone. The two trees can give one class
  tips of different labels (`poladryas_minuta` stands on `poladryas_arachne` on the
  Lepidoptera tree, and on `poladryas_minuta` on the Nymphalidae tree, which has both
  labels): one tree's map applied to the other would put the class on two of its
  tips.


# class_data

Builds `class_data.pkl`: a mapping `cid -> {rank: value, ..., "common_name": ...}`
that is the source of truth for class taxonomy throughout preprocessing and
training. Available taxonomic ranks vary by dataset.

### Lepidoptera
```
python -m preprocessing.leps.class_data
```
- **Requires:** `preprocessing/leps/intermediaries/cids2commons.pkl`; Lepidoptera
  images CSV; `data/leps/col_names.csv`;
  `data/leps/record_adjustments.csv`
- **Produces:** `metadata/leps/class_data.pkl`

Ranks: `family`, `subfamily`, `tribe`, `genus`, `species`, `common_name`. A class
id is the name the species goes by, and `species` — the name the text side of
training uses — is that same name: the Catalogue of Life's accepted name for the
species, or the name itself where the release does not hold it ([Catalogue of Life
as ground truth](#catalogue-of-life-as-ground-truth)).

- `family`, `subfamily` and `tribe` are the release's classification of the species
  (`col.taxonomy_of`); for a name it does not hold, its genus'; for 14 genera, the
  reviewed list's (`COL_GENUS_RANKS`). A rank none of them gives is `None`.
- `genus` is the first part of the class id.
- The image directories file some genera under another family (riodinids under
  `lycaenidae/`), so a class's directory gives its family only where nothing else
  does. Such a class has no subfamily or tribe.


### CUB
```
python -m preprocessing.cub.class_data
```
- **Requires:** CUB `att_splits.mat` (`data/cub/xlsa17/data/CUB/`);
  internet access (GBIF API)
- **Produces:** `metadata/cub/class_data.pkl`

Ranks: `order`, `family`, `genus`, `species`, `common_name`. CUB has no separate
`cids2commons` step: common names are parsed from the class names in the `.mat`
file, corrected via a small manual map (`COMMON_NAME_CORRECTIONS`) for names GBIF
can't resolve or resolves to the wrong species (ambiguous vernaculars like
"Nighthawk"), then queried against GBIF (its Backbone Taxonomy first, falling back
to the whole result of a search across every checklist GBIF holds if the backbone
hit is unusable — results are never merged field-by-field) to resolve
`order`/`family`/`genus`/`species`.
Bird hits (`class == "Aves"`) are preferred and extinct taxa are dropped.


# phylo

Builds `tree.pkl`: a `Bio.Phylo` tree whose terminals are class IDs, used to
derive phylogenetic learning signal. Classes present in `class_data` but missing
from the raw tree are grafted on. Each pipeline also saves `tree_prepoly.pkl`
to its `intermediaries/` directory: the trained-on tree minus the polytomy grafts
(real placements only, pruned to `class_data`), kept for visualization. The
Lepidoptera pipeline saves `tree_placements.pkl` there as well, class id -> how the
class came by its place: `"tip"` (it stands on a tip of a source tree) or the rank
of the taxon it was grafted by (`"genus"`, `"tribe"`, `"subfamily"`, `"family"`,
`"root"`).

**Shared:** `preprocessing/common/phylo.py`
- `augment_tree_with_polytomies` — inserts each missing class as a polytomy where its
  most specific taxon with a tip on the tree sits: its genus if the genus is on the
  tree, else its tribe, subfamily, family, and finally the root. A taxon with two or
  more tips on the tree takes missing members at those tips' most recent common
  ancestor; one with a single tip, at that tip's nearest ancestor that also holds a tip
  of another taxon of the rank (where the taxon splits from its nearest neighbour).
  Every tip of the taxon counts, so the placement does not depend on tip names or
  order. Which taxa a tip belongs to comes from a separate tip-taxonomy map, not from
  the tip's name; tips absent from it locate nothing. Every inserted tip is extended
  to the mean pre-graft tip depth of the clade it joins.
- `find_graft_points` — the node each missing class attaches at, and the rank of
  the taxon that puts it there.
- `prune_tree` — drops tips not in `class_data`.

### Lepidoptera
```
python -m preprocessing.leps.phylo
```
- **Requires:** Lepidoptera raw tree (`data/leps/tree_renamed_full.tre`); Nymphalidae
  raw tree (`data/leps/tree_nymphalidae_chazot2021_all.tree`); `metadata/leps/class_data.pkl`;
  `preprocessing/leps/intermediaries/synonyms.pkl`; `data/leps/col_names.csv`
- **Produces:** `metadata/leps/tree.pkl`,
  `preprocessing/leps/intermediaries/tree_prepoly.pkl`,
  `preprocessing/leps/intermediaries/tree_placements.pkl`

The Leps tree is the global backbone. Both raw trees are read as they are labelled
(a few stray tips of the Nymphalidae newick are pruned), and in each the tips the
[synonyms](#synonyms) step found for that tree are renamed to their class ids, so
those classes take their real tree placements instead of being polytomy-grafted. A
class stands on one tip: the step fails if a tree carries a name twice after the
renaming, or if the tips of the finished tree are not the classes, each once. (The
phylo targets index the tree's tips by class id, and fail the same way on a tree that
carries a class on two tips: both would be written into its one row of the
covariance matrix.)

Every tip's taxonomy (`build_tip_data`) is read from the Catalogue of Life the way a
class's is. A tip a class stands on has the class's. Any other has the release's for
the species its label is (`col.species_of`, `col.taxonomy_of`): a tip counts for the
genus the release has its species in, not for the one in its label (`boloria_selenis`
locates *Clossiana*), so that classes and tips are placed in one system of names.
Tips the release gives no family are left unlabelled and locate nothing. This map
decides which tips are Nymphalidae in the merge and where each taxon sits when
missing classes are grafted.

The Nymphalidae tree's Nymphalidae clade is merged in
(`combine_trees_leps_nymph`) without branch-length scaling; the outgroup tips of
other families it is rooted with are left out (they would set the height the
attachment has to accommodate, pushing it a node above where the Leps tree's own
Nymphalidae sit, and they carry no placement the backbone lacks). The clade replaces
the Leps tree's own Nymphalidae tips: it is attached at the lowest ancestor on the
Leps Nymphalidae path that keeps terminal depth ultrametric, and the Leps Nymphalidae
tips are pruned. Two kinds of tip that a class stands on in a source tree are left
off the merged tree, and the class is placed as a polytomy by its taxonomy like any
other missing class:

- a Leps-only Nymphalidae tip, for which the clade has no placement: its placement on
  the Leps tree is not carried over (116 classes, 4,590 images);
- an outgroup tip of the Nymphalidae tree, of a species the Leps tree lacks: that tree
  places it against the Nymphalidae, not within its own family (6 classes,
  2,645 images, 1,249 of them `quercusia_quercus`, on the tip `favonius_quercus`).

These are losses of the merge, not of the names: the species is found on a tip, and
the class table shows the tip beside the placement.

Missing classes are then added as polytomies and the tree is pruned to
`class_data`. Of the 8,660 classes, 3,080 stand on a tip of the merged tree; 5,231
are grafted by their genus, 153 by their tribe, 144 by their subfamily and 52 by
their family. None hangs at the root: every class has at least its family on the
trees.

### CUB
```
python -m preprocessing.cub.phylo
```
- **Requires:** CUB raw tree (`data/cub/1_tree-consensus-Hacket-AllSpecies-modified_cub-names_v1.phy`);
  Jetz et al. posterior sample (`data/cub/AllBirdsHackett1.tre`, fetched by
  `data_setup/cub/dataset.sh`); `metadata/cub/class_data.pkl`; internet access
  (GBIF API, only when the Jetz cache needs rebuilding)
- **Produces:** `metadata/cub/tree.pkl`,
  `preprocessing/cub/intermediaries/tree_prepoly.pkl`,
  `preprocessing/cub/intermediaries/jetz_cache.pkl.gz`

The consensus backbone's tip names are normalized to class ID formatting (strip the
leading prefix, lowercase, spaces → underscores). The backbone covers 190 of the 200
classes; the 10 missing species are filled in from the Jetz et al. (birdtree.org)
Hackett Stage2 posterior sample: each is attached as sister to its majority-rule
attachment clade across the 1000 posterior trees, at the median attachment age
(class IDs are bridged to Jetz's 2012-era tip names via GBIF synonyms). Backbone
placements and branch lengths are untouched. Any class that still can't be placed
falls back to polytomy grafting, then the tree is pruned to `class_data`.

The GBIF cid→Jetz mapping and the pruned posterior sample are cached together in
`preprocessing/cub/intermediaries/jetz_cache.pkl.gz` (~3.5 MB, ignored by git) and
rebuilt automatically when the file is missing or the class set changes, so re-runs
skip both the GBIF calls and the 464 MB posterior parse. Delete the file to force a
rebuild.


# rank_encs

Builds `rank_encs.pkl`: per-rank `bidict`s mapping each rank value to a contiguous
integer key, used to generate intermediate hierarchical targets during training when discrete
hierarchical-taxonomic loss is used.

**Shared:** `preprocessing/common/rank_encs.py` (`build_rank_encs`)

Encodings are deterministic: every rank's keys follow its sorted distinct values
in `class_data`. `species` values are one per class. Each dataset's entry point
just declares which ranks to encode.

| dataset | command                                   | ranks                              |
|---------|-------------------------------------------|------------------------------------|
| `leps`  | `python -m preprocessing.leps.rank_encs`  | `family`, `genus`, `species`       |
| `cub`   | `python -m preprocessing.cub.rank_encs`   | `order`, `family`, `genus`, `species` |

- **Requires:** `metadata/DATASET/class_data.pkl`
- **Produces:** `metadata/DATASET/rank_encs.pkl`


# split_gen

Generates the train/validation/test split bundle for each dataset, with both
in-distribution (ID) and out-of-distribution (OOD) evaluation partitions.

**Shared:** `preprocessing/common/split_gen.py` (`GenSplitDataManager`,
stratified samplers, `generate_splits`)

**Config:** `config/preprocessing/split_gen.yaml`
- `split` — label for the output directory (default `main7`)
- `seed` — RNG seed
- `DATASET.alloc-frac` — fraction of units drawn into each eval partition, per
  dataset (`cub`, `leps`)
- `DATASET.ood-tol-frac` — tolerance on OOD example volume vs. target, per
  dataset; the OOD draw is a random search over seeds until within tolerance
  (too small ⇒ never terminates). `1.0` switches the search off: no draw is
  further than that from the target, so the first one is taken
- `size-dev` — partition size of the `dev` split
- `nst-names` / `nst-seps` — n-shot bucket names and separators

**Figure config:** `config/render/strat_dist.yaml` — how the split's figures are
drawn, per dataset; read at every render (split generation and
[re-rendering](#re-rendering-the-figures))
- `DATASET.plot-width` — width of the dataset's `strat_dist_{id,ood}.png`
  plots, in inches (the legends sit outside it)
- `DATASET.dpi` — raster resolution of the dataset's
  `strat_dist_{id,ood}.png` plots, in dots per inch
- `DATASET.marker-heights.{source,allocated,remaining}` — heights of the tick
  markers of the dataset's `strat_dist_{id,ood}.png` plots, in points, by the
  role of the set in its subplot: the set the subplot splits (`source` — Full
  above, TrainVal below), the set split off it (`allocated` — ID / OOD Test
  above, ID / OOD Val below) and the set left of it (`remaining` — TrainVal
  above, Train below)
- `DATASET.{id,ood}.marker-width` — width of the tick markers of the
  dataset's `strat_dist_{id,ood}.png` plot
- `DATASET.{id,ood}.legend-marker-width` — width of the markers in that
  plot's legends

Each dataset is invoked the same way and produces the same outputs:
```
python -m preprocessing.DATASET.split_gen
```
- **Requires:** `metadata/DATASET/class_data.pkl`; dataset image data on HiPerGator;
  for `leps`, `data/leps/col_names.csv` and
  `data/leps/record_adjustments.csv` (an image is indexed under the class
  its name is in the Catalogue of Life)
- **Produces:**
  - `metadata/DATASET/splits/<split>/split.pkl` + `figures/*`
  - `metadata/DATASET/splits/dev/split.pkl`

A `split.pkl` bundles the per-partition data indexes (`train`, `val.id`,
`val.ood`, `trainval`, `test.id`, `test.ood`), the class-ID↔encoding map, n-shot
tracking buckets, per-class counts (train and trainval), image normalization
stats (train, trainval and whole), and the allocation records of the eval
partitions (`allocs`, by `val_id`, `test_id`, `val_ood`, `test_ood` — see
[Stratified splitting](#stratified-splitting)). The `dev` split mirrors the
partition keys and takes the first `size-dev` examples of each; it carries the
full split's normalization stats and allocation records.

### Re-rendering the figures

```
python -m tools.regen_split_figs [DATASET]
```
redraws `metadata/DATASET/splits/<split>/figures/` (`<split>` as the config names
it) — of the one dataset named, or of every dataset when none is — from the
saved `split.pkl` and `class_data.pkl`, without regenerating the split: nothing
is resampled, no image is decoded, the raw dataset is not needed and `split.pkl`
is only read. Split generation and this tool draw the figures through the same
function (`generate_figures` in `preprocessing/common/split_gen.py`), so an edit
to the plotting code or to `config/render/strat_dist.yaml` takes effect for an
already-generated split.

### Normalization stats

`norm_stats` holds the per-channel RGB mean and std (on the `[0, 1]` pixel scale)
of the `train`, `trainval` and `whole` partitions, as
`{partition: {"mean": (R, G, B), "std": (R, G, B)}}`. A trial run with
`img-norm: dataset` (`config/train/general.yaml`) normalizes images with the
stats of the partition it trains on instead of the base model's own.

They are computed in one pass over the split's images (`compute_norm_stats`): the
partitions are nested, so each image is decoded once into running sums and each
partition's stats are read off as its last image lands. Every image carries equal
weight regardless of resolution. Decoding runs on every CPU of the allocation, so
this step scales with the CPU count: about 5 CPU-ms per `leps` image, i.e. ~6 min
for the full `leps` split on 8 CPUs (it is the bulk of that dataset's split
generation).

### Stratified splitting

For ID/OOD partitions that aren't predefined by the dataset, each partition is
drawn with a two-stage stratified sampler. The sampler draws *units* out of
*strata*: for an OOD partition the units are classes and the strata their
superclasses (a class's penultimate rank); for an ID partition the units are
examples and the strata their classes.

1. **Sparse stratified split** (custom). Strata are grouped by unit count.
   The sampler draws proportionally from the smallest groups first (e.g. 7 of
   every hundred 1-unit strata at a 7% target), ensuring the long tail is
   represented. Without this, standard stratified splitters leave low-count
   strata completely unsampled, biasing evaluation away from few-shot
   performance.
2. **Standard stratified split** (sklearn `train_test_split`) for the remaining
   larger strata, where it behaves well.

The `strat_dist_{id,ood}.png` plots rule a dashed vertical line down each subplot
where its draw passed from the first stage to the second: a subplot sorts its
strata by size (descending), so the strata right of the line were the sparse
stage's and those left of it sklearn's. The line sits past the last stratum when
none was small enough for the sparse stage, and a subplot of a set that was not
sampled (CUB's predefined test sets) has none. The line runs beneath the data
markers. Under each subplot's legend is a note on the draw it shows: `D` over `|U_r|`, the
units the draw was to take over the units of the pool it started from (classes
out of the pool's classes for OOD; examples out of those of the pool's
multi-example classes for ID); `+N singletons`, the examples of the single-example
classes an ID draw set aside rather than put in its pool, when there were any; and
`f`, the fraction of the whole dataset the set was to hold.

Split generation records all of this as it draws, one *allocation record* per eval
partition, in `split.pkl` (`allocs`) — which is where the plots, re-rendered ones
included, take the line and the note from:

- `n_draws` — the units the draw was to take (`D`)
- `n_units` — the units of the pool the draw started from (`|U_r|`)
- `n_singles` — the units set aside before the draw: the examples of
  single-example classes, for ID; none for OOD
- `alloc_frac` — `alloc-frac` as the split was generated with it (`f`)
- `sparse_cutoff` — the stratum size up to which the sparse stage drew

A partition that was predefined rather than drawn (CUB's test sets) has the record
its draw would have had: its own size over the pool it would have been drawn from,
`alloc_frac` the share of the dataset's classes (OOD) / examples (ID) it holds, and
no sparse cutoff (`None`). Its note carries a padlock after `f`.

Within a single partition draw, OOD is drawn first (classes held out as unseen,
stratified by superclass: each superclass gives up its share of classes, so only a
superclass whose single class is drawn is held out whole, and most OOD classes share
their superclass with classes in train), then ID (examples held out from seen classes;
singletons are excluded from the ID draw so they don't leak into eval, which would
effectively render them OOD examples, then rejoined into train). For datasets that
draw their own test partition, this whole procedure runs twice — once for test,
once for val — so the overall sampling order is:

1. OOD test
2. ID test
3. OOD validation
4. ID validation

Each draw partitions off a fraction of what remains, so earlier draws take
priority: test is carved out before validation, and unseen (OOD) classes before
held-out (ID) examples. The exception is CUB, whose ID/OOD test partitions are
predefined and well-established in the relevant literature (taken from
`att_splits.mat`); for CUB, only the validation partitions are sampled (steps 3–4).

n-shot buckets track how many classes fall into each shot range (for monitoring
robustness to class imbalance), and summary/distribution figures are written
alongside the full split (the `dev` split has none). Two bucket sets are built, each pairing a shot-count
partition with the ID eval partition it scores:

- **`train/val`** — ID-`val` classes, bucketed by their **`train`**-partition
  example cardinality.
- **`trainval/test`** — ID-`test` classes, bucketed by their **`trainval`**-partition
  example cardinality.

### Dataset nuances

- **Lepidoptera** — penultimate rank is `genus`. Image pointers are the dataset's
  images (`species_ids.load_imgs`: the images CSV's dorsal images, one per specimen
  record — see [cids2commons](#cids2commons)). A class takes its images
  from every family directory that holds them (its family is the Catalogue of
  Life's, not the directory's). Per-example metadata
  (`sex`) is attached from the same CSV. Both test and val partitions are
  sampled.
- **CUB** — penultimate rank is `genus`. The ID/OOD **test** partitions are taken
  from CUB's predefined `att_splits.mat` (`test_seen` / `test_unseen`), so only
  the validation partition is sampled. Its OOD draw is the first one
  (`cub.ood-tol-frac: 1.0`): the pool's classes are near-equal in size and have
  already given their test examples up, so no draw of them comes within a useful
  tolerance of `alloc-frac` of all examples.
