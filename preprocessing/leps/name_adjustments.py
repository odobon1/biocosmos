"""
Reviewed by hand: where the dataset's names are not read off the Catalogue of Life as it stands.

The Catalogue of Life is the primary authority for the dataset's taxonomy (col.py pins the release): a name is
the accepted species the release holds it under, classified as the release classifies it. These lists are the
only other say, and an entry is one of three things:
- A name reconciled with the release. A name the release does not hold is said to be one it does
  (NAME_MISSPELLED, NAME_OTHER_NAME), and the release then decides as for any name. A tree tip whose label it
  does not hold, or one of several it holds under a species, is said to be the species' place on the tree
  (CID_TO_TIP_ADJUSTMENTS).
- Information the release lacks: the subfamily of a genus it gives a family and nothing below
  (COL_GENUS_RANKS_MISSING).
- An exception, where the dataset departs from the release read to the letter:
  - NAME_MISAPPLIED: which of the release's species a name is, where the museums use the name for another
    butterfly than the one the release files it under;
  - COL_LISTED_TWICE: two accepted entries of the release that are one species;
  - COL_MISSPELLED: the spelling of a species' name, not the species;
  - COL_GENUS_RANKS_MISFILED: the family of a genus;
  - COL_ANOTHER_TAXON: a name kept from the release's one entry of that spelling, which is another taxon's.
  Only the first two make a class another than the release, read to the letter, would.

Checklists other than the release (NCBI, ITIS, GBIF's backbone, national checklists) are the evidence behind
many entries. The pipeline queries none of them, but an entry is their evidence written down, and shapes the
classes all the same. They serve to say which of the release's names an unresolved name is, to give a rank the
release leaves empty, and as part of the evidence for an exception, beside what the release itself records (the
author and year of an entry, its synonyms, the source the entry came from): for 8 pairs of COL_LISTED_TWICE,
NCBI's synonymy is what ties two entries the release holds apart. Where another checklist only disagrees with
the release about a species, the release stands (COL_HOLDS_APART).

The lists, each the merge of the groups below (one per reason for an entry; a name is in one group only):
- NAME_ALIASES, name -> name. The name on the left is an image directory's, a name a specimen record is read
  under, or a tree tip's; the one on the right is one the release holds (for two pairs it holds neither name,
  and the right one is the dataset's other name for the species). Read before the release is asked
  (col.species_of).
- COL_EXCEPTIONS, species -> species: an accepted species of the release -> the one the class goes by. Read
  after the release is asked.
- COL_ANOTHER_TAXON, names (col.load_col).
- COL_GENUS_RANKS, genus -> (family, subfamily, tribe), read before the release's classification of the
  genus' species (col.taxonomy_of). No tribe is given.
- CID_TO_TIP_ADJUSTMENTS, name -> tree tip, or None for no tip. A tip is the tree builders' label for a
  sequenced specimen, and the release reads most labels itself.

An entry of NAME_ALIASES needs a source saying the two names are one species (COL_LISTED_TWICE says what it
takes there). A shared epithet is none, nor a small difference in spelling, nor a shared author and year:
prepona_demophon / prepona_demophoon and boloria_selene / boloria_selenis are different species (the release's
own name matcher takes each pair for one name), and Papilio agestor Godart, 1824 is a blue where Chilasa
agestor (Gray, 1831), once Papilio agestor too, is a swallowtail. What counts:
- a checklist that holds one name as a synonym of the other, or both as synonyms of a third: NCBI, ITIS, GBIF's
  backbone (which filed the dataset's records, so the names it filed into a directory are names it holds under
  that directory's species), a printed checklist, or the release itself under a subgenus;
- the names in the museums' own records of the specimens (GBIF keeps each record verbatim; found by the
  images CSV's `uuid`).

Three lists are kept and not applied (nothing reads them): UNCONFIRMED_NAMES and UNCONFIRMED_TIPS, entries
without such a source, and COL_HOLDS_APART, pairs a source of ours holds as one species and the release as two.
The release decides: that list is what to put to the biologists if an exception is wanted.

The note on an entry says what it rests on:
- "N images, M under ...": the dataset's images under the name on the left and under the other name, each with
  its subspecies' directories; in COL_MISSPELLED and the tip lists, the images of the species.
- "museums: ...": the names GBIF files the directory's records under (its reading of the museums' records),
  counted over the dataset's images.
- "labels: ...": the names in the museums' own records (the verbatim copy GBIF keeps of each record, not the
  paper label on the specimen), read for up to twelve records of a directory.
- "<checklist> lists it as a synonym of ...": what NCBI, ITIS, the Catalogue of Life or GBIF's backbone hold.
"""

# =============================================================================================================
# NAME_ALIASES: a name the release does not settle -> the name it holds the species under
# =============================================================================================================

# Another spelling of a name the release holds. For 13 of the 25 the release's own matcher gives the same answer;
# it is not trusted to, since it joins different species the same way.
NAME_MISSPELLED = {
    "argyrophenga_antipodium": "argyrophenga_antipodum",  # 4 images, 1 under the other spelling; NCBI holds both spellings under one species
    "celastrina_argiolus_psuedargiolus": "celastrina_argiolus_pseudargiolus",  # 2 records of celastrina_ladon are named Celastrina argiolus psuedargiolus by their museum: a slip of the pen for pseudargiolus (Boisduval & Le Conte, 1835), the one name of that genus it can be, which the release holds under Celastrina ladon
    "charaxes_bernadus": "charaxes_bernardus",  # 1 image, 102 under the other spelling; GBIF now files its one record as Charaxes bernardus
    "charaxes_khaldeni": "charaxes_kahldeni",  # 1 image, 4 under the other spelling; GBIF now files its one record as Charaxes kahldeni
    "chlosyne_gaudealis": "chlosyne_gaudialis",  # 2 images, 8 under the other spelling; NCBI lists it as a synonym of the other spelling
    "coenonympha_haydenii": "coenonympha_haydeni",  # 2 images, 18 under the other spelling; labels: all 18 records of the other directory read Coenonympha haydenii, this directory's spelling, which GBIF files as Coenonympha haydeni (a match by spelling, not a synonym record). ITIS and NCBI spell it this way, GBIF and the Catalogue of Life the other, each with the one species (Edwards 1872)
    "colias_scudderii": "colias_scudderi",  # 1 image, 34 under the other spelling; ITIS lists the other spelling as its synonym
    "cupidopsis_iobates": "cupidopsis_jobates",  # 1 image, 7 under the other spelling; NCBI lists it as a synonym of the other spelling
    "delias_ceneus": "delias_caeneus",  # 45 images, 3 under the other spelling; NCBI lists the other spelling as its synonym
    "doxocopa_pavon": "doxocopa_pavonii",  # 24 images, 1 under the other spelling, whose one record GBIF files as Doxocopa pavon theodora: its backbone holds that subspecies of this name under the other
    "elina_montroli": "elina_montrolii",  # 6 images; labels: all 6 read Elina montrolii; NCBI holds both spellings under one species
    "epimastidia_arienis": "epimastidia_ariensis",  # 1 image, 5 under the other spelling; GBIF now files its one record as Epimastidia ariensis
    "euploea_swainson": "euploea_swainsoni",  # 28 images, 5 under the other spelling; labels: the 5 records of the other directory read Euploea swainson butra (3) and Euploea swainson donovani (2), this directory's spelling
    "haematera_pyrame": "haematera_pyramus",  # 36 images, 4 under the other spelling; labels: the 4 records of the other directory read Haematera pyrame thysbe (3) and Haematera pyrame rubra (1), this directory's spelling
    "mimathyma_schrencki": "mimathyma_schrenckii",  # 28 images; NCBI lists it as a synonym of the other spelling
    "napeogenes_verticella": "napeogenes_verticilla",  # 2 images; GBIF now files both its records as Napeogenes verticilla
    "neptis_goochii": "neptis_goochi",  # 1 image, 1 under the other spelling; a smaller checklist lists the other spelling as its synonym, and the two differ only in -i / -ii
    "neptis_leucoporus": "neptis_leucoporos",  # 18 images, 3 under the other spelling; labels: all 12 read Neptis leucoporos cresina
    "phanus_marshalli": "phanus_marshallii",  # 1 image, 11 under the other spelling; labels: all 11 records of the other directory read Phanus marshalli, this directory's spelling, which GBIF files as Phanus marshallii (a match by spelling, not a synonym record). NCBI spells it this way, GBIF and the Catalogue of Life the other, each with the one species (Kirby 1880)
    "plebejidea_loewi": "plebejidea_loewii",  # 10 images; labels: all 10 read Plebejidea loewii, which the release holds under Polyommatus loewii
    "prothoe_franck": "prothoe_franckii",  # 25 images, 1 under the other spelling; NCBI lists the other spelling as its synonym
    "ragadia_makata": "ragadia_makuta",  # 16 images, 76 under the other spelling; labels: 10 read Ragadia makuta siponta, 2 read Ragadia makuta siponia
    "taenaris_schoenbergi": "taenaris_schonbergi",  # 1 image, 13 under the other spelling; labels: of 12 records of the other directory, 9 read Taenaris schoenbergi weylandensis and 2 Taenaris schoenbergi littoralis, this directory's spelling
    "timochares_ruptifasciatus": "timochares_ruptifasciata",  # 1 image, 1 under the other spelling; NCBI lists it as a synonym of the other spelling
    "troides_amphyrus": "troides_amphrysus",  # 40 images, 73 under the other spelling; labels: all 12 read Troides amphrysus ruficollis
}

# The species under another name than the release holds it under: mostly another genus name, from a source
# whose names were not run through GBIF, or a name GBIF's backbone accepted and the release does not hold.
NAME_OTHER_NAME = {
    "abaeis_mexicana": "eurema_mexicana",  # 4 images, 188 under the name on the right; NCBI lists that name as its synonym
    "abananote_erinome": "acraea_erinome",  # museums: all 10 as Abananote erinome; NCBI lists both as synonyms of Actinote erinome
    "actinote_leucomelas": "acraea_leucomelas",  # 2 images, 1 under the name on the right; NCBI lists that name as its synonym
    "agraulis_vanillae": "dione_vanillae",  # 885 images; the release holds the species as Dione (Agraulis) vanillae (Linnaeus, 1758), this genus being a subgenus there
    "agriades_podarce": "cupido_podarce",  # 2 images, 2 under the name on the right; labels: both records of the other directory read Plebejus podarce, and NCBI lists this name as a synonym of Plebejus podarce
    "agrodiaetus_admetus": "polyommatus_admetus",  # 17 images; the release holds the species as Polyommatus (Agrodiaetus) admetus (Esper, 1783), this genus being a subgenus there
    "agrodiaetus_dama": "polyommatus_dama",  # 3 images; the release holds the species as Polyommatus (Agrodiaetus) dama (Staudinger, 1892), this genus being a subgenus there
    "agrodiaetus_damone": "polyommatus_damone",  # museums: 5 as Polyommatus damone, 1 as Polyommatus damocles; NCBI and the Catalogue of Life accept the name on the right
    "agrodiaetus_iphigenia": "polyommatus_iphigenia",  # 3 images; the release holds the species as Polyommatus (Agrodiaetus) iphigenia (Herrich-Schäffer, 1847), this genus being a subgenus there
    "altinote_neleus": "acraea_neleus",  # museums: all 20 as Altinote neleus; both are listed as synonyms of Actinote neleus
    "altinote_tenebrosa": "acraea_tenebrosa",  # museums: all 8 as Altinote tenebrosa; both are listed as synonyms of Actinote tenebrosa
    "altinote_trinacria": "acraea_trinacria",  # museums: all 9 as Altinote trinacria; NCBI lists both as synonyms of Actinote trinacria
    "anthocharis_flora": "anthocharis_sara_flora",  # 2 images, 1 under the name on the right; NCBI lists both as synonyms of Anthocharis julia flora
    "apodemia_mormo_mejicana": "apodemia_mejicanus",  # 2 images, 6 under the name on the right; ITIS lists it as a synonym of Apodemia mejicanus mejicanus
    "apyrrothrix_chalybea": "pyrrhopyge_chalybea",  # 17 images, 1 under the name on the right; NCBI lists that name as its synonym
    "archaeoprepona_demophoon": "prepona_demophoon",  # 21 images, 36 under the name on the right; GBIF's backbone lists Archaeoprepona demophoon (Hübner, 1806) as a synonym of Prepona demophoon. The release's matcher takes this name for Archaeoprepona demophon (Linnaeus, 1758), another species
    "archigenes_neophron": "abisara_neophron",  # 24 images, 1 under the name on the right; NCBI lists that name as its synonym
    "archigenes_savitri": "abisara_savitri",  # 17 images, 70 under the name on the right; NCBI lists that name as its synonym
    "argynnis_coronis": "speyeria_coronis",  # 2 images, 222 under the name on the right; NCBI lists that name as its synonym
    "athamanthia_athamantis": "lycaena_athamantis",  # museums: all 3 as Athamanthia athamantis; NCBI lists both as synonyms of Tharsalea athamantis
    "atrytone_delaware": "anatrytone_logan",  # 58 images; the release does not hold this name. GBIF files 52 of its records from Anatrytone logan (Edwards, 1863), which the release holds
    "autochton_potrillo": "cabares_potrillo",  # 7 images, 14 under the name on the right; NCBI lists that name as its synonym
    "basilarchia_archippus": "limenitis_archippus",  # 5 images, 189 under the name on the right; NCBI lists it as a synonym of that name
    "basilarchia_arthemis": "limenitis_arthemis",  # 2 images, 238 under the name on the right; NCBI lists it as a synonym of that name
    "basilarchia_lorquini": "limenitis_lorquini",  # 3 images, 101 under the name on the right; NCBI lists it as a synonym of that name
    "basilarchia_weidemeyerii": "limenitis_weidemeyerii",  # 1 image, 51 under the name on the right; NCBI lists it as a synonym of that name
    "boloria_erubescens": "clossiana_erubescens",  # 3 images, 7 under the name on the right; NCBI lists that name as its synonym
    "boloria_gong": "clossiana_gong",  # 2 images, 11 under the name on the right; NCBI lists that name as its synonym
    "callicore_lyca": "catagramma_lyca",  # 41 images, 1 under the name on the right; NCBI lists that name as its synonym
    "callophrys_loki": "thecla_loki",  # 247 images, 2 under the name on the right; NCBI lists that name as its synonym; museums: the other directory's 2 as Callophrys gryneus
    "canesia_canescens": "carrhenes_canescens",  # 16 images, 2 under the name on the right; NCBI lists that name as its synonym
    "chalceria_heteronea": "lycaena_heteronea",  # 2 images, 171 under the name on the right; both are listed as synonyms of Tharsalea heteronea
    "chiothion_georgina": "chiomara_georgina",  # 17 images, 1 under the name on the right; NCBI lists that name as its synonym
    "cissia_eous": "paryphthimoides_eous",  # 1 image, 16 under the name on the right; NCBI lists that name as its synonym
    "clossiana_bellona": "boloria_bellona",  # no GBIF record; NCBI lists it as a synonym of the name on the right
    "colias_eriphyle": "colias_philodice_eriphyle",  # 1 image, 3 under the name on the right; NCBI lists it as a synonym of that name
    "curvie_emesia": "emesis_emesia",  # 1 image, 3 under the name on the right; NCBI lists that name as its synonym
    "echelatus_sempiternus": "anastrus_sempiternus",  # 4 images, 8 under the name on the right; NCBI lists that name as its synonym
    "elina_eudesmia": "castnia_eudesmia",  # 5 images; the release does not hold this name. GBIF files 5 of its records from Castnia eudesmia Gray, 1838, which the release holds, in the moth family Castniidae: the species is left out of the dataset (species_ids.FAMILIES_LEFT_OUT)
    "elina_invaria": "castnia_invaria",  # 214 images; the release does not hold this name. GBIF files 76 of its records from Castnia invaria Walker, 1854, which the release holds, in the moth family Castniidae: the species is left out of the dataset (species_ids.FAMILIES_LEFT_OUT)
    "epidemia_dorcas": "tharsalea_dorcas",  # 76 images; the release holds the species as Tharsalea (Epidemia) dorcas (Kirby, 1837), this genus being a subgenus there
    "epidemia_helloides": "tharsalea_helloides",  # 1 image; the release holds the species as Tharsalea (Epidemia) helloides (Boisduval, 1852), this genus being a subgenus there
    "eresia_myia": "castilia_myia",  # 3 images, 3 under the name on the right; NCBI lists it as a synonym of that name
    "euchloe_transcaspica": "elphinstonia_transcaspica",  # 4 images, 8 under the name on the right; NCBI lists that name as its synonym
    "eurytides_agesilaus": "protographium_agesilaus",  # 1 image, 7 under the name on the right; NCBI lists that name as its synonym
    "eurytides_dioxippus": "protographium_dioxippus",  # 1 image, 4 under the name on the right; NCBI lists that name as its synonym
    "eurytides_leucaspis": "protographium_leucaspis",  # 1 image, 2 under the name on the right; NCBI lists that name as its synonym
    "eurytides_stenodesmus": "protesilaus_stenodesmus",  # 2 images, 17 under the name on the right; NCBI lists that name as its synonym
    "eurytides_thyastes": "protographium_thyastes",  # 3 images, 5 under the name on the right; NCBI lists that name as its synonym
    "euthalia_nais": "symphaedra_nais",  # 4 images; NCBI lists the name on the right as its synonym
    "gaeides_xanthoides": "lycaena_xanthoides",  # 1 image, 276 under the name on the right; both are listed as synonyms of Tharsalea xanthoides
    "greta_theudelinda": "hypomenitis_theudelinda",  # 5 images; NCBI lists it as a synonym of the name on the right
    "hoodus_pelopidas": "mylon_pelopidas",  # 3 images, 2 under the name on the right; NCBI lists that name as its synonym
    "icaricia_acmon": "plebejus_acmon",  # 653 images, 71 under the name on the right; NCBI lists that name as its synonym, and GBIF's backbone accepts this one too; ITIS accepts the name on the right
    "icaricia_lupini": "plebejus_lupini",  # 90 images, 12 under the name on the right; checklists as for icaricia_acmon
    "icaricia_neurona": "plebejus_neurona",  # 19 images, 1 under the name on the right; GBIF's backbone and the release list that name as a synonym of Lycaena neurona, which NCBI lists as a synonym of this one
    "icaricia_saepiolus": "plebejus_saepiolus",  # 423 images, 15 under the name on the right; checklists as for icaricia_acmon
    "icaricia_shasta": "plebejus_shasta",  # 46 images, 4 under the name on the right; checklists as for icaricia_acmon
    "incisalia_irus": "thecla_irus",  # 1 image, 157 under the name on the right; NCBI lists it as a synonym of Callophrys irus, which GBIF and the Catalogue of Life list as a synonym of the name on the right
    "lachides_galba": "luthrodes_galba",  # 1 image, 3 under the name on the right; NCBI lists that name as its synonym
    "lachnoptera_anticlea": "lachnoptera_iole",  # 3 images, 17 under the name on the right; labels: all 3 read Lachnoptera anticlia, which GBIF and the Catalogue of Life list as a synonym of the name on the right
    "laparus_doris": "heliconius_doris",  # 98 images, 48 under the name on the right; NCBI lists it as a synonym of that name
    "lopinga_deidamia": "lasiommata_deidamia",  # 26 images; NCBI lists the name on the right as its synonym, and the release holds that one under Pararge deidamia
    "melanopyge_mulleri": "apyrrothrix_mulleri",  # 1 image; NCBI lists it as a synonym of the name on the right, which the release holds under Pyrrhopyge maculosa
    "melitaea_athalia": "mellicta_athalia",  # 131 images, 3268 under the name on the right; the release has this name as an ambiguous synonym of that one, which is not read, and NCBI lists that name as its synonym
    "mellana_clavus": "anatrytone_clavus",  # 7 images; the release does not hold this name. GBIF files 7 of its records from Anatrytone barbara (Williams & Bell, 1931), which the release holds
    "neruda_metharme": "heliconius_metharme",  # 7 images, 2 under the name on the right; NCBI lists it as a synonym of that name
    "nymula_abaris": "synargis_abaris",  # museums: all 3 as Synargis abaris; NCBI and the Catalogue of Life accept the name on the right
    "nymula_agle": "synargis_agle",  # museums: its one record as Synargis agle; the Catalogue of Life accepts the name on the right
    "nymula_calyce": "synargis_calyce",  # 18 images; the release does not hold this name. GBIF files 12 of its records from Nymphidium calyce Felder, 1862, which the release holds
    "nymula_gela": "synargis_gela",  # museums: its one record as Synargis gela; NCBI and the Catalogue of Life accept the name on the right
    "nymula_odites": "juditha_odites",  # museums: all 3 as Juditha odites; the Catalogue of Life accepts the name on the right
    "nymula_pelope": "synargis_pelope",  # 11 images; labels: all 11 read Synargis pittheus, which the Catalogue of Life lists as a synonym of the name on the right (GBIF: of Nymula pelope)
    "nymula_regulus": "synargis_regulus",  # museums: its one record as Synargis regulus; NCBI and the Catalogue of Life accept the name on the right
    "nymula_victrix": "synargis_victrix",  # museums: all 2 as Synargis victrix; the Catalogue of Life accepts the name on the right
    "papilio_clytia": "chilasa_clytia",  # 31 images, 109 under the name on the right; GBIF's backbone lists Papilio clytia Linnaeus, 1758 as a synonym of Chilasa clytia
    "percnodaimon_merula": "erebia_merula",  # 2 images, 1 under the name on the right; NCBI lists that name as its synonym
    "phoebis_trite": "rhabdodryas_trite",  # 1 image, 90 under the name on the right; NCBI lists it as a synonym of that name
    "phrissura_aegis": "appias_aegis",  # 58 images, 9 under the name on the right; NCBI lists it as a synonym of that name
    "pieris_beckerii": "pontia_beckerii",  # 3 images, 352 under the name on the right; NCBI lists it as a synonym of that name
    "pieris_protodice": "pontia_protodice",  # 62 images, 799 under the name on the right; NCBI lists it as a synonym of that name
    "pieris_sisymbrii": "pontia_sisymbrii",  # 26 images, 389 under the name on the right; NCBI lists it as a synonym of that name
    "placidina_euryanassa": "placidula_euryanassa",  # 5 images, 29 under the name on the right; NCBI lists that name as its synonym
    "plebejus_pheretiades": "agriades_pheretiades",  # 1 image, 7 under the name on the right; NCBI lists that name as its synonym
    "polygrapha_tyrianthina": "anaea_tyrianthina",  # 1 image, 1 under the name on the right; NCBI lists that name as its synonym
    "prepona_aedon": "agrias_aedon",  # 1 image, 6 under the name on the right; NCBI lists it as a synonym of that name
    "prepona_amydon": "agrias_amydon",  # 26 images, 13 under the name on the right; NCBI lists it as a synonym of that name
    "prepona_hewitsonius": "agrias_hewitsonius",  # 3 images, 11 under the name on the right; NCBI lists it as a synonym of that name
    "protogoniomorpha_cytora": "salamis_cytora",  # 3 images, 12 under the name on the right; both are listed as synonyms of Junonia cytora
    "pterourus_garamas": "papilio_garamas",  # 1 image, 20 under the name on the right; NCBI lists it as a synonym of that name
    "pterourus_victorinus": "papilio_victorinus",  # 1 image, 1 under the name on the right; NCBI lists it as a synonym of that name
    "redonda_empetrus": "steromapedaliodes_empetrus",  # museums: its one record as Redonda empetrus; NCBI lists it as a synonym of the name on the right
    "steromapedaliodes_albarregas": "altopedaliodes_albarregas",  # 2 images, 6 under the name on the right; NCBI lists that name as its synonym
    "strymon_californica": "satyrium_californica",  # 19 images, none from GBIF (18 from California, 1 from Nevada). The museums name 241 records of strymon_acadica Satyrium californica, which the release holds under Strymon acadica. dos Passos' Synonymic List of the Nearctic Rhopalocera (1964) holds californica (Edwards, 1862) in Strymon, and NCBI lists Thecla californica Edwards, 1862 as a synonym of the name on the right
    "tacola_eulimene": "pantoporia_eulimene",  # 1 image, 14 under the name on the right; labels: the 12 records read of the other directory all give Athyma eulimene, which NCBI lists as a synonym of this name
    "willema_willemi": "metisella_willemi",  # 1 image, 3 under the name on the right; NCBI lists that name as its synonym
    "yanguna_cosyra": "pyrrhopyge_cosyra",  # 2 images, 1 under the name on the right; NCBI lists that name as its synonym
    "yramea_cytheris": "issoria_cytheris",  # 40 images, 15 under the name on the right; NCBI lists that name as its synonym
    "ziegleria_syllis": "thecla_syllis",  # 2 images, 1 under the name on the right; NCBI lists that name as its synonym; GBIF's backbone holds the two as species
}

# A name the museums, or the trees, use for another butterfly than the one the release files it under: the
# release follows another application of the name, or holds only another author's name of that spelling. Read
# to the letter, the release would put these specimens in a species it holds apart from their own. An entry
# says which of the release's species the museums mean by the name, on a source for that usage of the name:
# the release's species stand as they are.
NAME_MISAPPLIED = {
    "euphydryas_editha_quino": "euphydryas_editha",  # the 210 records of occidryas_chalcedona whose museums name them Euphydryas editha quino, the Quino checkerspot. The release files that name under Occidryas chalcedona, where Gunder (1929) had put quino; Emmel, Emmel & Mattoon (1998), on Behr's descriptions and specimens, tied it to Euphydryas editha, with E. editha wrighti as its synonym (US Fish and Wildlife Service 2003, Recovery Plan for the Quino Checkerspot Butterfly, pp. 5-6). The release itself holds Euphydryas editha wrighti under Occidryas editha, so the museums' quino is that species
    "limenitis_camilla": "ladoga_camilla",  # a tip of the Nymphalidae tree: the white admiral, Limenitis camilla (Linnaeus, 1764), which the release holds as Ladoga camilla (915 images). The one Limenitis camilla the release holds is [Denis & Schiffermüller], 1775, another author's name and a synonym of Limenitis reducta; GBIF's backbone lists Linnaeus' name as a synonym of Ladoga camilla
    "papilio_agestor": "chilasa_agestor",  # the 12 records of plebicula_escheri whose museums name them Papilio agestor Gray, 1831 (11) or its subspecies shirozui (1): the tawny mime, a swallowtail, which the release holds as Chilasa agestor (Gray, 1831). The one Papilio agestor the release holds is Godart's of 1824, another author's name, which GBIF's backbone files under the blue Plebicula escheri: that is how these swallowtails came to the blue's directory. The Catalogue of Life as GBIF holds it lists Papilio (Chilasa) agestor Gray, 1831 as a synonym of Chilasa agestor
    "phyciodes_pulchella": "phyciodes_campestris",  # 1 image, a tip of the Nymphalidae tree, and the 141 records of phyciodes_tharos whose museums name them Phyciodes pulchella, the field crescent. The release files Boisduval's name under Phyciodes tharos, the pearl crescent, and holds the field crescent as Phyciodes campestris. Kondla & Guppy 2002 (J. Lepid. Soc. 56(3): 171-172): the name-bearing type of pulchella is another butterfly than that of tharos, so pulchella cannot be its synonym, and is the field crescent's name; ITIS lists Phyciodes campestris as a synonym of Phyciodes pulchella. So the museums' pulchella is the release's campestris
    "pyrgus_albescens": "burnsius_albezens",  # 4 images, and the 186 records of pyrgus_communis whose museums name them Pyrgus albescens (record_adjustments.csv). The release files the name under Burnsius communis, as the subspecies its type proved to be; the species the museums meant by it was left without a name and is now Burnsius albezens (Zhang, Cong, Burns & Grishin 2022, Taxonomic Report 10(5)), which the release holds as a species. The tree tip burnsius_albescens is that species too (TIP_OTHER_GENUS)
    "troides_aeacus_formosanus": "troides_aeacus",  # 8 records of troides_aeacus are named Troides aeacus formosanus Rothschild, 1899 by their museums. The release files that name under Papilio castor, a swallowtail of another genus, whose own subspecies formosanus is Rothschild's of 1896: it has confused the two names
}

NAME_ALIASES = {
    **NAME_MISSPELLED,
    **NAME_OTHER_NAME,
    **NAME_MISAPPLIED,
}

# =============================================================================================================
# COL_EXCEPTIONS: a species as the release has it -> the species the dataset takes it as
# =============================================================================================================

# The release holds the species twice, under two accepted names: one original name under two genus names, or in
# two spellings. Its own records say how. For 27 of the pairs, one entry is its base checklist's (the Global
# Lepidoptera Index, or GloBIS) and the other was merged in by the eXtended Release from another source -- ITIS,
# TAXREF, a national checklist, a journal article -- without being matched with the first. For 4, both entries
# are the base checklist's. Left alone, the species would be two classes, by which of the two names each museum
# used.
#
# An entry reads the one entry as the other: on the left the name merged in, on the right the base checklist's,
# which the class goes by once the pair is shown to be one name. An entry merged in beside a base entry of a
# similar name is not a duplicate for that, nor are two accepted names that share an epithet one species. A note
# says what shows it, as the ground of that reviewed pair and not as a rule that merges names:
# - the author and year the release gives both: the same, or the same author with the year a variant or missing
#   in one (an author in brackets is that of a name since moved to another genus, so a name without brackets is
#   in its original genus);
# - a name the release holds among the synonyms of both, or the one entry's name among the synonyms of the other;
# - for an entry merged in without an author, the author and year another checklist gives the name, or a
#   checklist that holds one name as a synonym of the other.
# data/leps/audit/listed_twice.csv lists what the release records of both entries of each pair.
COL_LISTED_TWICE = {
    "argynnis_hyperbius": "argyreus_hyperbius",  # both (Linnaeus, 1763) in the release, whose base entry holds Papilio hyperbius Linnaeus, 1763 as its original name. Merged in from Taiwan's national checklist
    "arumecla_aruma": "thecla_aruma",  # Thecla aruma Hewitson, 1877 in the base checklist, Arumecla aruma (Hewitson, 1877) merged in from TAXREF: one author and year, the second in brackets
    "aulocera_brahminus": "satyrus_brahminus",  # merged in from a list of Bhutan's invertebrates, without an author. NCBI holds Satyrus brahminus as a synonym of Aulocera brahminus (Blanchard, 1853); the base entry is Blanchard's too, dated 1844
    "bassarona_teuta": "euthalia_teuta",  # merged in from a 2021 article, without an author, as provisionally accepted. NCBI holds Euthalia teuta as a synonym of Bassarona teuta (Doubleday, 1848), the author and year of the base entry. The Lepidoptera tree's tip is euthalia_teuta, the Nymphalidae tree's bassarona_teuta
    "boloria_frigga": "clossiana_frigga",  # the release has Clossiana frigga twice: (Quensel, 1791) as the base entry, and (Thunberg, 1791) as a homotypic synonym of Boloria frigga (Thunberg, 1791), merged in from ITIS. One name of 1791 under two authors: NCBI and GBIF's backbone hold Clossiana frigga as a synonym of Boloria frigga
    "burara_oedipodea": "bibasis_oedipodea",  # merged in from a list of Bhutan's invertebrates, without an author. NCBI holds Bibasis oedipodea as a synonym of Burara oedipodea (Swainson, 1820), the author and year of the base entry
    "cecropterus_lyciades": "achalarus_lyciades",  # merged in from a 2024 article, without an author, as provisionally accepted. NCBI holds Achalarus lyciades as a synonym of Cecropterus lyciades
    "chlorostrymon_maesites": "thecla_maesites",  # Thecla maesites Herrich-Schäffer, 1864 in the base checklist, Chlorostrymon maesites (Herrich-Schäffer, 1864) merged in from ITIS: one author and year, the second in brackets
    "cigaritis_ella": "spindasis_ella",  # both (Hewitson, 1865) in the release, whose base entry holds Aphnaeus ella Hewitson, 1865 as its original name. Merged in from a checklist of Kenyan butterflies
    "cigaritis_syama": "aphnaeus_syama",  # merged in from a list of Bhutan's invertebrates, without an author. NCBI holds Spindasis syama as a name of Cigaritis syama (Horsfield, 1829), and the base entry holds Spindasis syama (Horsfield, 1829) as a homotypic synonym
    "delias_carstenziana": "delias_carstensziana",  # two spellings; merged in from a 2019 article, without an author. NCBI holds Delias carstenziana as a synonym of Delias carstensziana Rothschild, 1916, the base entry
    "dryas_julia": "dryas_iulia",  # two spellings, both (Fabricius, 1775) in the release, whose base entry holds Papilio iulia Fabricius, 1775 as its original name. Merged in from the United Kingdom Species Inventory
    "enispe_euthymius": "enispe_euthymnius",  # two spellings in one genus, both Doubleday, 1845 in the release. Merged in from the Catalogue of Life China; the museums name the 7 records Enispe euthymius, and the Lepidoptera tree's tip is enispe_euthymius
    "everes_lacturnus": "cupido_lacturnus",  # both entries are the base checklist's and both Godart's: Everes lacturnus without a year, and Cupido lacturnus (Godart, 1823), which holds Polyommatus lacturnus Godart, 1823 as its original name. NCBI holds Everes lacturnus as a synonym of Cupido lacturnus
    "inbio_hilara": "argyreuptychia_hilara",  # merged in, without an author, from the article that named the genus Inbio for Euptychia hilara (C. Felder & R. Felder, 1867); the base entry is (Felder, 1867), and both entries hold Euptychia anacleta Butler among their synonyms. The Lepidoptera tree's tip is inbio_hilara
    "incisalia_irioides": "thecla_iroides",  # both entries are the base checklist's and both Boisduval's: Incisalia irioides without a year, a letter longer, and Thecla iroides Boisduval, 1852. The release holds Callophrys augustinus among the synonyms of the first and Callophrys augustinus iroides (Boisduval, 1852) as a homotypic synonym of the second; NCBI holds Incisalia iroides and Thecla iroides as names of one taxon
    "limenitis_asura": "parathyma_asura",  # merged in from Taiwan's national checklist, without an author. NCBI holds Limenitis asura as a name of Athyma asura, and the base entry holds Athyma asura Moore, 1857 as its original name
    "livendula_huebneri": "echenais_hubneri",  # both (Butler, 1867) in the release, whose base entry holds Lemonias huebneri Butler, 1867 as its original name, in both spellings, and files Livendula huebneri sordida (Butler, 1877) under itself. Merged in from TAXREF
    "malaveria_alcinoe": "euptychia_alcinoe",  # Euptychia alcinoe Felder, 1867 in the base checklist, Malaveria alcinoe (Felder & Felder, 1867) merged in from TAXREF: the Felders' name of one year, the second in brackets. GBIF's backbone holds Magneuptychia alcinoe (Felder & Felder, 1867), a synonym of the entry merged in, as a homotypic synonym of Euptychia alcinoe; the Lepidoptera tree's tip is magneuptychia_alcinoe
    "muschampia_proto": "syrichtus_proto",  # the release has Syrichtus proto twice: (Esper, 1830) as the base entry, and (Ochsenheimer, 1808) as a homotypic synonym of Muschampia proto (Ochsenheimer, 1808), merged in from a checklist of the European butterflies. One butterfly under two authors: the base entry holds Hesperia proto alta among its synonyms, and GBIF's backbone and France's national checklist (TAXREF) hold Syrichtus proto as a synonym of Muschampia proto
    "ostrinotes_tympania": "thecla_tympania",  # Thecla tympania Hewitson, 1869 in the base checklist, Ostrinotes tympania (Hewitson, 1869) merged in from TAXREF: one author and year, the second in brackets. The release marks both entries "homotypic consolidation unresolved"
    "palaeochrysophanus_hippothoe": "lycaena_hippothoe",  # both entries are the base checklist's, both (Linnaeus, 1761), and the release marks both "homotypic consolidation unresolved". Lycaena hippothoe holds Papilio hippothoe Linnaeus, 1761 as its original name; 943 records of the directory palaeochrysophanus_hippothoe are named Lycaena hippothoe by their museums
    "papilio_veiovis": "chilasa_veiovis",  # both Hewitson's in the release, dated 1865 and 1853; the base entry holds subspecies of Papilio veiovis among its synonyms, and GBIF's backbone holds Papilio veiovis Hewitson, 1865 as a homotypic synonym of Chilasa veiovis (Hewitson, 1853). Merged in from the IUCN Red List
    "paryphthimoides_terrestris": "euptychia_terrestris",  # Euptychia terrestris Butler, 1866 in the base checklist, Paryphthimoides terrestris (Butler, 1867) merged in from TAXREF: Butler's name, dated a year apart, the second in brackets. GBIF's backbone holds the second as a homotypic synonym of the first
    "plebejus_anna": "lycaeides_anna",  # both (Edwards, 1861) in the release, whose base entry holds Lycaena anna Edwards, 1861 as its original name. Merged in from ITIS
    "poanes_zabulon": "lon_zabulon",  # both (Boisduval & Le Conte) in the release, dated 1837 and 1829; the base entry holds Hesperia zabulon Boisduval & Le Conte, 1829 as its original name, and NCBI and GBIF's backbone hold Poanes zabulon as a synonym of Lon zabulon. Merged in from ITIS
    "polyommatus_baeticus": "lampides_boeticus",  # both entries are the base checklist's, both (Linnaeus, 1767), in two spellings: Polyommatus baeticus holds Polyommatus boeticus (Linnaeus, 1767) among its homotypic synonyms, and Lampides boeticus holds Papilio boeticus Linnaeus, 1767 as its original name
    "spalgis_epius": "spalgis_epeus",  # two spellings; merged in from a list of Bhutan's invertebrates, without an author. NCBI holds Spalgis epeus as a synonym of Spalgis epius (Westwood, 1851), the author and year of the base entry
    "thauria_lathyi": "thauria_lathy",  # two spellings in one genus, both Fruhstorfer, 1902 in the release. Merged in from the Catalogue of Life China; the museums name the 4 records Thauria lathyi, and the Lepidoptera tree's tip is thauria_lathyi
    "trimenia_macmasteri": "phasis_macmasteri",  # Phasis macmasteri Dickson, 1968 in the base checklist, Trimenia macmasteri (Dickson, 1968) merged in from the IUCN Red List: one author and year, the second in brackets
    "wahydra_kenava": "zalomes_kenava",  # both Butler's in the release, dated 1870 and 1876. The entry merged in, from a 2015 revision of Wahydra, holds Zalomes kenava and Pamphila kenava Butler among its synonyms, and Pamphila kenava Butler is the base entry's original name
}

# The release's accepted name and one of its own homotypic synonyms are one name in two spellings, of one author
# and year: the base checklist accepts the spelling that is not in use. The class goes by the synonym's
# spelling, which the museums' records, GBIF's backbone and NCBI use; the species is the release's.
COL_MISSPELLED = {
    "anthanassa_taxana": "anthanassa_texana",  # 195 images, 4 in a directory of the accepted spelling; the release holds Anthanassa texana (W. H. Edwards, 1863) as a homotypic synonym of its accepted Anthanassa taxana (Edwards, 1863)
    "hypothyris_noinonia": "hypothyris_ninonia",  # 75 images, none in a directory of the accepted spelling; the release holds Hypothyris ninonia (Hübner, 1806) as a homotypic synonym of its accepted Hypothyris noinonia (Hübner, 1806)
    "limenitis_weidermeyerii": "limenitis_weidemeyerii",  # 56 images, 4 in a directory of the accepted spelling; the release holds Limenitis weidemeyerii W. H. Edwards, 1861 as a homotypic synonym of its accepted Limenitis weidermeyerii Edwards, 1861
    "memphis_morvus": "memphis_moruus",  # 103 images, 14 in a directory of the accepted spelling; the release holds Memphis moruus (Fabricius, 1775) as a homotypic synonym of its accepted Memphis morvus (Fabricius, 1775)
    "plebejus_acmoin": "plebejus_acmon",  # 724 images, none in a directory of the accepted spelling; the release holds Plebejus acmon (Westwood, 1851) as a homotypic synonym of its accepted Plebejus acmoin (Westwood), which carries no year
    "quadrus_cerealis": "quadrus_cerialis",  # 20 images, none in a directory of the accepted spelling; the release holds Quadrus cerialis (Stoll, 1782) as a homotypic synonym of its accepted Quadrus cerealis (Stoll, 1782)
}

COL_EXCEPTIONS = {
    **COL_LISTED_TWICE,
    **COL_MISSPELLED,
}

# =============================================================================================================
# COL_ANOTHER_TAXON: names whose entry in the release is another taxon's
# COL_GENUS_RANKS: genus -> the (family, subfamily, tribe) the dataset takes for it
# =============================================================================================================

# The one name of this spelling the release holds is not the dataset's: another author's name (a homonym), or
# a name it files in another family. The dataset's name is one the release does not hold, and stands as it is.
# (Where the species is known to the release under another name, the name is in NAME_MISAPPLIED instead.)
COL_ANOTHER_TAXON = [
    "erebia_gorgone",  # 2 images. GBIF's backbone, which named the directory, holds Erebia gorgone Boisduval, 1833; the one Erebia gorgone the release holds is Herrich-Schäffer, 1844, a synonym of Erebia montanus
    "euryphura_chalcis",  # 2 images, and a tip of the Nymphalidae tree. The release files Euryphura chalcis (Felder & Felder, 1860), a nymphalid, as a synonym of the skipper Gegenes hottentota
    "papilio_telamon",  # 1 image. GBIF's backbone holds Papilio telamon Linnaeus, 1758; the one Papilio telamon the release holds is Donovan, 1798, a synonym of Sericinus montela
]

# The classification of a genus: its family and subfamily, and no tribe (a class without a tip is grafted by
# these, and NCBI's tribes are not always the release's for the same butterflies).
# - The release files the genus with another group than the one its species belong to, and its own records show
#   it: the list overrules it. NCBI has each genus where the list does.
COL_GENUS_RANKS_MISFILED = {
    "ninguta": ("nymphalidae", "satyrinae", None),  # the release has Ninguta schrenkii in a family Satyridae: the genus was merged in from the Catalogue of Life China, which ranks the satyrines as a family, where the base checklist has them as the subfamily Satyrinae of Nymphalidae (6 names of the pinned table are in Satyridae, 1,812 in Nymphalidae: Satyrinae)
    "nosea": ("nymphalidae", "satyrinae", None),  # a tip of the Lepidoptera tree (nosea_hainanensis); in the family Satyridae, merged in from the Catalogue of Life China, as Ninguta
    "rachana": ("lycaenidae", "theclinae", None),  # 8 images, on a tip of the Lepidoptera tree that stands among the lycaenids. The release has Rachana jalindra (Horsfield, 1829) in Hesperiidae: Hesperiinae, and holds Amblypodia jalindra Horsfield, 1829 as its original name, in a genus it has in Lycaenidae: Theclinae
    "sinonympha": ("nymphalidae", "satyrinae", None),  # tips of both trees (sinonympha_amoena, sinonympha_avinoffi); in the family Satyridae, merged in from the Catalogue of Life China, as Ninguta
}
# - The release gives the genus a family and no subfamily or tribe, and no tip of the trees is of the genus: its
#   species would be grafted at their family's root. The ten such genera with the most images. The list adds a
#   subfamily, NCBI's, to what the release says and contradicts nothing of it; without an entry the species are
#   grafted one rank coarser.
COL_GENUS_RANKS_MISSING = {
    "elphinstonia": ("pieridae", "pierinae", None),  # 64 images in 3 classes; NCBI holds Elphinstonia charlonia as Euchloe charlonia, in Pierinae
    "helleia": ("lycaenidae", "lycaeninae", None),  # 393 images (helleia_helle); NCBI: Helleia helle, in Lycaeninae
    "icaricia": ("lycaenidae", "polyommatinae", None),  # 716 images (icaricia_icarioides); NCBI: Icaricia icarioides, in Polyommatinae
    "nordmannia": ("lycaenidae", "theclinae", None),  # 56 images (nordmannia_ilicis); NCBI holds it as Satyrium ilicis, in Theclinae
    "paragerydus": ("lycaenidae", "miletinae", None),  # 32 images (paragerydus_horsfieldi); NCBI holds it as Allotinus horsfieldi, in Miletinae
    "plebicula": ("lycaenidae", "polyommatinae", None),  # 122 images in 4 classes; NCBI holds Plebicula dorylas, escheri and atlantica in Polyommatus, in Polyommatinae
    "pseudoaricia": ("lycaenidae", "polyommatinae", None),  # 298 images (pseudoaricia_nicias); NCBI holds it as Aricia nicias, in Polyommatinae
    "pycnophallium": ("lycaenidae", "polyommatinae", None),  # 68 images in 2 classes; NCBI holds Pycnophallium elna and roxus in Caleta, in Polyommatinae
    "theochila": ("pieridae", "pierinae", None),  # 43 images (theochila_maenacte); NCBI: Theochila maenacte, in Pierinae
    "thersamonia": ("lycaenidae", "lycaeninae", None),  # 46 images (thersamonia_thersamon); NCBI holds it as Lycaena thersamon, in Lycaeninae
}

COL_GENUS_RANKS = {
    **COL_GENUS_RANKS_MISFILED,
    **COL_GENUS_RANKS_MISSING,
}

# =============================================================================================================
# Not applied: nothing reads these two lists
# =============================================================================================================

# Entries for which no source says the two names are one species: they rest on the names alone (a shared
# epithet, a spelling a letter or two apart), on a shared author and year, or on a synonymy of the two genera.
UNCONFIRMED_NAMES = {
    "acraea_vestalis": "bematistes_vestalis",  # 5 images, 1 under the name on the right; labels: all 5 read Acraea vestalis; same author and year (Felder 1865), but no source says the two names are one species
    "allora_doleschali": "allora_doleschallii",  # 2 images, 71 under the other spelling; no GBIF record; the spellings differ only in a double consonant and -i / -ii, and no source says they are one name
    "anaea_euryple": "fountainea_eurypyle",  # 1 image, 1 under the name on the right; label: Anaea euryple confusa; a smaller checklist lists Fountainea as a synonym of Anaea, but no source ties the two species names
    "anaea_eurypyle": "fountainea_eurypyle",  # 2 images, 1 under the name on the right; labels: all 2 read Anaea eurypyle; a smaller checklist lists Fountainea as a synonym of Anaea, but no source ties the two species names
    "aphrissa_fluminensis": "phoebis_fluminensis",  # 8 images; labels: all 8 read Aphrissa fluminensis; the tree holds Aphrissa species under Phoebis, but no source ties the two species names
    "aphrissa_schausi": "phoebis_schausi",  # 1 image; label: Aphrissa schausi; the tree holds Aphrissa species under Phoebis, but no source ties the two species names
    "aporia_procis": "aporia_procris",  # 1 image, 3 under the other spelling; label: Aporia procis; no source says the two spellings are one name
    "archonias_flisa": "catasticta_flisa",  # 2 images, 24 under the name on the right; labels: all 2 read Archonias flisa; a smaller checklist lists Catasticta as a synonym of Archonias, but no source ties the two species names
    "archonias_nimbice": "catasticta_nimbice",  # 2 images, 19 under the name on the right; labels: all 2 read Archonias nimbice ochracea; a smaller checklist lists Catasticta as a synonym of Archonias, but no source ties the two species names
    "archonias_teutila": "catasticta_teutila",  # 1 image, 7 under the name on the right; label: Archonias teutila; a smaller checklist lists Catasticta as a synonym of Archonias, but no source ties the two species names
    "atrytone_conspicua": "euphyes_conspicua",  # 2 images, 109 under the name on the right; no checklist holds the directory's name, so no source ties it to the name on the right
    "basilarchia_weidemeyrii": "limenitis_weidemeyerii",  # 1 image, 51 under the name on the right; the Catalogue of Life lists Basilarchia as a synonym of Limenitis, but no source ties the two species names
    "battus_devilliers": "battus_devilliersii",  # 1 image, 17 under the other spelling; same author and year (Godart 1822), but no source says the two spellings are one name
    "bematistes_aganice": "acraea_aganice",  # 1 image, 33 under the name on the right; label: Bematistes aganice; same author and year (Hewitson 1852), but no source says the two names are one species
    "bibasis_harisa": "burara_harisa",  # 58 images, 21 under the name on the right; labels: 7 read Bibasis harisa consobrina, 3 read Bibasis harisa, 2 other; the Catalogue of Life lists Burara as a synonym of Bibasis, but no source ties the two species names
    "callithea_leprieurii": "asterope_leprieuri",  # 3 images, 41 under the name on the right; labels: all 3 read Callithea leprieurii; same author and year (Feisthamel 1835), but no source says the two names are one species
    "callithea_sapphira": "asterope_sapphira",  # 5 images; labels: all 5 read Callithea sapphira; NCBI accepts the name on the right, but no source ties it to this name
    "catagramma_hydaspes": "callicore_hydaspes",  # 1 image, 36 under the name on the right; label: Catagramma hydaspes aiaces; same author and year (Drury 1782), but no source says the two names are one species
    "catagramma_hystaspes": "paulogramma_hystaspes",  # 1 image; same author and year (Fabricius 1781), but no source says the two names are one species
    "catagramma_pitheas": "callicore_pitheas",  # 1 image, 20 under the name on the right; the Catalogue of Life lists Callicore as a synonym of Catagramma, but no source ties the two species names
    "catuna_angustatum": "evena_angustatum",  # 10 images; labels: all 10 read Catuna angustatum; the tree holds Catuna species under Evena, but no source ties the two species names
    "catuna_oberthueri": "evena_oberthueri",  # 7 images; labels: all 7 read Catuna oberthueri; same author and year (Karsch 1894), but no source says the two names are one species
    "chalceria_rubida": "lycaena_rubidus",  # 1 image, 26 under the name on the right; no checklist holds the directory's name, so no source ties it to the name on the right
    "charaxes_catochrous": "charaxes_catachrous",  # 1 image, 1 under the other spelling; label: Charaxes catochrous; no source says the two spellings are one name
    "charidryas_nycteis": "chlosyne_nycteis",  # 1 image, 178 under the name on the right; the Catalogue of Life lists Charidryas as a synonym of Chlosyne, but no source ties the two species names
    "clossiana_jerdoni": "boloria_jerdoni",  # 3 images; labels: all 3 read Clossiana jerdoni; the trees hold Clossiana species under Boloria, but no source ties the two species names
    "cybdelis_phaesyle": "cybdelis_phaesyla",  # 7 images, 9 under the other spelling; labels: 6 read Cybdelis boliviana, 1 read Cybdelis phaesyle boliviana; no source says the two spellings are one name
    "cyllopsis_henshawi": "cyllopsis_pyracmon",  # 1 image; no GBIF record; the subspecies of the directory euptychia_henshawi under another genus name, on the shared epithet alone
    "danaus_acleophile": "danaus_cleophile",  # 1 image, 19 under the other spelling; no source says the two spellings are one name
    "dioriste_tauropolis": "oxeoschistus_tauropolis",  # 9 images, 2 under the name on the right; labels: all 9 read Oxeoschistus cothon; no source says the two names are one species
    "doleschallia_noorna": "doleschallia_noorua",  # 1 image, 13 under the other spelling; label: Doleschallia noorna; no source says the two spellings are one name
    "elbella_scylla": "microceris_scylla",  # 6 images, 2 under the name on the right; labels: all 4 read Elbella scylla; no source says the two names are one species
    "eresia_eranites": "castilia_eranites",  # 1 image, 9 under the name on the right; label: Eresia eranites; a smaller checklist lists Castilia as a synonym of Eresia, but no source ties the two species names
    "eunica_chlorochroa": "eunica_chlororhoa",  # 3 images, 1 under the other spelling; labels: all 3 read Eunica chlorochroa; same author and year (Salvin 1869), but no source says the two spellings are one name
    "euristrymon_favonius": "satyrium_favonius",  # 2 images, 1 under the name on the right; no checklist holds the directory's name, so no source ties it to the name on the right
    "euristrymon_ontario": "satyrium_favonius",  # 1 image; no GBIF record; the subspecies of the directory fixsenia_ontario under another genus name, on the shared epithet alone
    "eurodryas_orientalis": "euphydryas_orientalis",  # 3 images; labels: all 3 read Eurodryas orientalis; NCBI accepts the name on the right, but no source ties it to this name
    "falcapica_midea": "anthocharis_midea",  # 1 image, 122 under the name on the right; a smaller checklist lists Falcapica as a synonym of Anthocharis, but no source ties the two species names
    "gonepteryx_maerula": "anteos_maerula",  # 1 image, 102 under the name on the right; no checklist holds the directory's name, so no source ties it to the name on the right
    "greta_nero": "godyris_nero",  # 18 images, 10 under the name on the right; labels: all 12 read Greta nero; no source says the two names are one species
    "hypanartia_lindingii": "hypanartia_lindigii",  # 1 image, 1 under the other spelling; label: Hypanartia lindingii; same author and year (Felder 1862), but no source says the two spellings are one name
    "iambrix_obliquans": "idmon_obliquans",  # 1 image, 18 under the name on the right; same author and year (Mabille 1893), but no source says the two names are one species
    "incisalia_augustus": "callophrys_augustinus",  # 5 images, 2 under the name on the right; labels: 3 read Callophrys augustinus croesioides, 1 read Incisalia augustus iroides, 1 other; no checklist links the two names
    "libytheana_bachmanii": "libytheana_bachmanni",  # 3 images, 13 under the other spelling; no GBIF record; the spellings differ only in a double consonant and -i / -ii, and no source says they are one name
    "megathymus_beulabae": "megathymus_beulahae",  # 2 images, 2 under the other spelling; labels: all 2 read Megathymus beulabae; no source says the two spellings are one name
    "mitoura_loki": "callophrys_loki",  # 2 images, 247 under the name on the right; no checklist holds the directory's name, so no source ties it to the name on the right
    "mitoura_thornei": "callophrys_thornei",  # 101 images; ITIS and the Catalogue of Life accept the name on the right, but no source ties it to this name
    "murgaria_toxeus": "achalarus_toxeus",  # 2 images, 14 under the name on the right; labels: all 2 read Murgaria toxeus; ITIS lists Murgaria as a synonym of Achalarus, but no source ties the two species names
    "neolycaena_tengstraemi": "neolycaena_tengstroemi",  # 2 images, 4 under the other spelling; labels: both read Neolycaena davidi tangutica; a checklist gives both spellings the same author and year (Erschoff 1874) and they differ only in ae / oe, but GBIF holds them as two species and no source says they are one name
    "oleria_phemonoe": "oleria_phenomoe",  # 5 images, 1 under the other spelling; labels: all 5 read Oleria phemonoe; no source says the two spellings are one name
    "panthiades_m-album": "parrhasius_m-album",  # 2 images, 33 under the name on the right; no checklist holds the directory's name, so no source ties it to the name on the right
    "perisama_bonplandii": "perisama_bomplandii",  # 15 images, 30 under the other spelling; labels: 5 read Perisama dorbignyi jurinei, 3 read Perisama dorbignyi, 4 other; same author and year (Guérin-méneville 1844), but no source says the two spellings are one name
    "perisama_vaninka": "mesotaenia_vaninka",  # 3 images, 14 under the name on the right; labels: 1 read Perisama philiatra, 1 read Perisama gonalia, 1 other; the Catalogue of Life lists Mesotaenia as a synonym of Perisama, but no source ties the two species names
    "phaedrotes_piasus": "glaucopsyche_piasus",  # 1 image, 51 under the name on the right; no source says the two names are one species
    "philotes_battoides": "euphilotes_battoides",  # 1 image, 172 under the name on the right; no checklist holds the directory's name, so no source ties it to the name on the right
    "philotes_enoptes": "euphilotes_enoptes",  # 1 image, 347 under the name on the right; no checklist holds the directory's name, so no source ties it to the name on the right
    "plebejus_artaxerxes": "aricia_artaxerxes",  # 10 images, 1513 under the name on the right; labels: all 10 read Plebejus artaxerxes; no source says the two names are one species
    "plebejus_trappi": "kretania_trappi",  # 2 images, 5 under the name on the right; labels: all 2 read Plebejus trappi; same author and year (Verity 1927), but no source says the two names are one species
    "polygonia_aureum": "polygonia_c-aureum",  # 1 image, 20 under the other spelling; label: Polygonia aureus; no source says the two spellings are one name
    "polyommatus_sarta": "alpherakya_sarta",  # 12 images, 11 under the name on the right; labels: 9 read Lycaena sartha, 3 read Polyommatus sartus; same author and year (Alphéraky 1882), but no source says the two names are one species
    "pseudonica_flavilla": "nica_flavilla",  # 1 image, 45 under the name on the right; the Catalogue of Life lists Pseudonica as a synonym of Nica, but no source ties the two species names
    "pterourus_cleotas": "papilio_cleotas",  # 1 image; no source says the two names are one species
    "rapala_iarbus": "rapala_iarbas",  # 3 images, 28 under the other spelling; labels: all 3 read Rapala iarbus; same author and year (Fabricius 1787), but no source says the two spellings are one name
    "sallya_madagascariensis": "sevenia_madagascariensis",  # 3 images; labels: all 3 read Sallya madagascariensis; the tree holds Sallya species under Sevenia, but no source ties the two species names
    "spindasis_seliga": "cigaritis_seliga",  # 3 images; labels: all 3 read Spindasis seliga seliga; NCBI accepts the name on the right, but no source ties it to this name
    "thyridia_themisto": "methona_themisto",  # 1 image, 37 under the name on the right; only a smaller checklist lists it as a synonym of the name on the right
    "toxidia_reitmanni": "toxidia_rietmanni",  # 2 images, 47 under the other spelling; no source says the two spellings are one name
}

# Entries a source of ours supports and the release contradicts: it holds the two names as two accepted species.
# Most are a subspecies that GBIF's backbone and the release hold as a species, which the museums' records name
# as a subspecies of the species on the right. The release is asked about each record's own name as well
# (record_adjustments.csv), so the records it holds under the species on the right are read there one by one;
# the directory's name itself stays the species the release says it is. One is a name the release files under
# another species than other checklists do (hemiargus_ceraunus_gyas), which is no ground for an entry of
# NAME_MISAPPLIED.
COL_HOLDS_APART = {
    "ascia_acrisa": "cepora_perimale",  # the release holds Ascia acrisa and Cepora perimale as two species. museums: all 3 as Cepora perimale acrisa
    "cercyonis_paulus": "cercyonis_sthenele",  # the release holds Cercyonis paulus and Cercyonis sthenele as two species. museums: all 60 as Cercyonis sthenele paulus
    "cercyonis_wheeleri": "cercyonis_pegala",  # the release holds Cercyonis wheeleri and Cercyonis pegala as two species. museums: all 27 as Cercyonis pegala wheeleri
    "clossiana_montinus": "boloria_chariclea",  # the release holds Clossiana montinus and Clossiana chariclea as two species. museums: all 8 as Boloria chariclea montinus
    "colotis_annae": "colotis_danae",  # the release holds Colotis annae and Colotis danae as two species. museums: all 6 as Colotis danae annae
    "cupido_orcus": "glaucopsyche_lygdamus",  # the release holds Cupido orcus and Glaucopsyche lygdamus as two species. museums: its one record as Glaucopsyche lygdamus orcus
    "cupido_pardalis": "icaricia_icarioides",  # the release holds Cupido pardalis and Icaricia icarioides as two species. museums: its one record as Plebejus icarioides pardalis; NCBI lists Plebejus icarioides as a synonym of the name on the right
    "cupido_pheres": "icaricia_icarioides",  # the release holds Cupido pheres and Icaricia icarioides as two species. museums: 2 as Plebejus icarioides pheres, 1 as Plebejus icarioides evius; NCBI lists Plebejus icarioides as a synonym of the name on the right
    "elkalyce_texana": "cupido_comyntas",  # the release holds Elkalyce texana and Elkalyce comyntas as two species. museums: 3 as Cupido comyntas texana, 1 as Everes texana
    "euphydryas_beckeri": "euphydryas_aurinia",  # the release holds Eurodryas desfontainii and Eurodryas aurinia as two species. museums: all 2 as Euphydryas aurinia beckeri
    "euptychia_dorothea": "cyllopsis_pertepida",  # the release holds Euptychia dorothea and Cyllopsis pertepida as two species. museums: 17 as Cyllopsis pertepida dorothea, 3 as Cyllopsis pertepida avicula
    "euptychia_henshawi": "cyllopsis_pyracmon",  # the release holds Euptychia henshawi and Euptychia pyracmon as two species. museums: all 4 as Cyllopsis pyracmon henshawi
    "euptychia_maniola": "cyllopsis_pertepida",  # the release holds Euptychia maniola and Cyllopsis pertepida as two species. museums: all 4 as Cyllopsis pertepida maniola
    "fixsenia_ontario": "satyrium_favonius",  # the release holds Fixsenia ontario and Fixsenia favonius as two species. museums: 1 as Satyrium favonius ontario, 1 as Satyrium favonius violae
    "hamadryas_arethusa": "hamadryas_laodamia",  # the release holds Hamadryas arethusa and Hamadryas laodamia as two species. museums: all 2 as Hamadryas laodamia saurites
    "hemiargus_ceraunus_gyas": "hemiargus_ceraunus",  # the release files Hemiargus ceraunus gyas (W. H. Edwards, 1871), and Lycaena gyas Edwards, 1871, under Echinargus isola, Reakirt's blue, and holds Hemiargus ceraunus, the Ceraunus blue, as a species. 1 image comes with this name, and the museums give it to 359 records of echinargus_isola; ITIS and the Butterflies of America list hold gyas as a subspecies of Hemiargus ceraunus. Another checklist's preference is no ground for an entry of NAME_MISAPPLIED: these 360 images are in the class echinargus_isola
    "hesperia_harpalus": "hesperia_colorado",  # the release holds Hesperia harpalus and Hesperia comma as two species. museums: 47 as Hesperia colorado idaho, 35 as Hesperia colorado harpalus, 1 under other names
    "incisalia_angustinus": "callophrys_augustinus",  # the release holds Incisalia angustinus and Incisalia irioides as two species. 212 images, 2 under the name on the right; labels: all 12 read Incisalia augustinus iroides; NCBI lists Incisalia augustinus as a synonym of the name on the right
    "leptotes_theonus": "leptotes_cassius",  # the release holds Leptotes theonus and Leptotes cassius as two species. museums: 104 as Leptotes cassius theonus, 57 as Leptotes cassius cassidula, 2 under other names
    "limenitis_astyanax": "limenitis_arthemis",  # the release holds Limenitis astyanax and Limenitis arthemis as two species. museums: 80 as Limenitis arthemis astyanax, 2 as Limenitis astyanax
    "lycaena_annetta": "plebejus_melissa",  # the release holds Lycaena annetta and Lycaeides melissa as two species. museums: all 19 as Plebejus melissa annetta
    "lycaena_arethusa": "lycaena_phlaeas",  # the release holds Lycaena hypophlaeas and Lycaena phlaeas as two species. museums: its one record as Lycaena phlaeas arethusa
    "lycaena_aster": "plebejus_idas",  # the release holds Lycaena aster and Lycaeides idas as two species. museums: all 21 as Plebejus idas aster
    "lycaena_hypophlaeas": "lycaena_phlaeas",  # the release holds Lycaena hypophlaeas and Lycaena phlaeas as two species. museums: all 195 as Lycaena phlaeas hypophlaeas
    "lycaena_rustica": "plebejus_glandon",  # the release holds Lycaena rustica and Agriades glandon as two species. museums: all 4 as Plebejus glandon rustica
    "lycorea_eva": "eueides_isabella",  # the release holds Lycorea eva and Eueides isabella as two species. museums: its one record as Eueides isabella eva
    "occidryas_rubicunda": "euphydryas_editha",  # the release holds Occidryas rubicunda and Occidryas editha as two species. museums: all 31 as Euphydryas editha rubicunda
    "oeneis_daura": "oeneis_alberta",  # the release holds Oeneis daura and Oeneis alberta as two species. museums: all 12 as Oeneis alberta daura
    "oeneis_semidea": "oeneis_melissa",  # the release holds Oeneis semidea and Oeneis melissa as two species. museums: all 46 as Oeneis melissa semidea
    "phaedrotes_catalina": "glaucopsyche_piasus",  # the release holds Phaedrotes catalina and Glaucopsyche piasus as two species. museums: 2 as Glaucopsyche piasus daunia, 1 as Lycaena catalina
    "phaedrotes_sagittigera": "glaucopsyche_piasus",  # the release holds Phaedrotes sagittigera and Glaucopsyche piasus as two species. museums: all 96 as Glaucopsyche piasus sagittigera
    "phyciodes_montana": "phyciodes_pulchella",  # the release holds Phyciodes montana and Phyciodes tharos as two species. museums: all 6 as Phyciodes pulchella montana
    "plebejus_aquilo": "agriades_aquilo",  # the release holds Plebejus aquilo and Agriades glandon as two species. 4 images, 125 under the name on the right; a smaller checklist lists it as a synonym of that name
    "plebejus_scudderii": "plebejus_idas",  # the release holds Plebejus scudderii and Lycaeides idas as two species. museums: 47 as Plebejus idas scudderii, 4 as Plebejus anna lotis
    "polygonia_hylas": "polygonia_faunus",  # the release holds Polygonia hylas and Polygonia faunus as two species. museums: all 4 as Polygonia faunus hylas
    "polyommatus_mariscolore": "polyommatus_icarus",  # the release holds Polyommatus mariscolore and Polyommatus icarus as two species. museums: all 1386 as Polyommatus icarus mariscolore
    "pyrgus_wyandot": "pyrgus_centaureae",  # the release holds Pyrgus wyandot and Pyrgus centaureae as two species. museums: 8 as Pyrgus centaureae wyandot, 2 as Pyrgus centaureae freija
    "scolitantides_excellens": "luthrodes_cleotas",  # the release holds Scolitantides excellens and Luthrodes cleotas as two species. museums: all 9 as Luthrodes cleotas excellens
    "speyeria_leto": "speyeria_cybele",  # the release holds Speyeria leto and Speyeria cybele as two species. museums: 13 as Speyeria cybele leto, 1 as Speyeria leto
    "speyeria_nitocris": "speyeria_nokomis",  # the release holds Speyeria nitocris and Speyeria nokomis as two species. museums: its one record as Speyeria nokomis nitocris
    "stalachtis_zephyritis": "stalachtis_phaedusa",  # the release holds Stalachtis zephyritis and Stalachtis phaedusa as two species. museums: its one record as Stalachtis phaedusa zephyritis
    "strymon_falacer": "satyrium_calanus",  # the release holds Strymon falacer and Satyrium calanus as two species. museums: all 73 as Satyrium calanus falacer
    "strymon_strigosa": "satyrium_liparops",  # the release holds Strymon strigosa and Satyrium liparops as two species. museums: all 30 as Satyrium liparops strigosa
    "thecla_autolycus": "satyrium_favonius",  # the release holds Thecla autolycus and Fixsenia favonius as two species. museums: all 4 as Satyrium favonius autolycus
    "thecla_citima": "hypaurotis_crysalus",  # the release holds Thecla citima and Hypaurotis crysalus as two species. museums: all 2 as Hypaurotis crysalus citima
    "thecla_dryope": "satyrium_sylvinus",  # the release holds Thecla dryope and Strymon sylvinus as two species. museums: all 35 as Satyrium sylvinus dryope
    "thecla_oslari": "phaeostrymon_alcestis",  # the release holds Thecla oslari and Phaeostrymon alcestis as two species. museums: its one record as Phaeostrymon alcestis oslari
    "thecla_pudica": "strymon_melinus",  # the release holds Thecla pudica and Strymon melinus as two species. museums: all 145 as Strymon melinus pudica
    "thecla_sarita": "chlorostrymon_simaethis",  # the release holds Thecla sarita and Chlorostrymon simaethis as two species. museums: all 136 as Chlorostrymon simaethis sarita
    "thecla_schryveri": "callophrys_mossii",  # the release holds Thecla schryveri and Thecla mossi as two species. museums: all 21 as Callophrys mossii schryveri
}


# =============================================================================================================
# CID_TO_TIP_ADJUSTMENTS: name -> the tree tip its species stands on, or None for no tip
#
# The name on the left is any name of the species (col.species_of gives the class). A tip the release reads
# itself -- its label is a name the release holds -- needs no entry.
# =============================================================================================================

# The tree spells the species' name another way, which the release does not hold.
TIP_RESPELLED = {
    "acada_biseriatus": "acada_biseriata",  # 11 images; a smaller checklist lists it as a synonym of the tip's name
    "amphidecta_callioma": "amphidecta_calliomma",  # 8 images; labels: all 8 read Amphidecta calliomma
    "anartia_lytraea": "anartia_lytrea",  # 81 images; labels: all 12 read Anartia lytrea
    "apaturina_erminea": "apaturina_erminia",  # 20 images; NCBI lists the tip's name as its synonym
    "bicyclus_danckelmanni": "bicyclus_danckelmani",  # 2 images; labels: all 2 read Bicyclus danckelmani
    "celaenorrhinus_aurivittata": "celaenorrhinus_aurivittatus",  # 16 images; both are listed as synonyms of Aurivittia aurivittata; museums: 16 as Celaenorrhinus cameroni
    "cercyonis_meadi": "cercyonis_meadii",  # 27 images; labels: all 12 read Cercyonis meadii
    "charaxes_hildebrandtii": "charaxes_hildebrandti",  # 3 images; NCBI lists the tip's name as its synonym
    "deramas_livena": "deramas_livens",  # 21 images; labels: all 12 read Deramas livens livens
    "elzunia_humboldtii": "elzunia_humboldt",  # 34 images; labels: 3 read Elzunia humboldt cassandrina, 2 read Elzunia humboldt judsoni, 7 other
    "erebia_alberganus": "erebia_albergana",  # 29 images; NCBI lists it as a synonym of the tip's name
    "erebia_cyclopius": "erebia_cyclopia",  # 8 images; NCBI holds both spellings under one species
    "erebia_hewitsonii": "erebia_hewitsoni",  # 3 images; labels: all 3 read Erebia hewitsoni; NCBI holds both spellings under one species
    "erebia_kefersteinii": "erebia_kefersteini",  # 5 images; labels: all 5 read Erebia kefersteini
    "erebia_montanus": "erebia_montana",  # 16 images; a smaller checklist lists it as a synonym of the tip's name
    "erebia_pawloskii": "erebia_pawlowskii",  # 1 image; NCBI lists the tip's name as its synonym
    "eumaeus_minijas": "eumaeus_minyas",  # 2 images; labels: all 2 read Eumaeus minyas
    "eunica_maia": "eunica_maja",  # 24 images; labels: all 12 read Eunica maja
    "heliconius_numatus": "heliconius_numata",  # 99 images; labels: all 12 read Heliconius numata
    "hyalenna_perasippe": "hyalenna_perasippa",  # 2 images; NCBI holds both spellings under one species
    "hyponephele_lupinus": "hyponephele_lupina",  # 27 images; labels: 11 of 12 read Hyponephele lupina; NCBI holds both spellings under one species
    "ithomia_leilae": "ithomia_leila",  # 2 images; labels: all 2 read Ithomia leila
    "kobrona_kobres": "kobrona_kobros",  # 2 images; labels: all 2 read Kobrona kobros
    "morpho_amphitrion": "morpho_amphitryon",  # 13 images; labels: all 11 read Morpho amphitryon
    "opsiphanes_boisduvalii": "opsiphanes_boisduvallii",  # 7 images; NCBI holds both spellings under one species
    "pareronia_jobaea": "pareronia_iobaea",  # 27 images; NCBI lists the tip's name as its synonym
    "perisama_lebasii": "perisama_lebasi",  # 11 images; a smaller checklist lists the tip's name as its synonym
    "pistoria_nigropuncta": "pistoria_nigropunctata",  # 84 images; labels: all 12 read Pistoria nigropunctata kratke
    "polyura_narcaeus": "polyura_narcaea",  # 28 images; NCBI lists the tip's name as its synonym
    "satyrium_eximium": "satyrium_eximia",  # 5 images; labels: all 5 read Satyrium eximia; NCBI holds both spellings under one species
    "udara_albocaerulea": "udara_albocaeruleus",  # 18 images; NCBI lists the tip's name as its synonym
    "vanessa_dejeani": "vanessa_dejeanii",  # 10 images; labels: all 10 read Vanessa dejeanii
    "zeuxidia_aurelia": "zeuxidia_aurelius",  # 30 images; labels: all 6 read Zeuxidia aurelius; same author and year (Cramer 1777)
    "zeuxidia_dohrni": "zeuxidia_dorhni",  # 5 images; NCBI holds both spellings under one species
}

# The tree holds the species under another genus name, which the release does not hold: mostly a later split
# of the genus (Mycalesis into Mydosama, Telinga, Culapa and Lohora, Acraea into Telchinia and Bematistes).
# NCBI lists the name on the left as a synonym of the tip's for nearly all of these.
TIP_OTHER_GENUS = {
    "achalarus_albociliatus": "cecropterus_albociliatus",  # 11 images; NCBI lists it as a synonym of the tip's name
    "achalarus_casica": "cecropterus_casica",  # 9 images; NCBI lists it as a synonym of the tip's name
    "achalarus_toxeus": "cecropterus_toxeus",  # 14 images; NCBI lists it as a synonym of the tip's name
    "acraea_acerata": "telchinia_acerata",  # 20 images; NCBI lists it as a synonym of the tip's name
    "acraea_alcinoe": "bematistes_alcinoe",  # 7 images; NCBI lists it as a synonym of the tip's name
    "acraea_alciope": "telchinia_alciope",  # 19 images; NCBI lists it as a synonym of the tip's name
    "acraea_bonasia": "telchinia_bonasia",  # 24 images; NCBI lists it as a synonym of the tip's name
    "acraea_encedana": "telchinia_encedana",  # 19 images; NCBI lists it as a synonym of the tip's name
    "acraea_erinome": "actinote_erinome",  # 10 images; NCBI lists it as a synonym of the tip's name
    "acraea_jodutta": "telchinia_jodutta",  # 13 images; NCBI lists it as a synonym of the tip's name
    "acraea_johnstoni": "telchinia_johnstoni",  # 15 images; NCBI lists it as a synonym of the tip's name
    "acraea_lycoa": "telchinia_lycoa",  # 17 images; NCBI lists it as a synonym of the tip's name
    "acraea_oberthueri": "telchinia_oberthueri",  # 6 images; NCBI lists it as a synonym of the tip's name
    "acraea_parrhasia": "telchinia_parrhasia",  # 46 images; NCBI lists it as a synonym of the tip's name
    "acraea_peneleos": "telchinia_peneleos",  # 17 images; NCBI lists it as a synonym of the tip's name
    "acraea_perenna": "telchinia_perenna",  # 13 images; NCBI lists it as a synonym of the tip's name
    "acraea_vesperalis": "telchinia_vesperalis",  # 1 image; NCBI lists it as a synonym of the tip's name
    "altinote_alcione": "actinote_alcione",  # 29 images; NCBI lists it as a synonym of the tip's name
    "altinote_dicaeus": "actinote_dicaeus",  # 49 images; NCBI lists it as a synonym of the tip's name
    "altinote_eresia": "actinote_eresia",  # 9 images; NCBI lists it as a synonym of the tip's name
    "altinote_negra": "actinote_negra",  # 32 images; NCBI lists it as a synonym of the tip's name
    "altinote_ozomene": "actinote_ozomene",  # 53 images; NCBI lists it as a synonym of the tip's name
    "aphrissa_boisduvalii": "phoebis_boisduvalii",  # 26 images; NCBI holds the tip's name as a name of the same species
    "argynnis_zenobia": "argynnnis_zenobia",  # the tip is the tree's own spelling of Argynnis zenobia
    "arita_arita": "tigasis_arita",  # 1 image; NCBI lists it as a synonym of the tip's name
    "autochton_cellus": "telegonus_cellus",  # 30 images; NCBI lists the tip's name as its synonym
    "burnsius_albezens": "burnsius_albescens",  # the tip's sequence is the voucher NVG-7554 (SRR7174499), which fig. 3b of Zhang, Cong, Burns & Grishin 2022 places in Burnsius albezens: the tree was labelled before that species was named
    "callicore_tolima": "paulogramma_tolima",  # 32 images; NCBI lists it as a synonym of the tip's name
    "celaenorrhinus_bettoni": "bettonula_bettoni",  # 2 images; NCBI lists it as a synonym of the tip's name
    "celaenorrhinus_homeyeri": "apallaga_homeyeri",  # 1 image; NCBI lists it as a synonym of the tip's name
    "elbella_adonis": "microceris_adonis",  # 1 image; NCBI lists the tip's name as its synonym
    "elbella_iphinous": "microceris_iphinous",  # 1 image; NCBI lists it as a synonym of the tip's name
    "elbella_theseus": "microceris_theseus",  # 2 images; NCBI lists the tip's name as its synonym
    "emesis_zela": "apodemia_zela",  # 29 images; NCBI lists it as a synonym of the tip's name
    "erysichton_palmyra": "jameela_palmyra",  # 14 images; NCBI lists it as a synonym of the tip's name
    "euptychia_borasta": "yphthimoides_borasta",  # 1 image; NCBI lists it as a synonym of the tip's name
    "euptychia_ernestina": "atlanteuptychia_ernestina",  # 1 image; NCBI lists it as a synonym of the tip's name
    "euptychia_francisca": "magneuptychia_francisca",  # 2 images; NCBI lists both as synonyms of Caeruleuptychia francisca
    "euptychia_pronophila": "forsterinaria_pronophila",  # 1 image; NCBI lists it as a synonym of the tip's name
    "euptychia_straminea": "yphthimoides_straminea",  # 1 image; NCBI lists it as a synonym of the tip's name
    "euthalia_telchinia": "kirontisa_telchinia",  # 11 images; NCBI lists the tip's name as its synonym
    "favonius_orientalis": "neozephyrus_orientalis",  # 13 images; both are listed as synonyms of Hypaurotis orientalis
    "greta_alphesiboea": "hypomenitis_alphesiboea",  # 1 image; NCBI lists it as a synonym of the tip's name
    "greta_dercetis": "hypomenitis_dercetis",  # 5 images; NCBI lists it as a synonym of the tip's name
    "greta_esula": "hypomenitis_esula",  # 2 images; NCBI lists it as a synonym of the tip's name
    "greta_gardneri": "hypomenitis_gardneri",  # 5 images; NCBI lists it as a synonym of the tip's name
    "greta_libethris": "hypomenitis_libethris",  # 2 images; NCBI lists it as a synonym of the tip's name
    "greta_ochretis": "hypomenitis_ochretis",  # 1 image; NCBI lists it as a synonym of the tip's name
    "greta_polissena": "hypomenitis_polissena",  # 7 images; NCBI lists it as a synonym of the tip's name
    "issoria_inca": "yramea_inca",  # 5 images; NCBI lists it as a synonym of the tip's name
    "magneuptychia_gera": "nubila_gera",  # 4 images; NCBI lists it as a synonym of the tip's name
    "mimardaris_sela": "ardaris_sela",  # 3 images; NCBI lists it as a synonym of the tip's name
    "mycalesis_adolphei": "telinga_adolphei",  # 3 images; NCBI lists it as a synonym of the tip's name
    "mycalesis_aethiops": "mydosama_aethiops",  # 5 images; NCBI lists it as a synonym of the tip's name
    "mycalesis_amoena": "culapa_amoena",  # 3 images; NCBI lists it as a synonym of the tip's name
    "mycalesis_anapita": "mydosama_anapita",  # 25 images; NCBI lists it as a synonym of the tip's name
    "mycalesis_barbara": "mydosama_barbara",  # 56 images; NCBI lists it as a synonym of the tip's name
    "mycalesis_biliki": "mydosama_biliki",  # 1 image; NCBI lists it as a synonym of the tip's name
    "mycalesis_durga": "mydosama_durga",  # 5 images; NCBI lists it as a synonym of the tip's name
    "mycalesis_haasei": "lohora_haasei",  # 6 images; NCBI lists it as a synonym of the tip's name; labels: all 6 read Mycalesis haasei. The release holds the label of another tip, lohora_unipupillata, under this species too
    "mycalesis_itys": "mydosama_itys",  # 1 image; NCBI lists it as a synonym of the tip's name
    "mycalesis_janardana": "telinga_janardana",  # 42 images; NCBI lists it as a synonym of the tip's name
    "mycalesis_maianeas": "mydosama_maianeas",  # 20 images; NCBI lists it as a synonym of the tip's name
    "mycalesis_misenus": "telinga_misenus",  # 6 images; NCBI lists it as a synonym of the tip's name
    "mycalesis_mnasicles": "culapa_mnasicles",  # 20 images; NCBI lists it as a synonym of the tip's name
    "mycalesis_mucia": "mydosama_mucia",  # 13 images; NCBI lists it as a synonym of the tip's name
    "mycalesis_oculus": "telinga_oculus",  # 5 images; NCBI lists it as a synonym of the tip's name
    "mycalesis_phidon": "mydosama_phidon",  # 40 images; NCBI lists it as a synonym of the tip's name
    "mycalesis_richardi": "mydosama_richardi",  # 13 images; NCBI lists it as a synonym of the tip's name
    "mycalesis_sirius": "mydosama_sirius",  # 61 images; NCBI lists it as a synonym of the tip's name
    "mycalesis_splendens": "mydosama_splendens",  # 95 images; NCBI lists it as a synonym of the tip's name
    "mycalesis_tagala": "culapa_tagala",  # 3 images; NCBI lists it as a synonym of the tip's name
    "mycalesis_terminus": "mydosama_terminus",  # 246 images; NCBI lists it as a synonym of the tip's name
    "mycalesis_unica": "devyatkinia_unica",  # 1 image; NCBI lists it as a synonym of the tip's name
    "myscelus_belti": "agara_belti",  # 3 images; NCBI lists it as a synonym of the tip's name
    "neolycaena_tengstroemi": "satyrium_tengstroemi",  # 4 images; NCBI lists the tip's name as its synonym
    "nesolycaena_albosericea": "candalides_albosericea",  # 77 images; NCBI lists it as a synonym of the tip's name
    "ocyba_calathana": "porphyrogenes_calathana",  # 3 images; NCBI lists it as a synonym of the tip's name
    "polythrix_asine": "ectomis_asine",  # 4 images; NCBI lists it as a synonym of the tip's name
    "protogoniomorpha_cytora": "junonia_cytora",  # 15 images; NCBI lists it as a synonym of the tip's name
    "pteronymia_sylvo": "episcada_sylvo",  # 6 images; NCBI lists it as a synonym of the tip's name
    "sallya_amulia": "sevenia_amulia",  # 8 images; NCBI lists it as a synonym of the tip's name
    "spialia_colotes": "ernsta_colotes",  # 3 images; NCBI lists it as a synonym of the tip's name
    "spindasis_takanonis": "cigaritis_takanonis",  # 3 images; NCBI lists it as a synonym of the tip's name
    "thoressa_varia": "praethoressa_varia",  # 14 images; NCBI lists it as a synonym of the tip's name
    "thorybes_confusis": "cecropterus_confusis",  # 4 images; NCBI lists it as a synonym of the tip's name
    "vehilius_carasta": "gallio_carasta",  # 1 image; NCBI lists it as a synonym of the tip's name
}

# The two trees name the species differently, and the release holds neither tip's name.
TIP_NYMPH_TREE = {
    "acraea_neleus": "actinote_neleus",  # 20 images; NCBI lists it as a synonym of the tip's name
    "acraea_tenebrosa": "actinote_tenebrosa",  # 8 images; NCBI lists it as a synonym of the tip's name
    "dagon_pusilla": "dagon_pusillus",  # 3 images; NCBI lists it as a synonym of the tip's name
    "lamasia_lyncides": "athyma_lyncides",  # 11 images; NCBI lists it as a synonym of the tip's name
    "pandita_sinope": "athyma_sinope",  # 37 images; NCBI lists it as a synonym of the tip's name
    "taenaris_schoenbergi": "morphotenaris_schoenbergi",  # 14 images; NCBI lists the tip's name as its synonym
    "tatinga_thibetanus": "tatinga_thibetana",  # 5 images; both are listed as synonyms of Tatinga tibetana
}

TIP_LEPS_TREE = {
    "libytheana_carinenta": "prolibythea_carinenta",  # 136 images; NCBI holds the tip's name as a name of Libytheana carinenta
    "moneuptychia_paeon": "carminda_paeon",  # 20 images; NCBI lists it as a synonym of the tip's name
    "parthenos_sylvia": "parthenos_sylvina",  # 1 image; NCBI lists the tip's name as its synonym
    "taygetis_kerea": "taygetina_kerea",  # 8 images; NCBI lists it as a synonym of the tip's name
    "taygetomorpha_puritana": "pseudodebis_puritana",  # 2 images; NCBI lists it as a synonym of the tip's name
}

# The release holds several tips under the one species; the tip is the one the museums' names for the
# directory's records carry.
TIP_MUSEUM_NAMES = {
    "coenonympha_iphis": "coenonympha_glycerion",  # museums: 460 as Coenonympha glycerion, 7 as Coenonympha iphis, 11 under other names
    "euptychia_phocion": "neonympha_areolatus",  # the release holds both Neonympha areolatus and Neonympha helicta under this species, and the Lepidoptera tree has a tip of each; the Nymphalidae tree, which places the class, has neonympha_areolatus alone
    "napeogenes_cyrianassa": "napeogenes_gracilis",  # museums: all 2 as Napeogenes gracilis
    "pareuptychia_hesione": "pareuptychia_ocirrhoe",  # museums: 74 as Pareuptychia ocirrhoe, 2 as Pareuptychia lydia
    "thorybes_daunus": "cecropterus_bathyllus",  # museums: 41 of 43 as Thorybes bathyllus, which NCBI lists as a synonym of the tip's name
}

# No tip: the species is grafted by its taxonomy. The release holds a tip, or several, under the species, and
# the tip is not taken as the species' place on the tree.
TIP_NONE = {
    "magneuptychia_lea": None,  # its one tip, magneuptychia_lea_philippa_me (voucher LEP16939), is labelled as the subspecies philippa, which the revision of the group holds as a species apart from lea (Cisandina philippa and C. lea, Nakahara et al. 2022, doi:10.1093/isd/ixab028), while the release holds only Magneuptychia lea
    "prepona_pheridamas": None,  # 6 images; NCBI lists it as a synonym of Mesoprepona pheridamas, a tip: the species is that tip's, but on the Nymphalidae tree the tip stands among Anaeini (beside hypna_clytemnestra), not with the Preponini the release puts Prepona in, so the placement is not taken
    "taygetis_andromeda": None,  # the release holds Taygetis cleopatra and Taygetis leuctra under this species, and the Nymphalidae tree has a tip of each: 10 of the directory's 18 records are named Taygetis cleopatra by their museums, 1 Taygetis leuctra, the rest three other names, so neither tip is taken
}

CID_TO_TIP_ADJUSTMENTS = {
    **TIP_RESPELLED,
    **TIP_OTHER_GENUS,
    **TIP_NYMPH_TREE,
    **TIP_LEPS_TREE,
    **TIP_MUSEUM_NAMES,
    **TIP_NONE,
}

# Not applied, as UNCONFIRMED_NAMES: no source says the tip on the right is the species on the left.
UNCONFIRMED_TIPS = {
    "apatura_parisatis": "rohana_parisatis",  # 1 image; the Catalogue of Life lists the tip's name as its synonym, but its one label reads Rohana tonkiniana siamensis
    "baeotus_baeotus": "baeotus_beotus",  # 11 images; labels: all 11 read Baeotus baeotus; a checklist gives both spellings the same author and year (Doubleday 1849) and they differ only in ae / e, but GBIF holds them as two species and no source says they are one name
    "calinaga_lhatso": "calinaga_ihatso",  # 2 images; labels: all 2 read Calinaga lhatso; no source says the two spellings are one name
    "catuna_crithea": "evena_crithea",  # 13 images; labels: all 12 read Catuna crithea; same author and year (Drury 1773), but no source says the two names are one species
    "cymothoe_lucasii": "cymothoe_lucasi",  # 5 images; labels: all 5 read Cymothoe lucasii; the spellings differ only in -i / -ii, and no source says they are one name
    "elzunia_pavonii": "elzunia_pavoni",  # 8 images; labels: all 8 read Elzunia pavonii; the spellings differ only in -i / -ii, and no source says they are one name
    "henotesia_ankoma": "heteropsis_ankoma",  # 2 images; labels: all 2 read Strabena mabillei; same author and year (Mabille 1878), but no source says the two names are one species
    "mycalesis_dexamenus": "lohora_dexamenus",  # 7 images; NCBI lists it as a synonym of the tip's name, but labels: 4 read Mycalesis dexamenus, 3 Mycalesis dinon
    "mycalesis_mehadeva": "mydosama_mehadeva",  # 7 images; NCBI lists it as a synonym of the tip's name, but labels: 6 of 7 read Mycalesis comes
    "mycalesis_sara": "mydosama_sara",  # 25 images; NCBI lists it as a synonym of the tip's name, but labels: all 12 read Mycalesis interrupta woodsi
    "mycalesis_shiva": "mydosama_shiva",  # 3 images; NCBI lists it as a synonym of the tip's name, but labels: 2 of 3 read Mycalesis gotama
    "nelone_cadmeis": "exoplisia_cadmeis",  # 23 images; labels: all 12 read Charis cadytis (NCBI: Chadia cadytis); same author and year (Hewitson 1866), but no source says the two names are one species
    "patricia_olygyrtis": "patricia_oligyrtis",  # 1 image; label: Patricia demylus gemellus; the spellings differ only in i / y, and no source says they are one name. The class stands on the tip patricia_demylus, a name the release holds under its species
    "phoebis_boisduvali": "phoebis_boisduvalii",  # 1 image; no GBIF record; the spellings differ only in -i / -ii, and no source says they are one name
    "polyura_cognatus": "polyura_cognata",  # 6 images; labels: all 6 read Polyura cognatus; the spellings differ only in the gender ending, and no source says they are one name
    "pseudonympha_trimenii": "pseudonympha_trimeni",  # 3 images; labels: all 3 read Pseudonympha trimenii; the spellings differ only in -i / -ii, and no source says they are one name
    "sabina_sabina": "saniba_sabina",  # 1 image; label: Cymaenes nux; no source says the two names are one species
    "smyrna_karwinskii": "smyrna_karwinski",  # 11 images; labels: all 11 read Smyrna karwinskii; the spellings differ only in -i / -ii, and no source says they are one name
}
