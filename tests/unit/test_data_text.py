import random

from utils.data import gen_text


def test_gen_text_fills_known_tokens() -> None:
    random.seed(3)
    template = [
        ["$SEX$"],
        ["$COM$"],
        [" butterfly"],
    ]

    text = gen_text(
        {
            "species": "Danaus_plexippus",
            "common_name": "monarch",
        },
        template,
        dataset="leps",
        meta={"sex": "female"},
    )

    assert text == "female monarch butterfly"


def test_gen_text_falls_back_when_common_name_missing() -> None:
    random.seed(0)
    template = [["$COM$"]]

    text = gen_text(
        {
            "species": "Danaus_plexippus",
            "common_name": None,
        },
        template,
        dataset="leps",
    )

    assert text in {
        "Danaus plexippus",
        "animalia arthropoda insecta lepidoptera Danaus plexippus",
    }


def test_gen_text_uses_dataset_specific_taxonomy() -> None:
    template = [["$TAX$"]]

    cub_text = gen_text(
        {
            "order": "Passeriformes",
            "family": "Corvidae",
            "genus": "Cyanocitta",
            "species": "Cyanocitta_cristata",
            "common_name": "blue jay",
        },
        template,
        dataset="cub",
    )

    assert cub_text == "animalia chordata aves Passeriformes Corvidae Cyanocitta cristata"


def test_gen_text_taxonomy_does_not_repeat_genus_for_species() -> None:
    template = [["$TAX$"]]

    leps_text = gen_text(
        {
            "family": "nymphalidae",
            "genus": "tegosa",
            "species": "tegosa_guatemalena",
            "common_name": None,
        },
        template,
        dataset="leps",
    )

    assert leps_text == "animalia arthropoda insecta lepidoptera nymphalidae tegosa guatemalena"


def test_gen_text_common_name_underscores_become_spaces() -> None:
    template = [["$COM$"]]

    text = gen_text(
        {
            "species": "pelecanus_erythrorhynchos",
            "common_name": "white_pelican",
        },
        template,
        dataset="cub",
    )

    assert text == "white pelican"
