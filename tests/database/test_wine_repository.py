"""Focused tests for structured wine-region filtering."""

from pathlib import Path

import pytest

from src.database import get_db_connection, initialize_database
from src.database.repository import WineRepository


@pytest.fixture()
def regional_wines_db(temp_dir: Path) -> Path:
    """Create wines spanning primary, secondary, aliased, and unrelated regions."""
    db_path = temp_dir / "regional-wines.db"
    assert initialize_database(db_path)

    with get_db_connection(db_path) as conn:
        avincis = conn.execute(
            "INSERT INTO producers (name, country) VALUES (?, ?)",
            ("Avincis", "Romania"),
        ).lastrowid
        vinarte = conn.execute(
            "INSERT INTO producers (name, country) VALUES (?, ?)",
            ("Vinarte", "Romania"),
        ).lastrowid
        bauer = conn.execute(
            "INSERT INTO producers (name, country) VALUES (?, ?)",
            ("Crama Bauer", "Romania"),
        ).lastrowid
        domaine = conn.execute(
            "INSERT INTO producers (name, country) VALUES (?, ?)",
            ("Domaine Test", "France"),
        ).lastrowid

        dragasani = conn.execute(
            "INSERT INTO regions (primary_name, secondary_name, country) VALUES (?, ?, ?)",
            ("Oltenia", "Drăgăşani", "Romania"),
        ).lastrowid
        samburesti = conn.execute(
            "INSERT INTO regions (primary_name, country) VALUES (?, ?)",
            ("Sâmbureşti", "Romania"),
        ).lastrowid
        dealurile_olteniei = conn.execute(
            "INSERT INTO regions (primary_name, country) VALUES (?, ?)",
            ("Dealurile Olteniei", "Romania"),
        ).lastrowid
        burgundy = conn.execute(
            "INSERT INTO regions (primary_name, country) VALUES (?, ?)",
            ("Burgundy", "France"),
        ).lastrowid

        wines = (
            (1, "Avincis Olt de Vie", avincis, 2019, "Red", "Cabernet Sauvignon", dragasani),
            (2, "Soare", vinarte, 2018, "Red", "Cabernet Sauvignon", samburesti),
            (3, "Bauer Merlot", bauer, 2020, "Red", "Merlot", dealurile_olteniei),
            (4, "Burgundy Pinot Noir", domaine, 2021, "Red", "Pinot Noir", burgundy),
        )
        for wine in wines:
            conn.execute(
                """
                INSERT INTO wines (
                    id, source, wine_name, producer_id, vintage, wine_type, varietal, region_id
                ) VALUES (?, 'manual', ?, ?, ?, ?, ?, ?)
                """,
                wine,
            )
        conn.commit()

    return db_path


@pytest.mark.parametrize("region", ["Dragasani", "Drăgășani", "Drăgăşani", "  DRAGASANI  "])
def test_region_filter_normalizes_secondary_region_spellings(regional_wines_db: Path, region: str) -> None:
    """Accentless, comma-below, cedilla, case, and whitespace variants match."""
    wines = WineRepository(regional_wines_db).get_all(region_name=region)

    assert [wine.id for wine in wines] == [1]


@pytest.mark.parametrize("region", ["Samburesti", "Sâmburești", "Sâmbureşti"])
def test_region_filter_normalizes_primary_region_spellings(regional_wines_db: Path, region: str) -> None:
    """Primary structured region labels use the same Unicode normalization."""
    wines = WineRepository(regional_wines_db).get_all(region_name=region)

    assert [wine.id for wine in wines] == [2]


def test_region_filter_expands_aliases_and_preserves_partial_matching(regional_wines_db: Path) -> None:
    """Configured aliases and normalized partial searches remain supported."""
    repository = WineRepository(regional_wines_db)

    assert [wine.id for wine in repository.get_all(region_name="Bourgogne")] == [4]
    assert [wine.id for wine in repository.get_all(region_name="Burgundy")] == [4]
    assert [wine.id for wine in repository.get_all(region_name="drag")] == [1]


def test_region_filter_unknown_and_combined_filters_remain_bounded(regional_wines_db: Path) -> None:
    """Unknown input stays empty and region matching composes with other filters."""
    repository = WineRepository(regional_wines_db)

    assert repository.get_all(region_name="not a wine region") == []
    assert repository.get_all(region_name="   ") == []

    wines = repository.get_all(
        region_name="Drăgășani",
        producer_name="Avincis",
        wine_type="Red",
        vintage=2019,
        country="Romania",
        varietal="Cabernet",
    )
    assert [wine.id for wine in wines] == [1]

    assert repository.get_all(region_name="Drăgășani", producer_name="Crama Bauer") == []


@pytest.fixture()
def vintage_experiences_db(temp_dir: Path) -> Path:
    """Create matching vintages with partial and conflicting experience data."""
    db_path = temp_dir / "vintage-experiences.db"
    assert initialize_database(db_path)

    with get_db_connection(db_path) as conn:
        producer = conn.execute(
            "INSERT INTO producers (name, country) VALUES (?, ?)",
            ("Villa Vinea", "Romania"),
        ).lastrowid
        case_variant_producer = conn.execute(
            "INSERT INTO producers (name, country) VALUES (?, ?)",
            ("VILLA VINEA", "Romania"),
        ).lastrowid
        other_producer = conn.execute(
            "INSERT INTO producers (name, country) VALUES (?, ?)",
            ("Other Producer", "Romania"),
        ).lastrowid
        region = conn.execute(
            "INSERT INTO regions (primary_name, country) VALUES (?, ?)",
            ("Târnave", "Romania"),
        ).lastrowid
        case_variant_region = conn.execute(
            "INSERT INTO regions (primary_name, country) VALUES (?, ?)",
            ("TÂRNAVE", "Romania"),
        ).lastrowid
        other_region = conn.execute(
            "INSERT INTO regions (primary_name, country) VALUES (?, ?)",
            ("Dealu Mare", "Romania"),
        ).lastrowid

        wines = (
            (1, "Villa Vinea Rubin", producer, region, 2021),
            (2, "villa vinea rubin", case_variant_producer, case_variant_region, 2019),
            (3, "Villa Vinea Rubin", producer, region, 2018),
            (4, "Villa Vinea Rubin", producer, region, 2017),
            (5, "Villa Vinea Rubin", producer, region, 2016),
            (6, "Villa Vinea Rubin", producer, region, 2015),
            (7, "Villa Vinea Rubin", producer, region, 2014),
            (8, "Villa Vinea Rubin", producer, region, 2013),
            (9, "Villa Vinea Rubin", other_producer, region, 2012),
            (10, "Villa Vinea Rubin", producer, other_region, 2011),
            (11, "Villa Vinea Syrah", producer, region, 2010),
        )
        for wine in wines:
            conn.execute(
                """
                INSERT INTO wines (id, source, wine_name, producer_id, region_id, vintage, wine_type)
                VALUES (?, 'manual', ?, ?, ?, ?, 'Red')
                """,
                wine,
            )

        conn.execute(
            """
            INSERT INTO tastings (
                wine_id, personal_rating, do_like, tasting_notes, last_tasted_date
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (2, 92, 1, "Dark fruit and balanced tannins.", "2026-05-24"),
        )
        conn.execute("INSERT INTO tastings (wine_id, last_tasted_date) VALUES (?, ?)", (3, "2025-03-12"))
        conn.execute("INSERT INTO tastings (wine_id, personal_rating) VALUES (?, ?)", (4, 86))
        conn.execute("INSERT INTO tastings (wine_id, do_like) VALUES (?, ?)", (5, 0))
        conn.execute("INSERT INTO tastings (wine_id, tasting_notes) VALUES (?, ?)", (6, "Developed fruit."))
        conn.execute("INSERT INTO tastings (wine_id, is_defective) VALUES (?, ?)", (7, 1))
        conn.execute(
            "INSERT INTO tastings (wine_id, community_rating, tasting_notes) VALUES (?, ?, ?)",
            (8, 91, "   "),
        )
        conn.execute("INSERT INTO tastings (wine_id, personal_rating) VALUES (?, ?)", (9, 99))
        conn.execute("INSERT INTO tastings (wine_id, personal_rating) VALUES (?, ?)", (10, 98))
        conn.execute("INSERT INTO tastings (wine_id, personal_rating) VALUES (?, ?)", (11, 97))
        conn.commit()

    return db_path


def test_vintage_experiences_match_identity_and_order_personal_evidence(vintage_experiences_db: Path) -> None:
    """Matching vintages preserve attributed fields in deterministic order."""
    experiences = WineRepository(vintage_experiences_db).get_vintage_experiences(1)

    assert [experience["wine_id"] for experience in experiences] == [2, 3, 4, 5, 6, 7]
    assert experiences[0] == {
        "wine_id": 2,
        "vintage": 2019,
        "personal_rating": 92,
        "do_like": True,
        "is_defective": False,
        "tasting_notes": "Dark fruit and balanced tannins.",
        "last_tasted_date": "2026-05-24",
    }
    assert experiences[1]["last_tasted_date"] == "2025-03-12"
    assert experiences[2]["personal_rating"] == 86
    assert experiences[3]["do_like"] is False
    assert experiences[4]["tasting_notes"] == "Developed fruit."
    assert experiences[5]["is_defective"] is True


def test_vintage_experiences_exclude_community_only_and_other_identities(vintage_experiences_db: Path) -> None:
    """Community rows and producer, region, or wine-name mismatches stay excluded."""
    experiences = WineRepository(vintage_experiences_db).get_vintage_experiences(1)

    assert {experience["wine_id"] for experience in experiences}.isdisjoint({8, 9, 10, 11})
    assert WineRepository(vintage_experiences_db).get_vintage_experiences(999) == []
