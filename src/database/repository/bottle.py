"""Bottle repository"""
from datetime import datetime, date

from src.database import get_db_connection, build_update_query
from src.database.models import Bottle
from src.utils import get_default_db_path, logger


class BottleRepository:
    """Repository for bottle-related database operations."""

    def __init__(self, db_path: str | None = None):
        """
        Initialize bottle repository.

        Args:
            db_path: Optional path to database file
        """
        self.db_path = db_path or get_default_db_path()

    def get_by_id(self, bottle_id: int) -> Bottle | None:
        """
        Get bottle by ID.

        Args:
            bottle_id: Bottle ID

        Returns:
            Bottle agents or None if not found
        """
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM bottles WHERE id = ?", (bottle_id,))

            row = cursor.fetchone()
            if row:
                return Bottle(**dict(row))
            return None

    def get_by_wine_and_external_id(self, wine_id: int, external_bottle_id: str) -> Bottle | None:
        """
        Get bottle by external bottle ID.

        Args:
            wine_id: Wine ID
            external_bottle_id: External bottle ID from source system

        Returns:
            Bottle agents or None if not found
        """
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM bottles WHERE wine_id = ? AND external_bottle_id = ?",
                (wine_id, external_bottle_id,)
            )

            row = cursor.fetchone()
            if row:
                return Bottle(**dict(row))
            return None

    def get_by_wine(self, wine_id: int, status: str | None = None) -> list[Bottle]:
        """
        Get all bottles for a wine.

        Args:
            wine_id: Wine ID
            status: Optional status filter (in_cellar, consumed, etc.)

        Returns:
            List of Bottle models
        """
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()

            query = "SELECT * FROM bottles WHERE wine_id = ?"
            params = [wine_id]

            if status:
                query += " AND status = ?"
                params.append(status)

            query += " ORDER BY location, bin"

            cursor.execute(query, params)
            return [Bottle(**dict(row)) for row in cursor.fetchall()]

    def get_owned_quantity(self, wine_id: int) -> int:
        """
        Get total quantity of owned bottles for a wine (in cellar).

        Args:
            wine_id: Wine ID

        Returns:
            Total number of bottles owned (in_cellar status)
        """
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT SUM(quantity) as total FROM bottles WHERE wine_id = ? AND status = 'in_cellar'",
                (wine_id,)
            )
            row = cursor.fetchone()
            return row['total'] if row and row['total'] else 0

    def get_inventory(
        self,
        location: str | None = None,
        wine_type: str | None = None,
        country: str | None = None,
        producer: str | None = None,
        min_vintage: int | None = None,
        max_vintage: int | None = None,
        rating_filter: str | None = None,
        search: str | None = None,
    ) -> list[dict]:
        """Get current inventory with wine details, filtered at the SQL level.

        Args:
            location: Filter by bottle storage location.
            wine_type: Filter by wine type (e.g. ``"Red"``, ``"White"``).
            country: Filter by country of origin.
            producer: Filter by exact producer name.
            min_vintage: Minimum vintage year (inclusive).
            max_vintage: Maximum vintage year (inclusive).
            rating_filter: One of ``"rated"``, ``"unrated"``, ``"90+"``,
                ``"80+"``, ``"70+"`` or ``None`` for all.
            search: Free-text search across wine name, producer, and varietal.

        Returns:
            List of dicts with combined bottle and wine info.
        """
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()

            query = """
                SELECT 
                    b.*,
                    w.wine_name, w.wine_type, w.vintage, w.varietal, w.drink_index,
                    w.drink_from_year, w.drink_to_year, w.drink_window_source, w.description,
                    w.q_purchased, w.q_consumed, w.q_quantity,
                    w.producer_id, w.appellation, w.vineyard,
                    p.name as producer_name, p.description as producer_description,
                    r.country, 
                    COALESCE(r.primary_name || COALESCE(' - ' || r.secondary_name, ''), '') as region_name,
                    t.personal_rating, t.community_rating, t.like_votes, t.like_percentage,
                    t.last_tasted_date, t.do_like
                FROM bottles b
                JOIN wines w ON b.wine_id = w.id
                LEFT JOIN producers p ON w.producer_id = p.id
                LEFT JOIN regions r ON w.region_id = r.id
                LEFT JOIN tastings t ON w.id = t.wine_id
                WHERE b.status = 'in_cellar'
            """
            params: list = []

            if location:
                query += " AND b.location = ?"
                params.append(location)

            if wine_type:
                query += " AND w.wine_type = ?"
                params.append(wine_type)

            if country:
                query += " AND r.country = ?"
                params.append(country)

            if producer:
                query += " AND p.name = ?"
                params.append(producer)

            if min_vintage is not None:
                query += " AND w.vintage >= ?"
                params.append(min_vintage)

            if max_vintage is not None:
                query += " AND w.vintage <= ?"
                params.append(max_vintage)

            if rating_filter:
                rf = rating_filter.lower()
                if rf == "rated":
                    query += " AND t.personal_rating IS NOT NULL"
                elif rf == "unrated":
                    query += " AND t.personal_rating IS NULL"
                elif rf.endswith("+"):
                    try:
                        threshold = int(rf.rstrip("+"))
                        query += " AND t.personal_rating >= ?"
                        params.append(threshold)
                    except ValueError:
                        logger.warning(f"Invalid rating_filter value: {rating_filter}")

            if search:
                query += (
                    " AND (LOWER(w.wine_name) LIKE '%' || LOWER(?) || '%'"
                    " OR LOWER(p.name) LIKE '%' || LOWER(?) || '%'"
                    " OR LOWER(w.varietal) LIKE '%' || LOWER(?) || '%')"
                )
                params.extend([search, search, search])

            query += " ORDER BY p.name, w.vintage DESC, b.location"

            cursor.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]

    def get_inventory_filter_options(self) -> dict:
        """Return distinct filter values for the in-cellar inventory using lightweight queries.

        Returns:
            Dict with keys ``wine_types``, ``countries``, ``locations``,
            ``producers``, ``min_vintage``, ``max_vintage``.
        """
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()

            cursor.execute("""
                SELECT DISTINCT w.wine_type
                FROM wines w
                JOIN bottles b ON w.id = b.wine_id
                WHERE b.status = 'in_cellar' AND w.wine_type IS NOT NULL
                ORDER BY w.wine_type
            """)
            wine_types = [row[0] for row in cursor.fetchall()]

            cursor.execute("""
                SELECT DISTINCT r.country
                FROM regions r
                JOIN wines w ON w.region_id = r.id
                JOIN bottles b ON w.id = b.wine_id
                WHERE b.status = 'in_cellar' AND r.country IS NOT NULL
                ORDER BY r.country
            """)
            countries = [row[0] for row in cursor.fetchall()]

            cursor.execute("""
                SELECT DISTINCT b.location
                FROM bottles b
                WHERE b.status = 'in_cellar' AND b.location IS NOT NULL
                ORDER BY b.location
            """)
            locations = [row[0] for row in cursor.fetchall()]

            cursor.execute("""
                SELECT DISTINCT p.name
                FROM producers p
                JOIN wines w ON w.producer_id = p.id
                JOIN bottles b ON w.id = b.wine_id
                WHERE b.status = 'in_cellar' AND p.name IS NOT NULL
                ORDER BY p.name
            """)
            producers = [row[0] for row in cursor.fetchall()]

            cursor.execute("""
                SELECT MIN(w.vintage) as min_v, MAX(w.vintage) as max_v
                FROM wines w
                JOIN bottles b ON w.id = b.wine_id
                WHERE b.status = 'in_cellar' AND w.vintage IS NOT NULL
            """)
            row = cursor.fetchone()
            min_vintage = row["min_v"] or 2000
            max_vintage = row["max_v"] or 2025

            return {
                "wine_types": wine_types,
                "countries": countries,
                "locations": locations,
                "producers": producers,
                "min_vintage": min_vintage,
                "max_vintage": max_vintage,
            }

    def create(self, bottle: Bottle) -> int:
        """
        Create new bottle record.

        Args:
            bottle: Bottle agents

        Returns:
            ID of created bottle
        """
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()

            cursor.execute("""
                INSERT INTO bottles (
                    wine_id, source, external_bottle_id, quantity, status,
                    location, bin, purchase_date, purchase_price, valuation_price, currency,
                    store_name, consumed_date, bottle_note,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                bottle.wine_id, bottle.source, bottle.external_bottle_id,
                bottle.quantity, bottle.status, bottle.location, bottle.bin,
                bottle.purchase_date, bottle.purchase_price, bottle.valuation_price, bottle.currency,
                bottle.store_name, bottle.consumed_date, bottle.bottle_note,
                bottle.created_at or datetime.now(), bottle.updated_at or datetime.now()
            ))

            conn.commit()
            bottle_id = cursor.lastrowid
            logger.debug(f"Created bottle for wine_id={bottle.wine_id} (ID: {bottle_id})")
            return bottle_id

    def update(self, bottle: Bottle) -> bool:
        """
        Update existing bottle record.

        Args:
            bottle: Bottle agents with updated cellar-data

        Returns:
            True if successful
        """
        if not bottle.id:
            raise ValueError("Bottle ID is required for update")

        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()

            update_query, params = build_update_query(
                "bottles", bottle, "id", exclude_fields=["wine_name", "producer_name", "region_name", "vintage"]
            )
            cursor.execute(update_query, params)

            conn.commit()
            logger.debug(f"Updated bottle ID: {bottle.id}")
            return True

    def delete_missing_cellartracker_bottles(self, inventory_barcodes: set[str]) -> int:
        """Remove active CellarTracker bottles absent from a validated snapshot.

        Args:
            inventory_barcodes: Nonempty set of validated current bottle barcodes.

        Returns:
            Number of removed bottles. Historical bottles and other sources remain.

        Raises:
            ValueError: The snapshot is empty and cannot authorize removal.
        """
        if not inventory_barcodes:
            raise ValueError("An empty inventory cannot authorize CellarTracker bottle removal")

        with get_db_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT id, external_bottle_id FROM bottles WHERE source = 'cellar_tracker' AND status = 'in_cellar'"
            ).fetchall()
            missing_ids = [(row["id"],) for row in rows if row["external_bottle_id"] not in inventory_barcodes]
            cursor = conn.executemany(
                "DELETE FROM bottles WHERE id = ? AND source = 'cellar_tracker' AND status = 'in_cellar'",
                missing_ids,
            )
            conn.commit()
            return cursor.rowcount

    def mark_consumed(self, bottle_id: int, consumed_date: date | None = None) -> bool:
        """
        Mark bottle as consumed.

        Args:
            bottle_id: Bottle ID
            consumed_date: Date consumed (defaults to today)

        Returns:
            True if successful
        """
        consumed_date = consumed_date or date.today()

        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE bottles
                SET status = 'consumed', consumed_date = ?, updated_at = ?
                WHERE id = ?
            """, (consumed_date, datetime.now(), bottle_id))

            conn.commit()
            logger.debug(f"Marked bottle {bottle_id} as consumed on {consumed_date}")
            return True

    def get_total_bottles(self, status: str = "in_cellar") -> int:
        """
        Get total number of bottles by status.

        Args:
            status: Bottle status

        Returns:
            Total bottle count
        """
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT SUM(quantity) as total
                FROM bottles
                WHERE status = ?
            """, (status,))

            result = cursor.fetchone()
            return result['total'] or 0
