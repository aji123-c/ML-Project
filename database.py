
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path


_DEFAULT_DB_PATH = Path(__file__).resolve().with_name("complaints.db")
DB_PATH = Path(os.environ.get("CAMPUS_HELPDESK_DB", _DEFAULT_DB_PATH))
ALLOWED_STATUSES = {"Pending", "In Progress", "Resolved"}


def _ticket_number(ticket_id):
    match = re.fullmatch(r"TKT(\d+)", ticket_id.strip(), re.IGNORECASE)
    if not match:
        raise ValueError("Ticket ID must be in the format TKT001.")
    return int(match.group(1))


def initialize_database():
    with closing(sqlite3.connect(DB_PATH)) as connection, connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS tickets (
                ticket_id INTEGER PRIMARY KEY AUTOINCREMENT,
                complaint_description TEXT NOT NULL,
                category TEXT NOT NULL,
                status TEXT DEFAULT 'Pending',
                date_created TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)


def save_complaint(complaint, category):
    if not complaint or not complaint.strip():
        raise ValueError("Complaint description cannot be empty.")
    if not category or not category.strip():
        raise ValueError("Category cannot be empty.")

    with closing(sqlite3.connect(DB_PATH)) as connection, connection:
        cursor = connection.execute("""
            INSERT INTO tickets (complaint_description, category)
            VALUES (?, ?)
        """, (complaint.strip(), category.strip()))
        return f"TKT{cursor.lastrowid:03d}"


def search_ticket(ticket_id):
    number = _ticket_number(ticket_id)
    with closing(sqlite3.connect(DB_PATH)) as connection:
        return connection.execute(
            "SELECT * FROM tickets WHERE ticket_id = ?",
            (number,)
        ).fetchone()


def update_ticket(ticket_id, new_status):
    if new_status not in ALLOWED_STATUSES:
        raise ValueError("Status must be Pending, In Progress, or Resolved.")

    number = _ticket_number(ticket_id)
    with closing(sqlite3.connect(DB_PATH)) as connection, connection:
        cursor = connection.execute("""
            UPDATE tickets
            SET status = ?
            WHERE ticket_id = ?
        """, (new_status, number))
        return cursor.rowcount > 0


def get_ticket_counts():
    with closing(sqlite3.connect(DB_PATH)) as connection:
        return connection.execute("""
            SELECT category, status, COUNT(*)
            FROM tickets
            GROUP BY category, status
            ORDER BY category, status
        """).fetchall()

