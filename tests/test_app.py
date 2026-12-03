import tempfile
import unittest
from pathlib import Path

import app as helpdesk_app
import database
from ml_model import predict_category


class CampusHelpDeskTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = database.DB_PATH
        database.DB_PATH = Path(self.temp_dir.name) / "test-complaints.db"
        database.initialize_database()
        self.client = helpdesk_app.app.test_client()

    def tearDown(self):
        database.DB_PATH = self.database_path
        self.temp_dir.cleanup()

    def test_submit_predicts_saves_and_displays_ticket(self):
        response = self.client.post(
            "/submit",
            data={"complaint": "The campus WiFi is not working."},
        )

        self.assertEqual(response.status_code, 303)
        ticket_id = response.headers["Location"].rsplit("/", 1)[-1]
        ticket = database.search_ticket(ticket_id)
        self.assertEqual(ticket[1], "The campus WiFi is not working.")
        self.assertEqual(ticket[2], "Technical")
        self.assertEqual(ticket[3], "Pending")

        detail = self.client.get(response.headers["Location"])
        self.assertEqual(detail.status_code, 200)
        self.assertIn(ticket_id.encode(), detail.data)

    def test_submit_rejects_empty_complaint(self):
        response = self.client.post("/submit", data={"complaint": "  "})
        self.assertEqual(response.status_code, 400)
        self.assertIn(b"Please describe your issue", response.data)

    def test_track_ticket_by_id(self):
        ticket_id = database.save_complaint("Water fountain is broken.", "Infrastructure")
        response = self.client.get("/", query_string={"ticket_id": ticket_id})
        self.assertEqual(response.status_code, 200)
        self.assertIn(ticket_id.encode(), response.data)
        self.assertIn(b"Infrastructure", response.data)

    def test_model_predicts_from_project_dataset(self):
        self.assertEqual(
            predict_category("The campus WiFi connection is not working."),
            "Technical",
        )


if __name__ == "__main__":
    unittest.main()
