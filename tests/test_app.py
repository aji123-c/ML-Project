import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app as helpdesk_app
import database
from ml_model import get_model_report, predict_category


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

    def test_home_page_links_to_admin(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b'href="/admin"', response.data)

    def test_model_predicts_from_project_dataset(self):
        self.assertEqual(
            predict_category("The campus WiFi connection is not working."),
            "Technical",
        )

    def test_model_report_compares_models_and_includes_category_scores(self):
        report = get_model_report()

        self.assertTrue(report["evaluation_available"])
        self.assertGreater(report["dataset_size"], 0)
        self.assertIn(report["selected_model"], {
            "TF-IDF + Naive Bayes",
            "TF-IDF word n-grams + Logistic Regression",
        })
        self.assertEqual(
            set(report["class_counts"]),
            {score["category"] for score in report["selected_metrics"]["per_class"]},
        )

    def test_admin_requires_login_and_shows_aggregate_dashboard(self):
        previous_secret = helpdesk_app.app.secret_key
        complaint = "Private complaint text should not appear in the dashboard."
        with patch.dict(os.environ, {
            "CAMPUS_HELPDESK_ADMIN_PASSWORD": "test-password",
            "CAMPUS_HELPDESK_SECRET_KEY": "test-secret",
        }):
            helpdesk_app.app.secret_key = "test-secret"
            try:
                database.save_complaint(complaint, "Technical")
                response = self.client.get("/admin")
                self.assertEqual(response.status_code, 302)
                self.assertIn("/admin/login", response.headers["Location"])
                rejected = self.client.post(
                    "/admin/login",
                    data={"password": "wrong-password"},
                )
                self.assertEqual(rejected.status_code, 401)

                login = self.client.post(
                    "/admin/login",
                    data={"password": "test-password"},
                )
                self.assertEqual(login.status_code, 302)
                dashboard = self.client.get("/admin")
                self.assertEqual(dashboard.status_code, 200)
                self.assertIn(b"Confusion matrix", dashboard.data)
                self.assertIn(b"Technical", dashboard.data)
                self.assertNotIn(complaint.encode(), dashboard.data)
            finally:
                helpdesk_app.app.secret_key = previous_secret

    def test_admin_is_unavailable_without_password_configuration(self):
        previous_secret = helpdesk_app.app.secret_key
        with patch.dict(os.environ, {
            "CAMPUS_HELPDESK_ADMIN_PASSWORD": "",
            "CAMPUS_HELPDESK_SECRET_KEY": "",
        }):
            helpdesk_app.app.secret_key = None
            try:
                self.assertEqual(self.client.get("/admin").status_code, 404)
                self.assertEqual(self.client.get("/admin/login").status_code, 404)
            finally:
                helpdesk_app.app.secret_key = previous_secret


if __name__ == "__main__":
    unittest.main()
