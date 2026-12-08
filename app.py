import hmac
import os
from pathlib import Path

from flask import Flask, abort, redirect, render_template, request, session, url_for
from dotenv import load_dotenv

from database import get_ticket_counts, initialize_database, save_complaint, search_ticket
from ml_model import get_model_report, predict_category


load_dotenv(Path(__file__).with_name(".env"))

app = Flask(__name__)
app.secret_key = os.environ.get("CAMPUS_HELPDESK_SECRET_KEY")
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
MAX_COMPLAINT_LENGTH = 2000

initialize_database()


def _admin_enabled():
    return bool(app.secret_key and os.environ.get("CAMPUS_HELPDESK_ADMIN_PASSWORD"))


def _is_admin():
    return session.get("admin_authenticated") is True


@app.get("/")
def index():
    ticket_id = request.args.get("ticket_id", "").strip()
    ticket = None
    lookup_error = None
    if ticket_id:
        try:
            ticket = search_ticket(ticket_id)
        except ValueError as error:
            lookup_error = str(error)
        else:
            if ticket is None:
                lookup_error = "No ticket was found with that ID."

    return render_template(
        "index.html",
        ticket=ticket,
        lookup_error=lookup_error,
        ticket_id=ticket_id,
        max_complaint_length=MAX_COMPLAINT_LENGTH,
    )


@app.post("/submit")
def submit_complaint():
    complaint = request.form.get("complaint", "").strip()
    if not complaint:
        return render_template(
            "index.html",
            error="Please describe your issue before submitting.",
            max_complaint_length=MAX_COMPLAINT_LENGTH,
        ), 400
    if len(complaint) > MAX_COMPLAINT_LENGTH:
        return render_template(
            "index.html",
            error=f"Please keep your description under {MAX_COMPLAINT_LENGTH} characters.",
            max_complaint_length=MAX_COMPLAINT_LENGTH,
        ), 400

    category = predict_category(complaint)
    ticket_id = save_complaint(complaint, category)
    return redirect(url_for("ticket_detail", ticket_id=ticket_id), code=303)


@app.get("/tickets/<ticket_id>")
def ticket_detail(ticket_id):
    try:
        ticket = search_ticket(ticket_id)
    except ValueError:
        abort(404)
    if ticket is None:
        abort(404)
    return render_template("ticket.html", ticket=ticket)


@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if not _admin_enabled():
        abort(404)
    if request.method == "POST":
        expected_password = os.environ["CAMPUS_HELPDESK_ADMIN_PASSWORD"]
        submitted_password = request.form.get("password", "")
        if not hmac.compare_digest(
            submitted_password.encode("utf-8"),
            expected_password.encode("utf-8"),
        ):
            return render_template("admin_login.html", error="Invalid password."), 401
        session.clear()
        session["admin_authenticated"] = True
        return redirect(url_for("admin_dashboard"))
    return render_template("admin_login.html")


@app.get("/admin")
def admin_dashboard():
    if not _admin_enabled():
        abort(404)
    if not _is_admin():
        return redirect(url_for("admin_login"))
    return render_template(
        "admin.html",
        report=get_model_report(),
        ticket_counts=get_ticket_counts(),
    )


@app.post("/admin/logout")
def admin_logout():
    if not _admin_enabled():
        abort(404)
    if not _is_admin():
        return redirect(url_for("admin_login"))
    session.clear()
    return redirect(url_for("admin_login"))


if __name__ == "__main__":
    app.run(debug=False)
