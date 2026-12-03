from flask import Flask, abort, redirect, render_template, request, url_for

from database import initialize_database, save_complaint, search_ticket
from ml_model import predict_category


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
MAX_COMPLAINT_LENGTH = 2000

initialize_database()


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


if __name__ == "__main__":
    app.run(debug=False)
