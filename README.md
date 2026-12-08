# Campus Help Desk

A campus complaint app that classifies requests with a TF-IDF/Naive Bayes model,
saves them to SQLite, and lets users submit and track tickets in a browser.

## Run locally

1. Install Python 3.10 or newer.
2. Install the dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Start the web app from this folder:

   ```powershell
   python app.py
   ```

4. Open <http://127.0.0.1:5000>.

The model is trained from `campus_complaints.csv` when the first request is
classified. Tickets are stored in `complaints.db` alongside the application.
Set `CAMPUS_HELPDESK_DB` to use a different SQLite file.

The original command-line submission flow remains available with
`python main.py`.

## Admin model dashboard

The admin dashboard at <http://127.0.0.1:5000/admin> compares the existing
TF-IDF/Naive Bayes classifier with a TF-IDF word n-gram/Logistic Regression
candidate using stratified cross-validation. The model with the higher
cross-validated macro F1 is used for predictions (ties keep Naive Bayes).
The same folds select the winner and produce the displayed scores, so treat
them as development estimates rather than an unbiased benchmark or guarantee
of real-world accuracy. The dashboard also shows class balance,
per-category scores, a confusion matrix, and aggregate ticket counts; it does
not display complaint text.

The app reads these settings from a `.env` file in the project folder. Replace
the example values with your own:

```text
CAMPUS_HELPDESK_ADMIN_PASSWORD=choose-a-strong-password
CAMPUS_HELPDESK_SECRET_KEY=replace-with-a-long-random-secret
```

Restart `python app.py` after editing `.env`. Keep the same secret key between
restarts so the login session remains valid. The `.env` file is ignored by Git.
Admin routes are unavailable if either setting is missing. This
environment-configured login is intended for local/demo use, not as production
authentication. Use the **Admin** link in the home-page header to sign in.

## Run tests

```powershell
python -m unittest discover -s tests -v
```
