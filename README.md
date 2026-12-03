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

## Run tests

```powershell
python -m unittest discover -s tests -v
```
