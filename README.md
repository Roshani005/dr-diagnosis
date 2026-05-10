# Dr. Diagnosis
**Prevention is Better than Cure**

A full-stack Flask + SQLite healthcare project with a modern UI and ML-based screening modules for early risk assessment:

- Diabetes Prediction
- Heart Disease Prediction
- Alzheimer Detection
- Depression Check

## Run locally

From the project folder:

```bash
python -m pip install -r requirements.txt
python app.py
```

Then open `http://127.0.0.1:5000`.

## Notes

- Uses Flask sessions for login.
- Stores users in `dr_diagnosis.db` (SQLite) created automatically on first run.
- Models are trained locally and saved in the `models/` folder.
- Results are for awareness only — always consult a qualified medical professional for proper diagnosis.

