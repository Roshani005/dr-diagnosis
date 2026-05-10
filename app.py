from __future__ import annotations

import os
import pickle
import sqlite3
from functools import wraps
from typing import Any, Dict, List, Optional, Tuple

from flask import Flask, flash, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression


app = Flask(__name__)
app.secret_key = os.environ.get("DR_DIAGNOSIS_SECRET_KEY", "dev-secret-key-change-me")

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DB_PATH = os.path.join(BASE_DIR, "dr_diagnosis.db")
MODELS_DIR = os.path.join(BASE_DIR, "models")
DIABETES_MODEL_PATH = os.path.join(MODELS_DIR, "diabetes_model.pkl")
HEART_MODEL_PATH = os.path.join(MODELS_DIR, "heart_model.pkl")
DEPRESSION_MODEL_PATH = os.path.join(MODELS_DIR, "depression_model.joblib")


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


def ensure_models() -> None:
    """
    Create small ML models (trained locally).

    Important:
    - These models are trained on generated sample data for academic/project purposes.
    - They are NOT medical-grade models.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)

    if not os.path.exists(DIABETES_MODEL_PATH):
        # Diabetes model features (expanded, project-friendly):
        # age, gender(0/1), bmi, glucose, bp, insulin, activity(0..3),
        # smoking(0/1), family_history(0/1), frequent_urination(0/1), excessive_thirst(0/1)
        #
        # Trained on generated samples for academic/project purposes.
        rng = np.random.default_rng(42)
        n = 3000
        age = rng.integers(18, 80, size=n)
        gender = rng.integers(0, 2, size=n)
        bmi = rng.normal(26, 5.5, size=n).clip(14, 55)
        glucose = rng.normal(115, 35, size=n).clip(60, 350)
        bp = rng.normal(122, 18, size=n).clip(70, 220)
        insulin = rng.normal(90, 55, size=n).clip(0, 350)
        activity = rng.integers(0, 4, size=n)  # 0 sedentary .. 3 active
        smoking = rng.integers(0, 2, size=n)
        family = rng.integers(0, 2, size=n)
        urination = rng.integers(0, 2, size=n)
        thirst = rng.integers(0, 2, size=n)

        # Construct a risk signal that is realistic for an academic model:
        # high glucose, high BMI, positive symptoms, family history, smoking, low activity
        z = (
            0.03 * (age - 40)
            + 0.06 * (bmi - 25)
            + 0.04 * (glucose - 110)
            + 0.01 * (bp - 120)
            + 0.006 * (insulin - 80)
            + 0.45 * family
            + 0.35 * smoking
            + 0.55 * urination
            + 0.55 * thirst
            - 0.25 * activity
            + rng.normal(0, 0.9, size=n)
        )
        y = (z > 2.2).astype(int)
        X = np.column_stack([age, gender, bmi, glucose, bp, insulin, activity, smoking, family, urination, thirst])
        model = LogisticRegression(max_iter=2500)
        model.fit(X, y)
        with open(DIABETES_MODEL_PATH, "wb") as f:
            pickle.dump(model, f)

    if not os.path.exists(HEART_MODEL_PATH):
        # Heart model features (expanded, project-friendly):
        # age, gender(0/1), chest_pain(0..3), cholesterol(0..2), resting_bp, heart_rate,
        # smoking(0/1), exercise(0..3), family_history(0/1), diabetes_history(0/1), stress(0..2)
        #
        # Trained on generated samples for academic/project purposes.
        rng = np.random.default_rng(1337)
        n = 3600
        age = rng.integers(20, 86, size=n)
        gender = rng.integers(0, 2, size=n)
        chest_pain = rng.integers(0, 4, size=n)  # 0 typical .. 3 asymptomatic
        chol = rng.integers(0, 3, size=n)  # 0 low 1 normal 2 high
        rbp = rng.normal(128, 18, size=n).clip(80, 220)
        hr = rng.integers(45, 185, size=n)
        smoking = rng.integers(0, 2, size=n)
        exercise = rng.integers(0, 4, size=n)  # 0 none .. 3 frequent
        family = rng.integers(0, 2, size=n)
        diabetes_hx = rng.integers(0, 2, size=n)
        stress = rng.integers(0, 3, size=n)  # 0 low 1 moderate 2 high

        z = (
            0.03 * (age - 45)
            + 0.55 * (chol == 2)
            + 0.015 * (rbp - 125)
            + 0.01 * (hr - 85)
            + 0.35 * smoking
            + 0.40 * family
            + 0.25 * diabetes_hx
            + 0.20 * stress
            + 0.30 * (chest_pain >= 2)
            - 0.18 * exercise
            + rng.normal(0, 0.95, size=n)
        )
        y = (z > 2.35).astype(int)
        X = np.column_stack([age, gender, chest_pain, chol, rbp, hr, smoking, exercise, family, diabetes_hx, stress])
        model = LogisticRegression(max_iter=2500)
        model.fit(X, y)
        with open(HEART_MODEL_PATH, "wb") as f:
            pickle.dump(model, f)

    if not os.path.exists(DEPRESSION_MODEL_PATH):
        # Use quiz score (0..10) as the single feature.
        # Label follows your rule: High risk if score >= 6
        scores = np.arange(0, 11, dtype=float)
        X = scores.reshape(-1, 1)
        y = (scores >= 6).astype(int)
        model = LogisticRegression(max_iter=2000)
        model.fit(X, y)
        joblib.dump(model, DEPRESSION_MODEL_PATH)


def load_model(path: str):
    if path.endswith(".pkl"):
        with open(path, "rb") as f:
            return pickle.load(f)
    return joblib.load(path)


def login_required(view_func):
    @wraps(view_func)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)

    return wrapper


def current_user() -> Optional[Dict[str, Any]]:
    user_id = session.get("user_id")
    if not user_id:
        return None
    with get_db() as conn:
        row = conn.execute("SELECT id, name, email FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(row) if row else None


@app.context_processor
def inject_globals():
    return {"current_user": current_user(), "tagline": "Prevention is Better than Cure"}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not name or not email or not password:
            flash("Please fill in all fields.", "error")
            return render_template("signup.html")

        if len(password) < 6:
            flash("Password should be at least 6 characters.", "error")
            return render_template("signup.html")

        password_hash = generate_password_hash(password)
        try:
            with get_db() as conn:
                cur = conn.execute(
                    "INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)",
                    (name, email, password_hash),
                )
                conn.commit()
                user_id = cur.lastrowid
        except sqlite3.IntegrityError:
            flash("That email is already registered. Please log in.", "error")
            return redirect(url_for("login"))

        session["user_id"] = int(user_id)
        session["user_name"] = name
        flash("Account created successfully!", "success")
        return redirect(url_for("dashboard"))

    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not email or not password:
            flash("Please enter your email and password.", "error")
            return render_template("login.html")

        with get_db() as conn:
            row = conn.execute(
                "SELECT id, name, email, password_hash FROM users WHERE email = ?",
                (email,),
            ).fetchone()

        if not row or not check_password_hash(row["password_hash"], password):
            flash("Invalid email or password.", "error")
            return render_template("login.html")

        session["user_id"] = int(row["id"])
        session["user_name"] = row["name"]
        flash("Welcome back!", "success")
        return redirect(url_for("dashboard"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("index"))


@app.route("/dashboard")
@login_required
def dashboard():
    name = session.get("user_name") or (current_user() or {}).get("name") or "User"
    return render_template("dashboard.html", name=name)


def render_result(
    title: str,
    risk: str,
    details: str,
    hint: str = "",
    probability: Optional[float] = None,
    indicators: Optional[List[Tuple[str, str]]] = None,
    recommendations: Optional[List[str]] = None,
    measures: Optional[List[str]] = None,
    disclaimer: Optional[str] = None,
    observations: Optional[List[str]] = None,
):
    risk_lower = risk.lower()
    if risk_lower.startswith("high"):
        risk_key = "high"
    elif risk_lower.startswith("mild"):
        risk_key = "mild"
    elif risk_lower.startswith("moderate"):
        risk_key = "moderate"
    else:
        risk_key = "low"

    return render_template(
        "result.html",
        title=title,
        risk=risk,
        risk_key=risk_key,
        details=details,
        hint=hint,
        probability=probability,
        indicators=indicators or [],
        observations=observations or [],
        recommendations=recommendations or [],
        measures=measures or [],
        disclaimer=disclaimer or "This screening result is for awareness only and is not a medical diagnosis.",
    )


@app.route("/depression")
@login_required
def depression():
    # Mental wellness awareness assessment page.
    return render_template("depression.html", questions=DEPRESSION_QUESTIONS)


@app.route("/predict_depression", methods=["POST"])
@login_required
def predict_depression():
    # Collect answers, sum points, and generate a risk level for awareness.
    score = 0
    answered = 0
    for idx, q in enumerate(DEPRESSION_QUESTIONS):
        key = f"q{idx}"
        choice = request.form.get(key)
        if not choice:
            continue
        answered += 1
        for opt_key, _label, points in q["options"]:
            if choice == opt_key:
                score += int(points)
                break

    if answered < len(DEPRESSION_QUESTIONS):
        flash("Please answer all questions to get an accurate result.", "error")
        return render_template("depression.html", questions=DEPRESSION_QUESTIONS)

    max_score = len(DEPRESSION_QUESTIONS) * 3
    ratio = score / max_score if max_score else 0.0

    if ratio < 0.25:
        risk = "Low Risk"
    elif ratio < 0.45:
        risk = "Mild Risk"
    elif ratio < 0.65:
        risk = "Moderate Risk"
    else:
        risk = "High Risk"

    details = f"Assessment score: {score} / {max_score}."

    observations: List[str] = []
    if ratio >= 0.65:
        observations.append("Stronger emotional stress and fatigue indicators were reported across multiple areas.")
    elif ratio >= 0.45:
        observations.append("Moderate stress/mood indicators were observed in daily routine and concentration.")
    elif ratio >= 0.25:
        observations.append("Mild wellness indicators were observed; small lifestyle improvements may help.")
    else:
        observations.append("No significant wellness risk indicators were reported in this assessment.")

    return render_result(
        "Mental Wellness Check",
        risk,
        details,
        hint="If you feel distressed or symptoms persist, consider speaking with a qualified mental health professional.",
        probability=ratio,
        indicators=[("Assessment score", f"{score}/{max_score}")],
        observations=observations,
        recommendations=[
            "Maintain a consistent sleep schedule and daily routine.",
            "Include regular physical activity and short relaxation breaks.",
            "Reach out to a trusted friend/family member for support.",
        ],
        measures=[
            "Limit caffeine late in the day and reduce screen time before bed.",
            "Practice breathing exercises or mindfulness for 5–10 minutes.",
            "If symptoms affect work/studies, consider professional guidance early.",
        ],
        disclaimer="This assessment supports awareness only and does not replace professional mental health evaluation.",
    )


@app.route("/diabetes", methods=["GET", "POST"])
@login_required
def diabetes():
    if request.method == "POST":
        try:
            age = int(request.form.get("age", "0"))
            gender = request.form.get("gender", "")
            bmi = float(request.form.get("bmi", "0"))
            glucose = float(request.form.get("glucose", "0"))
            bp = float(request.form.get("bp", "0"))
            insulin = float(request.form.get("insulin", "0"))
            activity = request.form.get("activity", "")
            smoking = request.form.get("smoking", "")
            family = request.form.get("family_history", "")
            urination = request.form.get("frequent_urination", "")
            thirst = request.form.get("excessive_thirst", "")
        except ValueError:
            flash("Please enter valid values in all fields.", "error")
            return render_template("diabetes.html")

        # Basic server-side range validation (keeps UX clean and realistic)
        if not (1 <= age <= 120):
            flash("Age should be between 1 and 120.", "error")
            return render_template("diabetes.html")
        if not (10 <= bmi <= 60):
            flash("BMI should be between 10 and 60.", "error")
            return render_template("diabetes.html")
        if not (50 <= glucose <= 400):
            flash("Glucose level should be between 50 and 400.", "error")
            return render_template("diabetes.html")
        if not (40 <= bp <= 220):
            flash("Blood pressure should be between 40 and 220.", "error")
            return render_template("diabetes.html")
        if not (0 <= insulin <= 350):
            flash("Insulin level should be between 0 and 350.", "error")
            return render_template("diabetes.html")

        gender_map = {"Male": 1, "Female": 0, "Other": 0}
        activity_map = {"Sedentary": 0, "Light": 1, "Moderate": 2, "Active": 3}
        yn_map = {"Yes": 1, "No": 0}

        if gender not in gender_map or activity not in activity_map:
            flash("Please select valid options for gender and activity.", "error")
            return render_template("diabetes.html")
        if smoking not in yn_map or family not in yn_map or urination not in yn_map or thirst not in yn_map:
            flash("Please select valid options for the Yes/No fields.", "error")
            return render_template("diabetes.html")

        g = gender_map[gender]
        a = activity_map[activity]
        s = yn_map[smoking]
        fh = yn_map[family]
        fu = yn_map[urination]
        et = yn_map[thirst]

        # ML prediction (trained locally and stored via pickle)
        model = load_model(DIABETES_MODEL_PATH)
        X = np.array([[age, g, bmi, glucose, bp, insulin, a, s, fh, fu, et]], dtype=float)
        proba_high = float(model.predict_proba(X)[0, 1])
        if proba_high >= 0.7:
            risk = "High Risk"
        elif proba_high >= 0.4:
            risk = "Moderate Risk"
        else:
            risk = "Low Risk"

        details = "Based on the entered health indicators, the prediction model estimated the risk level shown below."
        return render_result(
            "Diabetes Risk Assessment",
            risk,
            details,
            hint="For accurate diagnosis and treatment, please consult a qualified medical professional.",
            probability=proba_high,
            indicators=[
                ("Age", str(age)),
                ("Gender", gender),
                ("BMI", f"{bmi:.1f}"),
                ("Glucose", f"{glucose:.0f}"),
                ("Blood Pressure", f"{bp:.0f}"),
                ("Insulin", f"{insulin:.0f}"),
                ("Physical activity", activity),
                ("Smoking", smoking),
                ("Family history", family),
            ],
            recommendations=[
                "Follow a balanced diet with controlled sugar and refined carbohydrates.",
                "Maintain a healthy weight and stay physically active.",
                "Monitor blood glucose as advised and schedule regular checkups.",
            ],
            measures=[
                "Aim for at least 150 minutes of moderate exercise per week.",
                "Reduce sugary drinks and increase fiber intake (fruits/vegetables/whole grains).",
                "If you smoke, consider cessation support.",
            ],
        )

    return render_template("diabetes.html")


@app.route("/heart", methods=["GET", "POST"])
@login_required
def heart():
    if request.method == "POST":
        try:
            age = int(request.form.get("age", "0"))
            resting_bp = float(request.form.get("resting_bp_value", "0"))
            hr = int(request.form.get("hr", "0"))
            cholesterol = request.form.get("cholesterol", "")
            gender = request.form.get("gender", "")
            chest_pain = request.form.get("chest_pain", "")
            smoking = request.form.get("smoking", "")
            exercise = request.form.get("exercise", "")
            family = request.form.get("family_history", "")
            diabetes_hx = request.form.get("diabetes_history", "")
            stress = request.form.get("stress", "")
        except ValueError:
            flash("Please enter valid values in all fields.", "error")
            return render_template("heart.html")

        if not (1 <= age <= 120):
            flash("Age should be between 1 and 120.", "error")
            return render_template("heart.html")
        if not (80 <= resting_bp <= 220):
            flash("Resting blood pressure should be between 80 and 220.", "error")
            return render_template("heart.html")
        if not (30 <= hr <= 220):
            flash("Heart rate should be between 30 and 220.", "error")
            return render_template("heart.html")

        gender_map = {"Male": 1, "Female": 0, "Other": 0}
        chol_map = {"Low": 0, "Normal": 1, "High": 2}
        chest_map = {"Typical": 0, "Atypical": 1, "Non-anginal": 2, "Asymptomatic": 3}
        yn_map = {"Yes": 1, "No": 0}
        exercise_map = {"None": 0, "Light": 1, "Moderate": 2, "Frequent": 3}
        stress_map = {"Low": 0, "Moderate": 1, "High": 2}

        if gender not in gender_map:
            flash("Please select a valid gender.", "error")
            return render_template("heart.html")
        if cholesterol not in chol_map or chest_pain not in chest_map:
            flash("Please select valid options for chest pain type and cholesterol.", "error")
            return render_template("heart.html")
        if smoking not in yn_map or family not in yn_map or diabetes_hx not in yn_map:
            flash("Please select valid Yes/No options.", "error")
            return render_template("heart.html")
        if exercise not in exercise_map or stress not in stress_map:
            flash("Please select valid options for exercise frequency and stress level.", "error")
            return render_template("heart.html")

        g = gender_map[gender]
        cp = chest_map[chest_pain]
        chol_cat = chol_map[cholesterol]
        sm = yn_map[smoking]
        ex = exercise_map[exercise]
        fh = yn_map[family]
        dh = yn_map[diabetes_hx]
        st = stress_map[stress]

        model = load_model(HEART_MODEL_PATH)
        X = np.array([[age, g, cp, chol_cat, resting_bp, hr, sm, ex, fh, dh, st]], dtype=float)
        proba_high = float(model.predict_proba(X)[0, 1])
        if proba_high >= 0.7:
            risk = "High Risk"
        elif proba_high >= 0.4:
            risk = "Moderate Risk"
        else:
            risk = "Low Risk"

        details = "Based on the entered cardiovascular indicators, the prediction model estimated the risk level shown below."
        return render_result(
            "Cardiovascular Risk Assessment",
            risk,
            details,
            hint="For accurate diagnosis and clinical guidance, please consult a qualified medical professional.",
            probability=proba_high,
            indicators=[
                ("Age", str(age)),
                ("Gender", gender),
                ("Chest pain type", chest_pain),
                ("Cholesterol", cholesterol),
                ("Resting BP", f"{resting_bp:.0f}"),
                ("Heart rate", str(hr)),
                ("Smoking", smoking),
                ("Exercise frequency", exercise),
                ("Family history", family),
                ("Diabetes history", diabetes_hx),
                ("Stress level", stress),
            ],
            recommendations=[
                "Maintain a heart-healthy diet (limit saturated fats, trans fats, and excess salt).",
                "Engage in regular physical activity as tolerated.",
                "Monitor blood pressure and cholesterol periodically.",
            ],
            measures=[
                "Aim for at least 150 minutes/week of moderate exercise (walking/cycling).",
                "Avoid smoking and limit alcohol consumption.",
                "Prioritize sleep and stress management (breathing, breaks, routine).",
            ],
        )

    return render_template("heart.html")


ALZHEIMER_QUESTIONS = [
    {
        "q": "How often do you forget recent conversations or important information (e.g., appointments)?",
        "options": [("A", "Never", 0), ("B", "Rarely", 1), ("C", "Sometimes", 2), ("D", "Often", 3)],
        "tag": "memory",
    },
    {
        "q": "Do you feel confused about time (day/date) or lose track of where you are?",
        "options": [("A", "Never", 0), ("B", "Rarely", 1), ("C", "Sometimes", 2), ("D", "Often", 3)],
        "tag": "orientation",
    },
    {
        "q": "Do daily tasks (payments, cooking, travel routes) feel harder than before?",
        "options": [("A", "Never", 0), ("B", "Rarely", 1), ("C", "Sometimes", 2), ("D", "Often", 3)],
        "tag": "tasks",
    },
    {
        "q": "Do you misplace items and struggle to retrace your steps to find them?",
        "options": [("A", "Never", 0), ("B", "Rarely", 1), ("C", "Sometimes", 2), ("D", "Often", 3)],
        "tag": "memory",
    },
    {
        "q": "Do you find it difficult to focus or follow a conversation (TV/news, meetings, phone calls)?",
        "options": [("A", "Never", 0), ("B", "Rarely", 1), ("C", "Sometimes", 2), ("D", "Often", 3)],
        "tag": "attention",
    },
    {
        "q": "Do you struggle to find the right words or repeat yourself during communication?",
        "options": [("A", "Never", 0), ("B", "Rarely", 1), ("C", "Sometimes", 2), ("D", "Often", 3)],
        "tag": "communication",
    },
    {
        "q": "Do you find it hard to recognize familiar places or faces at first glance?",
        "options": [("A", "Never", 0), ("B", "Rarely", 1), ("C", "Sometimes", 2), ("D", "Often", 3)],
        "tag": "recognition",
    },
    {
        "q": "Do mood changes, irritability, or confusion happen without a clear trigger?",
        "options": [("A", "Never", 0), ("B", "Rarely", 1), ("C", "Sometimes", 2), ("D", "Often", 3)],
        "tag": "mood",
    },
]

DEPRESSION_QUESTIONS = [
    {
        "q": "How often have you felt low, sad, or emotionally down in the last two weeks?",
        "options": [("A", "Never", 0), ("B", "Rarely", 1), ("C", "Sometimes", 2), ("D", "Often", 3)],
    },
    {
        "q": "How often have you had difficulty falling asleep or staying asleep?",
        "options": [("A", "Never", 0), ("B", "Rarely", 1), ("C", "Sometimes", 2), ("D", "Often", 3)],
    },
    {
        "q": "How often have you felt low energy or tired during the day?",
        "options": [("A", "Never", 0), ("B", "Rarely", 1), ("C", "Sometimes", 2), ("D", "Often", 3)],
    },
    {
        "q": "How often did stress feel difficult to manage (work/study/home)?",
        "options": [("A", "Never", 0), ("B", "Rarely", 1), ("C", "Sometimes", 2), ("D", "Often", 3)],
    },
    {
        "q": "How often did you struggle to concentrate (reading, classes, tasks, conversations)?",
        "options": [("A", "Never", 0), ("B", "Rarely", 1), ("C", "Sometimes", 2), ("D", "Often", 3)],
    },
    {
        "q": "How often did you feel anxious, restless, or worried without a clear reason?",
        "options": [("A", "Never", 0), ("B", "Rarely", 1), ("C", "Sometimes", 2), ("D", "Often", 3)],
    },
    {
        "q": "How often did you avoid social interaction or prefer being alone?",
        "options": [("A", "Never", 0), ("B", "Rarely", 1), ("C", "Sometimes", 2), ("D", "Often", 3)],
    },
    {
        "q": "Have you noticed changes in appetite (reduced or increased) recently?",
        "options": [("A", "No", 0), ("B", "Slight change", 1), ("C", "Moderate change", 2), ("D", "Significant change", 3)],
    },
    {
        "q": "How often have you lost interest in activities you usually enjoy?",
        "options": [("A", "Never", 0), ("B", "Rarely", 1), ("C", "Sometimes", 2), ("D", "Often", 3)],
    },
]


@app.route("/alzheimer", methods=["GET", "POST"])
@login_required
def alzheimer():
    if request.method == "POST":
        score = 0
        answered = 0
        high_flags: Dict[str, int] = {}
        for idx, q in enumerate(ALZHEIMER_QUESTIONS):
            key = f"q{idx}"
            choice = request.form.get(key)
            if not choice:
                continue
            answered += 1
            for opt_key, _label, points in q["options"]:
                if choice == opt_key:
                    score += int(points)
                    if int(points) >= 2:
                        tag = q.get("tag", "general")
                        high_flags[tag] = high_flags.get(tag, 0) + 1
                    break

        max_score = len(ALZHEIMER_QUESTIONS) * 3
        if answered < len(ALZHEIMER_QUESTIONS):
            flash("Please answer all questions to get an accurate result.", "error")
            return render_template("alzheimer.html", questions=ALZHEIMER_QUESTIONS)

        ratio = score / max_score if max_score else 0.0
        if ratio < 0.25:
            risk = "Low Risk"
        elif ratio < 0.45:
            risk = "Mild Risk"
        elif ratio < 0.65:
            risk = "Moderate Risk"
        else:
            risk = "High Risk"

        details = f"Assessment score: {score} / {max_score}."

        observations: List[str] = []
        if high_flags.get("memory", 0) >= 2:
            observations.append("Memory recall indicators were reported more frequently than average.")
        if high_flags.get("orientation", 0) >= 1:
            observations.append("Orientation/time confusion indicators were reported.")
        if high_flags.get("tasks", 0) >= 1:
            observations.append("Daily task difficulty indicators were reported.")
        if high_flags.get("attention", 0) >= 1:
            observations.append("Attention/focus indicators were reported.")
        if high_flags.get("communication", 0) >= 1:
            observations.append("Communication/word-finding difficulty indicators were reported.")
        if not observations:
            observations.append("No strong cognitive risk indicators were reported in this assessment.")

        return render_result(
            "Cognitive Screening (Awareness Assessment)",
            risk,
            details,
            hint="If you notice persistent changes in memory or daily functioning, consider a clinical evaluation.",
            probability=ratio,
            indicators=[("Assessment score", f"{score}/{max_score}")],
            observations=observations,
            recommendations=[
                "Prioritize quality sleep and regular physical activity.",
                "Keep a simple routine (calendar reminders, notes, consistent schedules).",
                "Engage in mentally stimulating activities (reading, puzzles, learning).",
            ],
            measures=[
                "Maintain social connections and meaningful conversations regularly.",
                "Manage cardiovascular factors (BP, cholesterol) with healthy habits.",
            ],
            disclaimer="This cognitive screening is for awareness only and does not provide a medical diagnosis.",
        )

    return render_template("alzheimer.html", questions=ALZHEIMER_QUESTIONS)


if __name__ == "__main__":
    init_db()
    ensure_models()
    app.run(debug=True)

