import math
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).parent / "naive.pkl", "rb") as f:
    model = pickle.load(f)

# Category codes: assumed alphabetical (LabelEncoder). Change if your training differed.
HOME = {"Mortgage": 0, "Other": 1, "Own": 2, "Rent": 3}
INTENT = {
    "Debt consolidation": 0,
    "Education": 1,
    "Home improvement": 2,
    "Medical": 3,
    "Personal": 4,
    "Venture": 5,
}
DEFAULTS = {"No": 0, "Yes": 1}
APPROVED_CLASS = 1  # loan_status: 1 = approved, 0 = rejected

# name, label, min, max, step, example value
NUMBERS = {
    "Applicant": [
        ("person_age", "Age (years)", 18, 100, 1, 28),
        ("person_income", "Annual income", 1, 10000000, "any", 60000),
        ("person_emp_exp", "Work experience (years)", 0, 80, 1, 4),
    ],
    "Loan": [
        ("loan_amnt", "Loan amount", 1, 1000000, "any", 8000),
        ("loan_int_rate", "Interest rate (%)", 0, 40, "any", 11.0),
    ],
    "Credit history": [
        ("cb_person_cred_hist_length", "Credit history (years)", 0, 60, 1, 4),
        ("credit_score", "Credit score", 300, 900, 1, 640),
    ],
}
SELECTS = {
    "Applicant": [("person_home_ownership", "Home ownership", HOME)],
    "Loan": [("loan_intent", "Loan purpose", INTENT)],
    "Credit history": [("previous_loan_defaults_on_file", "Previous loan default", DEFAULTS)],
}

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loan approval predictor</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;background:#eef2f7;color:#14213d;line-height:1.5}
  header{background:linear-gradient(135deg,#0b2545,#13807a);color:#fff;text-align:center;padding:44px 16px 90px}
  header h1{font-size:clamp(1.6rem,4vw,2.4rem)}
  header p{opacity:.85;margin-top:6px}
  main{max-width:920px;margin:-56px auto 40px;padding:0 16px}
  .card{background:#fff;border-radius:16px;box-shadow:0 12px 32px rgba(11,37,69,.12);padding:28px}
  fieldset{border:0;margin-bottom:24px}
  legend{font-weight:700;color:#13807a;border-bottom:2px solid #d9efec;width:100%;padding-bottom:6px;margin-bottom:14px}
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:16px}
  label{display:block;font-size:.85rem;font-weight:600;margin-bottom:5px}
  input,select{width:100%;padding:11px 12px;font-size:1rem;border:1.5px solid #cbd5e1;border-radius:9px;background:#f8fafc;color:inherit}
  input:focus,select:focus{outline:3px solid rgba(19,128,122,.25);border-color:#13807a;background:#fff}
  button{width:100%;padding:14px;font-size:1.05rem;font-weight:700;border:0;border-radius:10px;background:#f4a621;color:#14213d;cursor:pointer}
  button:hover{background:#e0940f}
  .result{border-radius:14px;padding:22px;text-align:center;margin-bottom:20px;border:2px solid}
  .result h2{font-size:1.5rem}
  .ok{background:#e7f7ee;border-color:#2e9e62;color:#17613a}
  .no{background:#fdecec;border-color:#d64545;color:#8f2323}
  footer{text-align:center;font-size:.8rem;color:#64748b;padding:0 16px 28px}
</style>
</head>
<body>
<header>
  <h1>Loan Approval Predictor</h1>
  <p>Enter the applicant's details to get an instant prediction</p>
</header>
<main>
  {% if error %}<div class="result no" role="alert">{{ error }}</div>{% endif %}
  {% if result %}
  <div class="result {{ 'ok' if result.approved else 'no' }}" role="status">
    <h2>{{ 'Loan likely approved' if result.approved else 'Loan likely rejected' }}</h2>
    <p>Model's approval score: {{ result.score }}% &middot; Loan is {{ result.ratio }}% of income</p>
  </div>
  {% endif %}
  <form class="card" method="post">
    {% for section, fields in numbers.items() %}
    <fieldset>
      <legend>{{ section }}</legend>
      <div class="grid">
        {% for name, label, lo, hi, step, example in fields %}
        <div>
          <label for="{{ name }}">{{ label }}</label>
          <input type="number" id="{{ name }}" name="{{ name }}" min="{{ lo }}" max="{{ hi }}" step="{{ step }}"
                 value="{{ form.get(name, example) }}" required>
        </div>
        {% endfor %}
        {% for name, label, options in selects[section] %}
        <div>
          <label for="{{ name }}">{{ label }}</label>
          <select id="{{ name }}" name="{{ name }}">
            {% for option in options %}
            <option {{ 'selected' if form.get(name) == option }}>{{ option }}</option>
            {% endfor %}
          </select>
        </div>
        {% endfor %}
      </div>
    </fieldset>
    {% endfor %}
    <button type="submit">Predict loan status</button>
  </form>
</main>
<footer>This is a machine learning estimate, not a lending decision.</footer>
</body>
</html>"""


def read_inputs(form):
    values = {}
    for fields in NUMBERS.values():
        for name, label, lo, hi, _, _ in fields:
            try:
                value = float(form[name])
            except (KeyError, ValueError):
                raise ValueError(f"Please enter a number for {label}.")
            if not (math.isfinite(value) and lo <= value <= hi):
                raise ValueError(f"{label} must be between {lo} and {hi}.")
            values[name] = value
    for fields in SELECTS.values():
        for name, label, options in fields:
            if form.get(name) not in options:
                raise ValueError(f"Please choose a value for {label}.")
            values[name] = options[form[name]]
    values["loan_percent_income"] = round(values["loan_amnt"] / values["person_income"], 2)
    return values


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    if request.method == "POST":
        try:
            values = read_inputs(request.form)
            row = pd.DataFrame([values])[list(model.feature_names_in_)]
            probability = model.predict_proba(row)[0][list(model.classes_).index(APPROVED_CLASS)]
            result = {
                "approved": model.predict(row)[0] == APPROVED_CLASS,
                "score": round(float(probability) * 100, 1),
                "ratio": round(values["loan_percent_income"] * 100),
            }
        except ValueError as exc:
            error = str(exc)
    return render_template_string(
        PAGE, numbers=NUMBERS, selects=SELECTS, form=request.form, result=result, error=error
    )


if __name__ == "__main__":
    app.run(debug=False)