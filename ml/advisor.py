import json
from pathlib import Path

KB_PATH = Path(__file__).resolve().parents[1] / "knowledge_base" / "knowledge_base.json"
KB = json.loads(KB_PATH.read_text(encoding="utf-8"))

LOW_CONFIDENCE = 70  # percent


def _build(key, level, finding, notes=None):
    cond = KB["conditions"][key]
    lvl = KB["doctor_levels"][level]
    out = {
        "condition": key,
        "display_name": cond["display_name"],
        "finding": finding,
        "summary": cond["summary"],
        "doctor_level": level,
        "doctor_title": lvl["title"],
        "doctor_message": lvl["message"],
        "specialist": cond["specialist"],
        "preliminary_measures": cond["preliminary_measures"],
        "lifestyle": cond["lifestyle"],
        "danger_signs": cond["danger_signs"],
        "notes": list(notes or []),
        "disclaimer": KB["disclaimer"],
    }
    if cond.get("extra_note"):
        out["notes"].append(cond["extra_note"])
    if level == "emergency" or cond["danger_signs"]:
        out["emergency_note"] = KB["emergency_note"]
    return out


def _escalate(advice, danger_sign_present):
    """A reported danger sign always overrides the model."""
    if not danger_sign_present:
        return advice
    lvl = KB["doctor_levels"]["emergency"]
    advice["doctor_level"] = "emergency"
    advice["doctor_title"] = lvl["title"]
    advice["doctor_message"] = lvl["message"]
    advice["emergency_note"] = KB["emergency_note"]
    advice["notes"].insert(0, "You reported a danger sign, so this is treated as urgent.")
    return advice


def advise(result, danger_sign_present=False):
    """result: a dict from predictor.predict() or image_predictor.predict_chest()/predict_brain()."""
    # Tabular models (diabetes, heart)
    if "risk_level" in result:
        key = {"diabetes": "diabetes", "heart": "heart_disease"}[result["disease"]]
        level = result["risk_level"].lower()
        finding = f"{result['risk_level']} risk ({result['risk_percent']}%)"
        notes = []
        if result.get("main_factors"):
            notes.append("Main reasons: " + "; ".join(result["main_factors"]) + ".")
        if result.get("missing_inputs"):
            notes.append("Not provided: " + ", ".join(result["missing_inputs"])
                         + ". The estimate is less reliable without them.")
        return _escalate(_build(key, level, finding, notes), danger_sign_present)

    # Chest X-ray
    if result.get("scan") == "chest_xray":
        found = result["finding"].startswith("Pneumonia")
        score, thr = result["score_percent"], result["threshold_percent"]
        if found:
            adv = _build("pneumonia", "high", f"Pneumonia signs (score {score}%)")
        elif score >= 0.6 * thr:
            adv = _build("pneumonia_clear", "moderate", f"Borderline (score {score}%)",
                         ["The result is close to the cut-off, so please have a doctor confirm it."])
        else:
            adv = _build("pneumonia_clear", "low", f"No pneumonia signs (score {score}%)")
        return _escalate(adv, danger_sign_present)

    # Brain MRI
    if result.get("scan") == "brain_mri":
        finding, conf = result["finding"], result["confidence_percent"]
        notes = []
        if conf < LOW_CONFIDENCE:
            notes.append(f"The model is not very sure ({conf}%). Please have a doctor review the scan.")
        if finding == "notumor":
            level = "moderate" if conf < LOW_CONFIDENCE else "low"
            adv = _build("brain_clear", level, f"No tumor signs detected ({conf}%)", notes)
        else:
            adv = _build(finding, "high", f"Possible {finding} ({conf}%)", notes)
        return _escalate(adv, danger_sign_present)

    raise ValueError("Unknown result type")


if __name__ == "__main__":
    tests = {
        "Diabetes, high risk": {"disease": "diabetes", "risk_percent": 83, "risk_level": "High",
                                "main_factors": ["Blood glucose (148) raises the risk"],
                                "missing_inputs": ["Insulin level"]},
        "Heart, moderate risk": {"disease": "heart", "risk_percent": 38, "risk_level": "Moderate",
                                 "main_factors": [], "missing_inputs": []},
        "Chest, pneumonia": {"scan": "chest_xray", "finding": "Pneumonia signs",
                             "score_percent": 72, "threshold_percent": 27},
        "Chest, clear": {"scan": "chest_xray", "finding": "No pneumonia signs",
                         "score_percent": 5, "threshold_percent": 27},
        "Brain, notumor (unsure)": {"scan": "brain_mri", "finding": "notumor",
                                    "confidence_percent": 55},
        "Brain, glioma": {"scan": "brain_mri", "finding": "glioma", "confidence_percent": 93},
    }
    for name, res in tests.items():
        a = advise(res)
        print(f"{name:26s} -> {a['doctor_level']:9s} | {a['display_name']} | {a['specialist']}")

    a = advise(tests["Heart, moderate risk"], danger_sign_present=True)
    print()
    print("With a danger sign reported ->", a["doctor_level"], "|", a["doctor_title"])
    print("Notes:", a["notes"])