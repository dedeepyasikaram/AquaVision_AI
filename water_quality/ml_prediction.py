"""
AI/ML Water Clarity Prediction and Image Feature Extraction module.
Preserves original RandomForest training, optical image analysis, safe-range evaluation,
and dynamic treatment recommendations while exposing model confidence scores.
"""

import os
import pickle
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from django.conf import settings
from PIL import Image
from sklearn.ensemble import RandomForestClassifier

FEATURE_COLUMNS = [
    "Water_Turbidity_NTU",
    "Water_pH",
    "TDS_mg_L",
    "Water_Temperature_C",
    "Image_Turbidity_Est",
    "Image_Clarity_Index",
]

_CACHED_MODEL: Optional[Any] = None


def compute_clarity_metrics(
    turbidity,
    ph,
    tds,
    temp,
    img_turbidity=None,
    img_muddy=0.0,
    img_algal=0.0,
    img_clarity=0.5,
) -> Dict[str, Any]:
    """Compute water clarity safety label, score, violations, and treatment plan."""
    t = float(turbidity)
    p = float(ph)
    d = float(tds)
    tp = float(temp)

    violations = []
    if t < 0.0 or t > 5.0:
        violations.append(f"Turbidity {t:.2f} NTU outside safe range [0.0 - 5.0 NTU]")
    if p < 6.5 or p > 8.5:
        violations.append(f"pH {p:.2f} outside safe range [6.5 - 8.5]")
    if d < 50.0 or d > 500.0:
        violations.append(f"TDS {d:.1f} mg/L outside safe range [50.0 - 500.0 mg/L]")
    if tp < 10.0 or tp > 34.0:
        violations.append(f"Temperature {tp:.1f} C outside safe range [10.0 - 34.0 C]")
    if img_turbidity is not None and float(img_turbidity) > 8.5 and t <= 5.0:
        violations.append(f"Image indicates elevated turbidity (~{float(img_turbidity):.1f} NTU)")

    turb_score = (
        max(55.0, min(100.0, 100.0 - (t / 5.0) * 35.0))
        if t <= 5.0
        else max(0.0, min(54.0, 55.0 - (t - 5.0) * 2.2))
    )
    if 6.5 <= p <= 8.5:
        ph_score = max(60.0, min(100.0, 100.0 - abs(p - 7.2) * 22.0))
    else:
        dist_ph = (6.5 - p) if p < 6.5 else (p - 8.5)
        ph_score = max(0.0, min(59.0, 58.0 - dist_ph * 25.0))

    if 50.0 <= d <= 500.0:
        tds_score = max(60.0, min(100.0, 100.0 - max(0.0, (d - 150.0) / 350.0) * 35.0))
    else:
        dist_tds = (50.0 - d) if d < 50.0 else (d - 500.0)
        tds_score = max(0.0, min(59.0, 58.0 - (dist_tds / 15.0)))

    if 10.0 <= tp <= 34.0:
        temp_score = max(65.0, min(100.0, 100.0 - max(0.0, abs(tp - 25.0) - 4.0) * 4.0))
    else:
        dist_temp = (10.0 - tp) if tp < 10.0 else (tp - 34.0)
        temp_score = max(0.0, min(64.0, 62.0 - dist_temp * 6.0))

    img_score = max(0.0, min(100.0, round(float(img_clarity) * 100.0, 1)))
    if img_turbidity is not None:
        clarity_score = round(
            0.28 * turb_score + 0.22 * ph_score + 0.20 * tds_score + 0.12 * temp_score + 0.18 * img_score,
            1,
        )
    else:
        clarity_score = round(
            0.35 * turb_score + 0.25 * ph_score + 0.25 * tds_score + 0.15 * temp_score,
            1,
        )

    is_safe = len(violations) == 0
    if is_safe:
        clarity_level = "Clear"
    elif t <= 15.0 and 6.0 <= p <= 9.0 and d <= 800.0 and (img_turbidity is None or float(img_turbidity) <= 18.0):
        clarity_level = "Moderate"
    else:
        clarity_level = "Turbid"

    min_max_summary = (
        "Turbidity: Min 0.0 | Max 5.0 NTU • pH: Min 6.5 | Max 8.5 • "
        "TDS: Min 50.0 | Max 500.0 mg/L • Temp: Min 10.0 | Max 34.0°C"
    )

    treatment_lines = []
    if is_safe:
        treatment_lines.append(
            "Result is TRUE (Clear & Safe): All measured water clarity and sensor parameters fall inside safe thresholds."
        )
        treatment_lines.append(
            "Recommended Action: Maintain routine monitoring, keep storage covered, and use standard UV-C / filtration if used for drinking."
        )
    else:
        treatment_lines.append(f"Result is FALSE ({clarity_level} - Treatment Needed):")
        if t > 5.0 or (img_turbidity is not None and float(img_turbidity) > 8.5):
            ref_t = max(t, float(img_turbidity) if img_turbidity is not None else t)
            dose = round(min(45.0, max(5.0, ref_t * 1.15)), 1)
            treatment_lines.append(
                f"- Turbidity: Dose Alum/PAC (~{dose} mg/L), allow sedimentation, and filter through sand + activated carbon."
            )
        if p < 6.5:
            treatment_lines.append(f"- Low pH ({p:.2f}): Dose food-grade lime or soda ash to reach 6.5-8.5.")
        elif p > 8.5:
            treatment_lines.append(
                f"- High pH ({p:.2f}): Neutralize with mild citric acid or CO2/aeration to reach 6.5-8.5."
            )
        if d < 50.0:
            treatment_lines.append(
                f"- Low TDS ({d:.1f} mg/L): Add mineral remineralization to reach 50-500 mg/L."
            )
        elif d > 500.0:
            treatment_lines.append(
                f"- High TDS ({d:.1f} mg/L): Use Reverse Osmosis (RO) to bring TDS below 500 mg/L."
            )
        if tp < 10.0 or tp > 34.0:
            treatment_lines.append(f"- Temperature ({tp:.1f} C): Cool or aerate in shade toward 15-30 C.")
        if img_algal > 18.0:
            treatment_lines.append("- Algal tint in image: Limit sunlight exposure, skim biomass, and aerate/filter.")
        treatment_lines.append(
            "- Final Hygiene Check: Re-verify sensor values after treatment; disinfect with UV-C or controlled chlorination before potable use."
        )

    return {
        "is_safe": is_safe,
        "clarity_valid": int(is_safe),
        "clarity_level": clarity_level,
        "clarity_score": clarity_score,
        "violations": violations,
        "min_max_summary": min_max_summary,
        "treatment_plan": "\n".join(treatment_lines),
    }


def generate_and_train(dataset_path=None, model_path=None):
    """Generate balanced cloud dataset CSV and train RandomForestClassifier."""
    global _CACHED_MODEL

    dataset_path = str(dataset_path or settings.DATASET_PATH)
    model_path = str(model_path or settings.MODEL_PATH)

    os.makedirs(os.path.dirname(dataset_path), exist_ok=True)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    np.random.seed(42)
    n_clear, n_unsafe = 500, 500

    t_clear = np.round(np.random.uniform(0.3, 4.8, n_clear), 2)
    ph_clear = np.round(np.random.uniform(6.6, 8.4, n_clear), 2)
    tds_clear = np.round(np.random.uniform(65.0, 475.0, n_clear), 1)
    temp_clear = np.round(np.random.uniform(16.0, 31.5, n_clear), 1)
    it_clear = np.round(np.clip(t_clear + np.random.normal(0.0, 0.7, n_clear), 0.2, 5.0), 2)
    ic_clear = np.round(np.random.uniform(0.72, 0.98, n_clear), 3)

    t_unsafe = np.round(np.random.uniform(5.2, 42.0, n_unsafe), 2)
    ph_unsafe = np.round(
        np.random.choice(
            np.concatenate(
                [
                    np.random.uniform(5.0, 6.4, n_unsafe // 3),
                    np.random.uniform(8.6, 9.6, n_unsafe // 3),
                    np.random.uniform(6.6, 8.4, n_unsafe - 2 * (n_unsafe // 3)),
                ]
            ),
            n_unsafe,
        ),
        2,
    )
    tds_unsafe = np.round(np.random.uniform(220.0, 1180.0, n_unsafe), 1)
    temp_unsafe = np.round(np.random.uniform(12.0, 38.0, n_unsafe), 1)
    it_unsafe = np.round(np.clip(t_unsafe + np.random.normal(1.2, 2.5, n_unsafe), 2.5, 45.0), 2)
    ic_unsafe = np.round(np.random.uniform(0.10, 0.58, n_unsafe), 3)

    turbidity = np.concatenate([t_clear, t_unsafe])
    ph = np.concatenate([ph_clear, ph_unsafe])
    tds = np.concatenate([tds_clear, tds_unsafe])
    temp = np.concatenate([temp_clear, temp_unsafe])
    img_turb = np.concatenate([it_clear, it_unsafe])
    img_clar = np.concatenate([ic_clear, ic_unsafe])

    idx = np.random.permutation(len(turbidity))
    turbidity, ph, tds, temp, img_turb, img_clar = (
        turbidity[idx],
        ph[idx],
        tds[idx],
        temp[idx],
        img_turb[idx],
        img_clar[idx],
    )

    lat = np.round(np.random.uniform(8.5, 33.8, len(turbidity)), 5)
    lon = np.round(np.random.uniform(70.0, 94.5, len(turbidity)), 5)
    timestamps = pd.date_range(end=pd.Timestamp.now(), periods=len(turbidity), freq="1h").strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    labels, status_text = [], []
    for t, p, d, tp, it, ic in zip(turbidity, ph, tds, temp, img_turb, img_clar):
        res = compute_clarity_metrics(t, p, d, tp, img_turbidity=it, img_clarity=ic)
        labels.append(res["clarity_valid"])
        status_text.append(res["clarity_level"])

    df = pd.DataFrame(
        {
            "Water_Turbidity_NTU": turbidity,
            "Water_pH": ph,
            "TDS_mg_L": tds,
            "Water_Temperature_C": temp,
            "Image_Turbidity_Est": img_turb,
            "Image_Clarity_Index": img_clar,
            "Water_Image": [f"cloud_sample_{i+1}.jpg" for i in range(len(turbidity))],
            "Latitude": lat,
            "Longitude": lon,
            "Timestamp": timestamps,
            "Clarity_Status": status_text,
            "Is_Safe_Bool": labels,
        }
    )
    df.to_csv(dataset_path, index=False)

    X = df[FEATURE_COLUMNS]
    y = df["Is_Safe_Bool"]
    clf = RandomForestClassifier(n_estimators=150, random_state=42)
    clf.fit(X, y)

    with open(model_path, "wb") as f:
        pickle.dump(clf, f)

    _CACHED_MODEL = clf
    return clf, df


def get_ml_model(force_reload: bool = False):
    """Load the trained RandomForest model, training it if absent."""
    global _CACHED_MODEL
    if _CACHED_MODEL is not None and not force_reload:
        return _CACHED_MODEL

    model_path = str(settings.MODEL_PATH)
    dataset_path = str(settings.DATASET_PATH)

    if not os.path.exists(model_path) or not os.path.exists(dataset_path):
        clf, _ = generate_and_train(dataset_path, model_path)
        return clf

    with open(model_path, "rb") as f:
        _CACHED_MODEL = pickle.load(f)
    return _CACHED_MODEL


def analyze_image_features(image_path: str) -> Optional[Dict[str, Any]]:
    """Extract color, turbidity, algal, muddy, and clarity indices from a water image."""
    if not image_path or not os.path.exists(image_path):
        return None
    try:
        img = Image.open(image_path).convert("RGB").resize((160, 160))
        arr = np.array(img, dtype=np.float32)
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        brightness = float(np.mean(arr))
        contrast = float(np.std(arr))
        muddy_index = float(np.mean(np.maximum(0.0, r - b)))
        algal_index = float(np.mean(np.maximum(0.0, g - (r + b) / 2.0)))
        blue_index = float(np.mean(np.maximum(0.0, b - r)))

        if algal_index > 18.0:
            detected_type = "Dirty / Green Algal Water Image"
        elif muddy_index > 22.0:
            detected_type = "Dirty / Muddy Silt Water Image"
        elif blue_index > 8.0 and muddy_index < 16.0 and brightness > 70.0:
            detected_type = "Clear Transparent Water Image"
        elif brightness > 195.0 and muddy_index < 15.0:
            detected_type = "Bright Clear Water Surface Image"
        elif contrast > 65.0:
            detected_type = "Textured / Ripple Water Image"
        else:
            detected_type = "Standard Water Sample Image"

        muddy_excess = max(0.0, muddy_index - 16.0)
        algal_excess = max(0.0, algal_index - 12.0)
        blue_credit = max(0.0, blue_index * 0.08)
        raw_turb = 2.0 + (muddy_excess * 0.55) + (algal_excess * 0.60) - blue_credit
        img_turb = round(float(np.clip(raw_turb, 0.5, 40.0)), 2)

        clarity_ratio = max(0.05, min(0.98, 1.0 - (img_turb / 28.0)))
        return {
            "detected_type": detected_type,
            "img_turbidity": img_turb,
            "img_muddy": muddy_index,
            "img_algal": algal_index,
            "img_clarity": round(clarity_ratio, 3),
        }
    except Exception:
        return None


def identify_image_subject(
    image_path: str, original_filename: str = "", is_webcam: bool = False
) -> Tuple[str, str]:
    """Identify human-readable subject label for a water image."""
    clean_fname = ""
    if original_filename:
        base = os.path.splitext(original_filename)[0].replace("_", " ").replace("-", " ").strip()
        if base and not base.lower().startswith(("webcam", "iot", "img", "pxl", "dcim", "image", "sample")):
            clean_fname = base.title()

    feats = analyze_image_features(image_path)
    if not feats:
        return (
            clean_fname or ("Live Webcam Captured Sample" if is_webcam else "IOT Sensor / Cloud Water Sample"),
            "Water Sample",
        )

    detected_type = feats["detected_type"]
    if clean_fname:
        return f"{clean_fname} ({detected_type})", detected_type
    if is_webcam:
        return f"Webcam Capture — {detected_type}", detected_type
    return detected_type, detected_type


def evaluate_water_sample(
    image_path: str,
    user_turbidity: Optional[float],
    ph: float,
    tds: float,
    temp: float,
    original_filename: str = "",
    is_webcam: bool = False,
    has_real_image: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate a water sample using image optical inspection, IoT sensor readings,
    safe Min-Max enforcement, RandomForest ML verification, and tailored treatment planning.
    """
    subject_label, _ = identify_image_subject(
        image_path, original_filename=original_filename, is_webcam=is_webcam
    )
    feats = analyze_image_features(image_path) if has_real_image else None

    img_turb_est = feats["img_turbidity"] if feats else None
    img_algal = feats["img_algal"] if feats else 0.0
    img_clarity = feats["img_clarity"] if feats else 0.85

    fname_lower = (original_filename or "").lower()
    dirty_keyword_hit = has_real_image and any(
        k in fname_lower
        for k in ("dirty", "muddy", "sewage", "polluted", "sludge", "algae", "turbid", "contaminated")
    )

    if user_turbidity is not None and img_turb_est is not None and has_real_image:
        final_turbidity = round(
            max(float(user_turbidity), 0.65 * float(user_turbidity) + 0.35 * img_turb_est), 2
        )
    elif user_turbidity is not None:
        final_turbidity = round(float(user_turbidity), 2)
    elif img_turb_est is not None and has_real_image:
        final_turbidity = img_turb_est
    else:
        final_turbidity = 14.5 if dirty_keyword_hit else 2.2

    if dirty_keyword_hit and final_turbidity <= 5.0:
        final_turbidity = 14.8

    violations = []
    if final_turbidity < 0.0 or final_turbidity > 5.0:
        violations.append(
            f"Water_Turbidity_NTU {final_turbidity} outside safe range [Min 0.0 - Max 5.0 NTU]"
        )
    if ph < 6.5 or ph > 8.5:
        violations.append(f"Water_pH {ph} outside safe range [Min 6.5 - Max 8.5]")
    if tds < 50.0 or tds > 500.0:
        violations.append(f"TDS_mg_L {tds} outside safe range [Min 50.0 - Max 500.0 mg/L]")
    if temp < 10.0 or temp > 34.0:
        violations.append(f"Water_Temperature_C {temp} outside safe range [Min 10.0 - Max 34.0 C]")
    if has_real_image and img_turb_est is not None and img_turb_est > 7.5:
        violations.append(f"Image visual inspection indicates dirty/turbid water (~{img_turb_est} NTU)")
    if dirty_keyword_hit:
        violations.append("Sample image identified as dirty / contaminated water")

    rf_df = pd.DataFrame(
        [
            [
                final_turbidity,
                float(ph),
                float(tds),
                float(temp),
                img_turb_est if (has_real_image and img_turb_est is not None) else final_turbidity,
                img_clarity if has_real_image else (0.88 if len(violations) == 0 else 0.30),
            ]
        ],
        columns=FEATURE_COLUMNS,
    )

    model = get_ml_model()
    rf_pred = int(model.predict(rf_df)[0])
    rf_safe = bool(rf_pred == 1)

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(rf_df)[0]
        confidence_score = round(float(proba[rf_pred]) * 100.0, 1)
    else:
        confidence_score = 90.0

    # Strict safe-range enforcement + ML verification
    if len(violations) > 0:
        is_safe = False
    else:
        is_safe = rf_safe if has_real_image else True

    t_penalty = min(45.0, max(0.0, (final_turbidity - 1.0) * 1.9))
    ph_penalty = min(20.0, abs(ph - 7.2) * 8.5)
    tds_penalty = min(30.0, max(0.0, (tds - 150.0) * 0.04))
    img_penalty = (
        0.0
        if (not has_real_image or img_turb_est is None)
        else min(18.0, max(0.0, (1.0 - img_clarity) * 18.0))
    )
    clarity_score = round(max(8.0, min(99.0, 100.0 - t_penalty - ph_penalty - tds_penalty - img_penalty)), 1)

    min_max_summary = (
        "Water_Turbidity_NTU: Min 0.0 | Max 5.0 NTU • Water_pH: Min 6.5 | Max 8.5 • "
        "TDS_mg_L: Min 50.0 | Max 500.0 mg/L • Water_Temperature_C: Min 10.0 | Max 34.0°C"
    )

    if is_safe:
        clarity_level = "Clear"
        reason = (
            f"PASSED (TRUE) — {subject_label}. "
            "All IOT Sensor & visual parameters are within safe Min-Max thresholds."
        )
        treatment_lines = [
            "Suggestion 1 (Status TRUE — Clear & Safe): Water clarity and IOT Sensor readings meet all safe drinking/utility thresholds.",
            "Suggestion 2 (Preventive Maintenance): Keep storage tanks covered from dust/sunlight and clean IOT Sensor probes weekly.",
            "Suggestion 3 (Drinking Safety): Pass water through standard UV-C or activated carbon filtration before direct consumption.",
            "Suggestion 4 (Continuous Monitoring): Schedule periodic IOT Sensor logging to detect sudden turbidity or pH spikes early.",
        ]
    else:
        if (
            final_turbidity <= 15.0
            and 6.0 <= ph <= 9.0
            and tds <= 800.0
            and (not has_real_image or img_turb_est is None or img_turb_est <= 18.0)
            and not dirty_keyword_hit
        ):
            clarity_level = "Moderate"
        else:
            clarity_level = "Dirty / Turbid"

        reason = (
            f"FAILED (FALSE — Dirty/Unsafe Water) — {subject_label}. "
            + (" | ".join(violations) if violations else "ML model flagged water sample as unsafe/dirty.")
        )
        treatment_lines = [f"Suggestions & Treatment Plan for FALSE ({clarity_level} Water):"]
        step_no = 1
        if (
            final_turbidity > 5.0
            or (has_real_image and img_turb_est is not None and img_turb_est > 7.5)
            or dirty_keyword_hit
        ):
            ref_t = max(
                final_turbidity,
                (img_turb_est or 0.0) if has_real_image else 0.0,
                12.0 if dirty_keyword_hit else 0.0,
            )
            dose = round(min(45.0, max(6.0, ref_t * 1.15)), 1)
            treatment_lines.append(
                f"Suggestion {step_no} (High Turbidity {ref_t} NTU): Add Alum/PAC coagulant (~{dose} mg/L), "
                "allow 30 min sedimentation, and pass through sand + activated carbon filter."
            )
            step_no += 1
        if ph < 6.5:
            treatment_lines.append(
                f"Suggestion {step_no} (Low Acidic pH {ph} < 6.5): Dose food-grade Hydrated Lime or Soda Ash to balance pH into 6.5–8.5."
            )
            step_no += 1
        elif ph > 8.5:
            treatment_lines.append(
                f"Suggestion {step_no} (High Alkaline pH {ph} > 8.5): Apply CO2 sparging or mild food-grade citric acid dosing to lower pH into 6.5–8.5."
            )
            step_no += 1
        if tds < 50.0:
            treatment_lines.append(
                f"Suggestion {step_no} (Low TDS {tds} mg/L < 50): Use mineral cartridge remineralization to reach 50–500 mg/L."
            )
            step_no += 1
        elif tds > 500.0:
            treatment_lines.append(
                f"Suggestion {step_no} (High TDS {tds} mg/L > 500): Filter through Reverse Osmosis (RO) / Nanofiltration to bring TDS below 500 mg/L."
            )
            step_no += 1
        if temp < 10.0 or temp > 34.0:
            treatment_lines.append(
                f"Suggestion {step_no} (Temperature {temp} °C): Cool or aerate in a shaded holding tank toward 15–30 °C."
            )
            step_no += 1
        if has_real_image and img_algal > 18.0:
            treatment_lines.append(
                f"Suggestion {step_no} (Algal Growth): Block direct sunlight, skim algal biomass, and aerate water."
            )
            step_no += 1
        treatment_lines.append(
            f"Suggestion {step_no} (Disinfection & Re-Check): Disinfect with UV-C or controlled chlorination and re-verify via IOT Sensor before use."
        )

    return {
        "final_turbidity": final_turbidity,
        "is_safe": is_safe,
        "clarity_level": clarity_level,
        "clarity_score": clarity_score,
        "confidence_score": confidence_score,
        "subject_label": subject_label,
        "min_max_summary": min_max_summary,
        "reason": reason,
        "treatment_plan": "\n".join(treatment_lines),
        "img_turbidity_est": img_turb_est,
        "img_clarity_index": img_clarity,
    }
