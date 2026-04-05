"""
MedWatch — Model Training Script
Run this ONCE. It generates the dataset, trains the model,
and saves medwatch_model.pkl to the same folder.

Run: python train_model.py
"""

import numpy as np
import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

np.random.seed(42)

# ── 1. GENERATE SYNTHETIC PATIENT DATA ──────────────────────────────────────

N_PATIENTS   = 10
N_TIMESTAMPS = 10

def generate_patient(pid, deteriorating):
    records = []
    hr_b   = np.random.uniform(72, 85)
    o2_b   = np.random.uniform(96, 99)
    tmp_b  = np.random.uniform(36.5, 37.2)
    sbp_b  = np.random.uniform(110, 130)
    dbp_b  = np.random.uniform(70, 85)
    rsp_b  = np.random.uniform(14, 18)

    for t in range(N_TIMESTAMPS):
        p = t / (N_TIMESTAMPS - 1)
        if deteriorating:
            hr   = hr_b  + p * np.random.uniform(25, 45) + np.random.normal(0, 2)
            o2   = o2_b  - p * np.random.uniform(8, 14)  + np.random.normal(0, 0.5)
            tmp  = tmp_b + p * np.random.uniform(1.2, 2.5)+ np.random.normal(0, 0.1)
            sbp  = sbp_b + p * np.random.uniform(10, 25) * (1 - p) \
                         - p * np.random.uniform(0, 20)  + np.random.normal(0, 3)
            dbp  = dbp_b - p * np.random.uniform(5, 15)  + np.random.normal(0, 2)
            rsp  = rsp_b + p * np.random.uniform(8, 18)  + np.random.normal(0, 1)
        else:
            hr   = hr_b  + np.random.normal(0, 3)
            o2   = o2_b  + np.random.normal(0, 0.4)
            tmp  = tmp_b + np.random.normal(0, 0.1)
            sbp  = sbp_b + np.random.normal(0, 4)
            dbp  = dbp_b + np.random.normal(0, 3)
            rsp  = rsp_b + np.random.normal(0, 1)

        records.append({
            "patient_id": pid,
            "timestamp":  t,
            "HR":    round(max(40, hr), 1),
            "O2Sat": round(min(100, max(70, o2)), 1),
            "Temp":  round(tmp, 1),
            "SBP":   round(max(60, sbp), 1),
            "DBP":   round(max(40, dbp), 1),
            "Resp":  round(max(8, rsp), 1),
        })
    return pd.DataFrame(records)

frames = [generate_patient(i, i >= 5) for i in range(N_PATIENTS)]
df = pd.concat(frames, ignore_index=True)
print(f"[DATA] {len(df)} records generated for {N_PATIENTS} patients.")

# ── 2. NEWS2 SCORING ────────────────────────────────────────────────────────

def news2_score(r):
    s = 0
    if   r.Resp <= 8:  s += 3
    elif r.Resp <= 11: s += 1
    elif r.Resp <= 20: s += 0
    elif r.Resp <= 24: s += 2
    else:              s += 3

    if   r.O2Sat <= 91: s += 3
    elif r.O2Sat <= 93: s += 2
    elif r.O2Sat <= 95: s += 1

    if   r.Temp <= 35.0: s += 3
    elif r.Temp <= 36.0: s += 1
    elif r.Temp <= 38.0: s += 0
    elif r.Temp <= 39.0: s += 1
    else:                s += 2

    if   r.SBP <= 90:  s += 3
    elif r.SBP <= 100: s += 2
    elif r.SBP <= 110: s += 1
    elif r.SBP <= 219: s += 0
    else:              s += 3

    if   r.HR <= 40:  s += 3
    elif r.HR <= 50:  s += 1
    elif r.HR <= 90:  s += 0
    elif r.HR <= 110: s += 1
    elif r.HR <= 130: s += 2
    else:             s += 3
    return s

df["score"] = df.apply(news2_score, axis=1)
df["trend"]  = df.groupby("patient_id")["score"].diff().fillna(0)
df["risk"]   = ((df["score"] >= 5) | ((df["score"] >= 3) & (df["trend"] >= 2))).astype(int)

print(f"[SCORE] Risk distribution:\n{df['risk'].value_counts().to_string()}")

# ── 3. TRAIN MODEL ──────────────────────────────────────────────────────────

FEATURES = ["HR", "O2Sat", "Temp", "SBP", "DBP", "Resp", "score", "trend"]
X = df[FEATURES]
y = df["risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=4,
    min_samples_leaf=3,
    class_weight="balanced",
    random_state=42
)
model.fit(X_train, y_train)

acc = accuracy_score(y_test, model.predict(X_test))
print(f"\n[MODEL] Accuracy: {acc*100:.1f}%")
print(classification_report(y_test, model.predict(X_test), target_names=["LOW","HIGH"]))

# ── 4. SAVE ─────────────────────────────────────────────────────────────────

with open("medwatch_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n[DONE] medwatch_model.pkl saved successfully.")
print("       Copy this file to the same folder where Langflow is running.")
