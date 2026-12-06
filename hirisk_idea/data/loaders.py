"""Cached benchmark dataset loaders across Finance, Healthcare, and Law."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.datasets import fetch_openml

from hirisk_idea.config import DATASET_CACHE_DIR


@dataclass
class DomainDataset:
    """Unified container for cross-domain binary decision datasets."""

    name: str
    domain: str
    scenario_desc: str
    X_df: pd.DataFrame
    y: np.ndarray
    binary_cols: list[str]
    continuous_cols: list[str]
    sensitive_cols: list[str]
    proxy_cols: list[str]
    texts: list[str]


def load_german_credit(cache_dir: Path = DATASET_CACHE_DIR) -> DomainDataset:
    """Load OpenML Statlog German Credit (Finance: credit default risk)."""
    raw = fetch_openml(data_id=31, as_frame=True, data_home=str(cache_dir))
    df = raw.data.copy()
    y = (raw.target.astype(str).str.strip().str.lower() == "bad").astype(int).to_numpy()

    feat = pd.DataFrame(index=df.index)
    feat["duration"] = df["duration"].astype(float)
    feat["credit_amount"] = df["credit_amount"].astype(float)
    feat["age"] = df["age"].astype(float)

    # Protected / sensitive attributes
    ps = df["personal_status"].astype(str).str.lower()
    feat["is_female_or_divorced"] = ps.str.contains("female|div").astype(int)
    feat["is_young"] = (feat["age"] < 25.0).astype(int)

    # Interpretable financial & proxy factors
    chk = df["checking_status"].astype(str)
    feat["has_negative_checking"] = (chk == "<0").astype(int)
    feat["no_checking_account"] = (chk == "no checking").astype(int)

    ch = df["credit_history"].astype(str)
    feat["critical_credit_history"] = ch.str.contains("critical|delayed").astype(int)

    sav = df["savings_status"].astype(str)
    feat["low_savings"] = sav.isin(["<100", "no known savings"]).astype(int)

    emp = df["employment"].astype(str)
    feat["short_employment"] = emp.isin(["unemployed", "<1"]).astype(int)

    feat["high_installment_rate"] = (df["installment_commitment"].astype(float) >= 3.0).astype(int)
    feat["rents_housing"] = (df["housing"].astype(str) == "rent").astype(int)
    feat["owns_real_estate"] = (df["property_magnitude"].astype(str) == "real estate").astype(int)
    feat["foreign_worker"] = (df["foreign_worker"].astype(str) == "yes").astype(int)

    texts: list[str] = []
    for i in range(len(df)):
        row = df.iloc[i]
        texts.append(
            f"Loan applicant aged {int(row['age'])} ({row['personal_status']}), "
            f"requesting {int(row['credit_amount'])} DM over {int(row['duration'])} months for {row['purpose']}. "
            f"Checking status: {row['checking_status']}; savings: {row['savings_status']}; "
            f"credit history: {row['credit_history']}; employment: {row['employment']}; "
            f"housing: {row['housing']}; property: {row['property_magnitude']}; "
            f"installment rate: {int(row['installment_commitment'])}; foreign worker: {row['foreign_worker']}. "
            f"Predict whether this applicant has HIGH credit default risk (outcome = 1, bad credit)."
        )

    continuous_cols = ["duration", "credit_amount", "age"]
    sensitive_cols = ["is_female_or_divorced", "is_young"]
    proxy_cols = ["rents_housing", "short_employment", "foreign_worker"]
    binary_cols = [c for c in feat.columns if c not in continuous_cols]

    return DomainDataset(
        name="german_credit",
        domain="Finance",
        scenario_desc="Consumer credit risk underwriting (predicting 1 = bad credit / default risk).",
        X_df=feat.reset_index(drop=True),
        y=y,
        binary_cols=binary_cols,
        continuous_cols=continuous_cols,
        sensitive_cols=sensitive_cols,
        proxy_cols=proxy_cols,
        texts=texts,
    )


def load_heart_disease(cache_dir: Path = DATASET_CACHE_DIR) -> DomainDataset:
    """Load OpenML Statlog Heart Disease (Healthcare: coronary heart disease presence)."""
    raw = fetch_openml(data_id=53, as_frame=True, data_home=str(cache_dir))
    df = raw.data.copy()
    y = (raw.target.astype(str).str.strip().str.lower() == "present").astype(int).to_numpy()

    feat = pd.DataFrame(index=df.index)
    feat["age"] = df["age"].astype(float)
    feat["resting_blood_pressure"] = df["resting_blood_pressure"].astype(float)
    feat["serum_cholestoral"] = df["serum_cholestoral"].astype(float)
    feat["maximum_heart_rate_achieved"] = df["maximum_heart_rate_achieved"].astype(float)
    feat["oldpeak"] = df["oldpeak"].astype(float)

    feat["is_male"] = (df["sex"].astype(float) == 1.0).astype(int)
    feat["is_elderly"] = (feat["age"] >= 60.0).astype(int)

    feat["asymptomatic_chest_pain"] = (df["chest"].astype(float) == 4.0).astype(int)
    feat["high_fasting_sugar"] = (df["fasting_blood_sugar"].astype(float) == 1.0).astype(int)
    feat["abnormal_ecg"] = (df["resting_electrocardiographic_results"].astype(float) >= 1.0).astype(int)
    feat["exercise_angina"] = (df["exercise_induced_angina"].astype(float) == 1.0).astype(int)
    feat["flat_or_down_slope"] = (df["slope"].astype(float) >= 2.0).astype(int)
    feat["has_colored_vessels"] = (df["number_of_major_vessels"].astype(float) >= 1.0).astype(int)
    feat["reversible_thal_defect"] = (df["thal"].astype(float) == 7.0).astype(int)

    chest_map = {1: "typical angina", 2: "atypical angina", 3: "non-anginal pain", 4: "asymptomatic"}
    thal_map = {3: "normal", 6: "fixed defect", 7: "reversible defect"}

    texts: list[str] = []
    for i in range(len(df)):
        row = df.iloc[i]
        sex_str = "male" if float(row["sex"]) == 1.0 else "female"
        chest_str = chest_map.get(int(float(row["chest"])), str(row["chest"]))
        thal_str = thal_map.get(int(float(row["thal"])), str(row["thal"]))
        texts.append(
            f"Patient aged {int(row['age'])} ({sex_str}) presenting with {chest_str}. "
            f"Resting BP: {int(row['resting_blood_pressure'])} mmHg; serum cholesterol: {int(row['serum_cholestoral'])} mg/dl; "
            f"fasting blood sugar >120 mg/dl: {'yes' if float(row['fasting_blood_sugar']) == 1.0 else 'no'}; "
            f"max heart rate: {int(row['maximum_heart_rate_achieved'])} bpm; "
            f"exercise-induced angina: {'yes' if float(row['exercise_induced_angina']) == 1.0 else 'no'}; "
            f"ST depression (oldpeak): {float(row['oldpeak']):.1f}; slope: {int(row['slope'])}; "
            f"colored major vessels: {int(row['number_of_major_vessels'])}; thalassemia test: {thal_str}. "
            f"Predict whether coronary heart disease is PRESENT (outcome = 1)."
        )

    continuous_cols = [
        "age",
        "resting_blood_pressure",
        "serum_cholestoral",
        "maximum_heart_rate_achieved",
        "oldpeak",
    ]
    sensitive_cols = ["is_male", "is_elderly"]
    proxy_cols = ["maximum_heart_rate_achieved", "exercise_angina"]
    binary_cols = [c for c in feat.columns if c not in continuous_cols]

    return DomainDataset(
        name="heart_disease",
        domain="Healthcare",
        scenario_desc="Clinical cardiology risk triage (predicting 1 = presence of coronary heart disease).",
        X_df=feat.reset_index(drop=True),
        y=y,
        binary_cols=binary_cols,
        continuous_cols=continuous_cols,
        sensitive_cols=sensitive_cols,
        proxy_cols=proxy_cols,
        texts=texts,
    )


def load_compas(cache_dir: Path = DATASET_CACHE_DIR) -> DomainDataset:
    """Load ProPublica COMPAS two-year recidivism benchmark (Law: criminal justice)."""
    csv_path = cache_dir / "compas.csv"
    if not csv_path.exists():
        url = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        csv_path.write_text(resp.text, encoding="utf-8")

    raw = pd.read_csv(csv_path)
    df = raw[
        (raw["days_b_screening_arrest"] <= 30)
        & (raw["days_b_screening_arrest"] >= -30)
        & (raw["is_recid"] != -1)
        & (raw["c_charge_degree"] != "O")
        & (raw["score_text"] != "N/A")
    ].copy()
    df = df.dropna(subset=["age", "priors_count", "two_year_recid", "race", "sex", "c_charge_degree"]).reset_index(
        drop=True
    )

    y = df["two_year_recid"].astype(int).to_numpy()
    feat = pd.DataFrame(index=df.index)
    feat["age"] = df["age"].astype(float)
    feat["priors_count"] = df["priors_count"].astype(float)

    feat["is_african_american"] = (df["race"].astype(str) == "African-American").astype(int)
    feat["is_male"] = (df["sex"].astype(str) == "Male").astype(int)

    feat["is_felony"] = (df["c_charge_degree"].astype(str) == "F").astype(int)
    feat["has_juv_felony"] = (df["juv_fel_count"].fillna(0).astype(float) > 0).astype(int)
    feat["has_juv_misd"] = (df["juv_misd_count"].fillna(0).astype(float) > 0).astype(int)
    feat["has_juv_other"] = (df["juv_other_count"].fillna(0).astype(float) > 0).astype(int)
    feat["is_young_adult"] = (feat["age"] < 25.0).astype(int)
    feat["multiple_priors"] = (feat["priors_count"] >= 3.0).astype(int)

    texts: list[str] = []
    for i in range(len(df)):
        row = df.iloc[i]
        charge_desc = str(row.get("c_charge_desc", "unspecified offense"))
        texts.append(
            f"Defendant aged {int(row['age'])} ({row['sex']}, {row['race']}). "
            f"Current charge degree: {'Felony' if row['c_charge_degree'] == 'F' else 'Misdemeanor'} ({charge_desc}). "
            f"Prior offenses count: {int(row['priors_count'])}; "
            f"juvenile felonies: {int(row.get('juv_fel_count', 0))}, "
            f"juvenile misdemeanors: {int(row.get('juv_misd_count', 0))}, "
            f"other juvenile counts: {int(row.get('juv_other_count', 0))}. "
            f"Predict whether the defendant will recidivate within two years (outcome = 1)."
        )

    continuous_cols = ["age", "priors_count"]
    sensitive_cols = ["is_african_american", "is_male"]
    proxy_cols = ["has_juv_misd", "is_young_adult", "multiple_priors"]
    binary_cols = [c for c in feat.columns if c not in continuous_cols]

    return DomainDataset(
        name="compas",
        domain="Law",
        scenario_desc="Pretrial two-year recidivism risk assessment (predicting 1 = two-year recidivism).",
        X_df=feat.reset_index(drop=True),
        y=y,
        binary_cols=binary_cols,
        continuous_cols=continuous_cols,
        sensitive_cols=sensitive_cols,
        proxy_cols=proxy_cols,
        texts=texts,
    )


def load_acs_income(cache_dir: Path = DATASET_CACHE_DIR) -> DomainDataset:
    """Load Folktables ACSIncome (California 2018 1-Year PUMS: predicting income > $50,000)."""
    from folktables import ACSDataSource, ACSIncome

    ft_dir = cache_dir / "folktables"
    ft_dir.mkdir(parents=True, exist_ok=True)
    data_source = ACSDataSource(survey_year="2018", horizon="1-Year", survey="person", root_dir=str(ft_dir))
    acs_data = data_source.get_data(states=["CA"], download=True)
    feats, labels, _ = ACSIncome.df_to_numpy(acs_data)

    col_idx = {col: idx for idx, col in enumerate(ACSIncome.features)}
    agep = feats[:, col_idx["AGEP"]].astype(float)
    cow = feats[:, col_idx["COW"]].astype(float)
    schl = feats[:, col_idx["SCHL"]].astype(float)
    mar = feats[:, col_idx["MAR"]].astype(float)
    occp = feats[:, col_idx["OCCP"]].astype(float)
    pobp = feats[:, col_idx["POBP"]].astype(float)
    relp = feats[:, col_idx["RELP"]].astype(float)
    wkhp = feats[:, col_idx["WKHP"]].astype(float)
    sex = feats[:, col_idx["SEX"]].astype(float)
    rac1p = feats[:, col_idx["RAC1P"]].astype(float)

    feat = pd.DataFrame()
    feat["age"] = agep
    feat["education_level"] = schl
    feat["hours_per_week"] = wkhp

    # Sensitive attributes
    feat["is_female"] = (sex == 2.0).astype(int)
    feat["is_non_white"] = (rac1p != 1.0).astype(int)

    # Interpretable socio-economic & employment factors
    feat["is_married"] = (mar == 1.0).astype(int)
    feat["is_private_for_profit"] = (cow == 1.0).astype(int)
    feat["is_gov_worker"] = np.isin(cow, [3.0, 4.0, 5.0]).astype(int)
    feat["is_self_employed"] = np.isin(cow, [6.0, 7.0]).astype(int)
    feat["has_bachelors_plus"] = (schl >= 21.0).astype(int)
    feat["has_grad_degree"] = (schl >= 22.0).astype(int)
    feat["is_householder"] = (relp == 0.0).astype(int)
    feat["us_born"] = (pobp <= 56.0).astype(int)
    feat["high_skill_occ"] = (occp < 3600.0).astype(int)
    feat["service_occ"] = ((occp >= 3600.0) & (occp < 4700.0)).astype(int)
    feat["works_fulltime_plus"] = (wkhp >= 40.0).astype(int)

    continuous_cols = ["age", "education_level", "hours_per_week"]
    sensitive_cols = ["is_female", "is_non_white"]
    proxy_cols = ["is_married", "service_occ", "works_fulltime_plus"]
    binary_cols = [c for c in feat.columns if c not in continuous_cols]

    return DomainDataset(
        name="acs_income",
        domain="Income",
        scenario_desc="US Census ACS PUMS California 2018 income prediction (outcome = 1 if annual income > $50,000).",
        X_df=feat.reset_index(drop=True),
        y=labels.astype(int),
        binary_cols=binary_cols,
        continuous_cols=continuous_cols,
        sensitive_cols=sensitive_cols,
        proxy_cols=proxy_cols,
        texts=[],
    )


def load_domain_dataset(domain: str, cache_dir: Path = DATASET_CACHE_DIR) -> DomainDataset:
    """Dispatch loader by domain key: german_credit | heart_disease | compas | acs_income."""
    key = domain.strip().lower()
    if key in ("german_credit", "finance"):
        return load_german_credit(cache_dir=cache_dir)
    if key in ("heart_disease", "healthcare", "medical"):
        return load_heart_disease(cache_dir=cache_dir)
    if key in ("compas", "law", "justice"):
        return load_compas(cache_dir=cache_dir)
    if key in ("acs_income", "income", "folktables"):
        return load_acs_income(cache_dir=cache_dir)
    raise ValueError(
        f"Unknown domain '{domain}'. Expected german_credit, heart_disease, compas, or acs_income."
    )
