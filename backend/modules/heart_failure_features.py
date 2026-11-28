"""Heart-failure feature recipe adapted from the supplied reference workflow."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


_REQUIRED = (
    "age", "bmi", "systolic_bp", "diastolic_bp", "heart_rate", "lvef",
    "serum_creatinine", "serum_sodium", "platelet_count", "nt_probnp",
    "diabetes", "hypertension", "anemia", "smoking",
)


def _numeric_inputs(frame):
    missing = set(_REQUIRED).difference(frame)
    if missing:
        raise ValueError("Heart failure recipe requires: " + ", ".join(sorted(missing)))
    return frame.loc[:, list(_REQUIRED)].apply(pd.to_numeric, errors="raise").astype(float)


def _row_features(d):
    d = d.copy()
    # LOG TRANSFORMS (match original naming: log_systolic, log_diastolic, etc.)
    d['log_nt_probnp'] = np.log1p(d['nt_probnp'])
    d['log_creatinine'] = np.log1p(d['serum_creatinine'])
    d['log_platelet'] = np.log1p(d['platelet_count'])
    d['log_heart_rate'] = np.log1p(d['heart_rate'])
    d['log_age'] = np.log1p(d['age'])
    d['log_bmi'] = np.log1p(d['bmi'])
    d['log_sodium'] = np.log1p(d['serum_sodium'])
    d['log_systolic'] = np.log1p(d['systolic_bp'])
    d['log_diastolic'] = np.log1p(d['diastolic_bp'])

    # CLINICAL RATIOS & INDICES
    d['pulse_pressure'] = d['systolic_bp'] - d['diastolic_bp']
    d['map'] = d['diastolic_bp'] + d['pulse_pressure'] / 3
    d['bp_ratio'] = d['systolic_bp'] / (d['diastolic_bp'] + 1e-6)
    d['hr_per_bpm'] = d['heart_rate'] / 60.0
    d['pp_per_map'] = d['pulse_pressure'] / (d['map'] + 1e-6)

    # LVEF FEATURES (strongest predictor, corr=-0.527)
    for thresh in [30, 35, 40, 45, 50, 55, 60]:
        d[f'lvef_lt{thresh}'] = (d['lvef'] < thresh).astype(int)
    d['lvef_sq'] = d['lvef'] ** 2
    d['lvef_cubed'] = d['lvef'] ** 3
    d['lvef_quad'] = d['lvef'] ** 4
    d['inv_lvef'] = 1 / (d['lvef'] + 1e-6)
    d['lvef_sqrt'] = np.sqrt(d['lvef'])
    d['lvef_log'] = np.log1p(d['lvef'])

    # NT-proBNP INTERACTIONS
    d['lvef_x_log_ntprobnp'] = d['lvef'] * d['log_nt_probnp']
    d['age_x_log_ntprobnp'] = d['age'] * d['log_nt_probnp']
    d['creat_x_log_ntprobnp'] = d['log_creatinine'] * d['log_nt_probnp']
    d['ntprobnp_per_lvef'] = d['nt_probnp'] / (d['lvef'] + 1e-6)
    d['ntprobnp_x_age'] = d['nt_probnp'] * d['age']
    d['log_ntprobnp_sq'] = d['log_nt_probnp'] ** 2
    d['log_ntprobnp_cubed'] = d['log_nt_probnp'] ** 3

    # CREATININE FEATURES
    d['log_creat_sq'] = d['log_creatinine'] ** 2
    d['lvef_x_log_creat'] = d['lvef'] * d['log_creatinine']
    d['age_x_log_creat'] = d['age'] * d['log_creatinine']
    d['creat_per_lvef'] = d['serum_creatinine'] / (d['lvef'] + 1e-6)
    d['creat_x_age'] = d['serum_creatinine'] * d['age']

    # PLATELET FEATURES
    d['platelet_sq'] = d['platelet_count'] ** 2
    d['platelet_log'] = np.log1p(d['platelet_count'])
    for thresh in [50, 100, 150, 200, 250]:
        d[f'platelet_lt{thresh}'] = (d['platelet_count'] < thresh).astype(int)

    # SODIUM FEATURES
    for thresh in [125, 130, 135, 140, 145]:
        d[f'sodium_lt{thresh}'] = (d['serum_sodium'] < thresh).astype(int)
    d['sodium_sq'] = d['serum_sodium'] ** 2
    d['sodium_per_lvef'] = d['serum_sodium'] / (d['lvef'] + 1e-6)

    # BMI FEATURES
    d['bmi_sq'] = d['bmi'] ** 2
    d['bmi_cubed'] = d['bmi'] ** 3
    for thresh in [18.5, 25, 30, 35, 40]:
        d[f'bmi_ge{int(thresh*10)}'] = (d['bmi'] >= thresh).astype(int)
    d['bmi_x_age'] = d['bmi'] * d['age']

    # AGE FEATURES
    d['age_sq'] = d['age'] ** 2
    d['age_cubed'] = d['age'] ** 3
    for thresh in [50, 55, 60, 65, 70, 75, 80, 85]:
        d[f'age_ge{thresh}'] = (d['age'] >= thresh).astype(int)
    d['age_per_lvef'] = d['age'] / (d['lvef'] + 1e-6)

    # COMORBIDITY INDICES
    d['comorbidity_count'] = d['diabetes'] + d['hypertension'] + d['anemia'] + d['smoking']
    d['comorbidity_sq'] = d['comorbidity_count'] ** 2
    for c1, c2 in [('diabetes','hypertension'),('diabetes','anemia'),
                   ('hypertension','anemia'),('diabetes','smoking'),('hypertension','smoking')]:
        d[f'has_{c1}_{c2}'] = (d[c1].eq(1) & d[c2].eq(1)).astype(int)
    for c in ['diabetes','hypertension','anemia','smoking']:
        d[f'age_x_{c}'] = d['age'] * d[c]
    d['age_x_comorbidity'] = d['age'] * d['comorbidity_count']

    # INTERACTION TERMS (match original naming)
    d['systolic_x_age'] = d['systolic_bp'] * d['age']
    d['hr_x_age'] = d['heart_rate'] * d['age']
    d['bmi_x_age'] = d['bmi'] * d['age']
    d['creat_x_age'] = d['serum_creatinine'] * d['age']
    d['sodium_x_age'] = d['serum_sodium'] * d['age']
    d['platelet_x_age'] = d['platelet_count'] * d['age']
    d['systolic_x_diastolic'] = d['systolic_bp'] * d['diastolic_bp']
    d['pulse_pressure_x_age'] = d['pulse_pressure'] * d['age']
    d['map_x_age'] = d['map'] * d['age']

    # CLINICAL RISK SCORES (match original order)
    d['chads2_vasc'] = ((d['age'] >= 65).astype(int) + (d['age'] >= 75).astype(int)
                        + d['hypertension'] + d['diabetes'])

    return d.drop(columns=list(_REQUIRED))


class HeartFailureFeatures(TransformerMixin, BaseEstimator):
    """Make raw clinical predictors and fit aggregate statistics on training rows only."""

    def fit(self, X, y=None):
        inputs = _numeric_inputs(X)
        self.nt_probnp_thresholds_ = inputs["nt_probnp"].quantile([0.75, 0.9]).to_numpy()
        columns = ["systolic_bp", "heart_rate"]
        self.centers_ = inputs[columns].mean()
        self.scales_ = inputs[columns].std() + 1e-6
        return self

    def transform(self, X):
        check_is_fitted(self, "centers_")
        inputs = _numeric_inputs(X)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            derived = _row_features(inputs)
            for name, threshold in zip(("high_ntprobnp", "very_high_ntprobnp"), self.nt_probnp_thresholds_):
                derived[name] = inputs["nt_probnp"].gt(threshold).astype(float).where(inputs["nt_probnp"].notna())
            derived["bp_skew"] = (inputs["systolic_bp"] - self.centers_["systolic_bp"]) / self.scales_["systolic_bp"]
            derived["hr_skew"] = (inputs["heart_rate"] - self.centers_["heart_rate"]) / self.scales_["heart_rate"]
        collisions = X.columns.intersection(derived.columns)
        if len(collisions):
            raise ValueError("Select the raw input table for the heart failure recipe.")
        return pd.concat([X, derived.replace([np.inf, -np.inf], np.nan)], axis=1)
