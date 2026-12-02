"""Evaluate finding prediction on MIMIC-IV-Echo against the structured echocardiography reports.

Labels come from structured-measurement.csv.gz of MIMIC-IV-Echo 1.0.1, joined to each study through measurement_id,
so each study is scored against the report written for that echocardiogram. A blank field means "not recorded", and
each finding states how a blank is treated: it counts as negative only where blanks were checked against measured
values (AS, AR, pericardial effusion, MAC), and is unknown otherwise.

Input: a CSV of study-level predictions with a column study_id, one column per binary finding (a score, higher means
more likely present; names as in BINARY below) and one column per measurement (names as in MEASUREMENTS below, in the
units of the report after scaling). Missing columns are skipped.

Output: binary.csv (n, positives, AUROC with a 95% patient-level bootstrap interval, AP) and measurements.csv
(n, MAE, R^2), plus labels_all_studies.csv.

Usage: python eval_findings/mimic_iv_echo.py --mimic_dir <.../mimic-iv-echo/1.0.1> --preds preds.csv --out_dir out
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

AV_TAVR = {"Sapien 3", "Edwards-Sapien", "Evolut", "CoreValve", "Lotus"}
AV_PROSTHESIS = AV_TAVR | {"Bioprosthesis", "Bileaflet mechanical", "Mechanical", "AVR homograft", "Ball and Cage",
                           "Other prosthesis"}
AV_TRILEAFLET = {"Mild thickened (3)", "Nl (3 leaflets)", "Mod thickened (3)", "three AV leaflets"}
AV_NATIVE = AV_TRILEAFLET | {"Mild thickened (?#)", "Nl (?# leaflets)", "Mod thickened", "Severe thickened",
                             "Unicuspid", "Bicuspid", "Bicuspid, mod thickened", "Bicuspid thin, mobile",
                             "Bileaflet, mild thickened", "Quadricuspid thickened", "Unicuspid/thickened",
                             "can't determine # AV leaflets"}
MV_DEVICE = {"Bioprosthesis", "Mechanical", "MitraClip", "Annular ring"}


def grade(col, pos, neg, blank="nan"):
    """1 for pos, 0 for neg, NaN otherwise. Values are stripped, so 'Severe ' and 'Severe' are one value."""
    s = col.str.strip()
    y = pd.Series(np.nan, index=s.index, dtype=float)
    y[s.isin(pos)] = 1
    y[s.isin(neg)] = 0
    if blank == "neg":
        y[s.isna()] = 0
    return y


def ef_target(w):
    """Point EF: lvef (midpoint if a range of <=5), biplane, then 3D. 'EF >= X' (upper = 100) is a bound, not a point."""
    n = lambda c: pd.to_numeric(w[c], errors="coerce")
    lo, up = n("lvef"), n("lvef_upper")
    bound = (up - lo) > 20
    point = lo.where(~(up - lo).between(1, 5), (lo + up) / 2).mask(bound)
    point = point.fillna(n("biplane_lvef").where(lo.isna())).fillna(n("lvef_3d").where(lo.isna()))
    return point, lo.where(bound)


def build_labels(w):
    n = lambda c: pd.to_numeric(w[c], errors="coerce")
    L = {}
    leaf = w.av_leaflets.str.strip()
    native, prosth = leaf.isin(AV_NATIVE), leaf.isin(AV_PROSTHESIS)

    # AS: native valves only. A blank is negative unless the velocity contradicts it
    sev = {"Mod (1.0-1.5cm2)", "Severe (<1.0cm2)", "Severe (<0.6cm2/m2)", "Very severe (>5m/s;>60mmHg)",
           "Low flow/low gradient severe"}
    none = {"None, incr vel high output", "None, incr grad from AR/stroke vol"}
    as_mod = grade(w.aortic_stenosis, sev, none | {"Mild (>1.5cm2)", "Minimal"}, "neg")
    as_any = grade(w.aortic_stenosis, sev | {"Mild (>1.5cm2)"}, none, "neg")
    high = w.aortic_stenosis.isna() & (n("av_pk_vel") >= 3)
    L["AS moderate+"] = as_mod.where(native & ~high)
    L["AS mild+"] = as_any.where(native & ~high)
    L["AV prosthesis"] = pd.Series(np.where(prosth, 1., np.where(native, 0., np.nan)), index=w.index)
    L["TAVR"] = pd.Series(np.where(leaf.isin(AV_TAVR), 1., np.where(native, 0., np.nan)), index=w.index)
    L["Bicuspid AV"] = grade(leaf, {"Bicuspid", "Bicuspid, mod thickened", "Bicuspid thin, mobile"}, AV_TRILEAFLET)

    # Regurgitation: AR is 41% filled and blanks behave as none; MR and TR are 93% filled, so a blank is unknown
    L["AR moderate+"] = grade(w.aortic_regurg, {"Mod [2+]", "Mod-severe [3+]", "Severe [4+]"},
                              {"Trace", "Trace (NL for prosthesis)", "Mild [1+]", "Mild-mod [1-2+]"}, "neg")
    L["MR moderate+"] = grade(w.mitral_regurg, {"Mod [2+]", "Moderate-severe (3+)", "Severe (4+)"},
                              {"Trivial", "Physiologic", "Mild (1+)", "Mild-moderate (1-2+)"})
    L["TR moderate+"] = grade(w.tricuspid_regurg, {"Mod [2+]", "Mod-severe [3+]", "Severe [4+]"},
                              {"Physiologic", "Trivial", "Mild [1+]", "Mild-mod [1-2+]"})

    # MS: filled 3% vs 23% by source system, so a blank counts as none only with a low gradient and no mitral device
    ms = grade(w.mitral_stenosis, {"Mild MS from MAC", "Mild (1.5-2.0cm2) Valvular", "Moderate MS from MAC",
                                   "Moderate (1.0-1.5cm2) Valvular", "Valvular - not quantified",
                                   "Severe (<1.0 cm2) Valvular", "Severe MS (<1.5 cm2) from MAC"}, {"No valvular"})
    ms[w.mitral_stenosis2.str.strip().eq("Mild MS from MAC")] = 1
    low = w.mitral_stenosis.isna() & w.mitral_stenosis2.isna() & (n("mv_mean_grad").fillna(0) < 5)
    ms[low] = 0
    L["MS mild+"] = ms.where(~w.mv_leaflets.str.strip().isin(MV_DEVICE))

    big = {"Moderate (1.0-2.0cm)", "Moderate-large", "Large (>2.0cm)"}
    small = {"Small (<1.0cm)", "Small-moderate"}
    tiny = {"Trivial", "Very small (<0.5cm)"}
    L["Effusion small+"] = grade(w.pericardial_effusion, big | small, tiny | {"Anterior fat pad"}, "neg")
    L["Effusion moderate+"] = grade(w.pericardial_effusion, big, tiny | small | {"Anterior fat pad"}, "neg")

    # Chamber size. "LA Elongated" and "Not well seen" stay unknown
    la_mild, la_mod = {"Mild LAVI (34-41ml/m2)", "Mild LAE (PLA 4.1-4.9cm)", "Dilated - no qualifier"}, \
        {"Mod LAVI (41-48ml/m2)", "Mod LAE (PLA 5.0-5.9cm)", "Severe LAVI(>48ml/m2)", "Sev LAE (PLA >=6.0cm)"}
    la_nl = {"Normal LAVI (<34ml/m2)", "Nl (PLA <4.1cm)"}
    L["LA dilated"] = grade(w.la_size, la_mild | la_mod, la_nl)
    L["LA dilated moderate+"] = grade(w.la_size, la_mod, la_nl | {"Mild LAVI (34-41ml/m2)", "Mild LAE (PLA 4.1-4.9cm)"})
    ra_mild, ra_mod = {"Mild RAE (4Ch 5.1-5.9cm)", "RAE - no qualifier"}, {"Mod RAE (4Ch 6.0-6.9cm)", "Sev RAE (4Ch >=7.0cm)"}
    L["RA dilated"] = grade(w.ra_size, ra_mild | ra_mod, {"Nl (4Ch <5.1cm)"})
    L["RA dilated moderate+"] = grade(w.ra_size, ra_mod, {"Nl (4Ch <5.1cm)", "Mild RAE (4Ch 5.1-5.9cm)"})
    rv_nl = {"Normal cavity (basal diam <4.2cm)", "RV cavity small", "NL for BSA"}
    rv_mod = {"Mod RVE (basal diam 5.0-5.9cm)", "Severe RVE (basal diam >=6.0cm)"}
    L["RV dilated"] = grade(w.rv_chamber_size, rv_mod | {"Mild RVE (basal diam 4.2-4.9cm)", "RVE (nonspecific)"}, rv_nl)
    L["RV dilated moderate+"] = grade(w.rv_chamber_size, rv_mod, rv_nl | {"Mild RVE (basal diam 4.2-4.9cm)"})
    L["RV dysfunction"] = grade(w.rv_function, {"Mild global RV hypo", "Moderate global RV hypo", "Severe global hypo",
                                                "RV function depressed", "Apical free wall hypo",
                                                "Basal RV hypo (McConnell's sign)"},
                                {"Nl RV function", "Low normal function", "Hyperdynamic"})
    lvh_mod = {"Mod symmetric LVH (1.5-1.7cm)", "Severe symmetric (>1.7cm)"}
    L["LVH"] = grade(w.lv_wall_thickness, lvh_mod | {"Mild symmetric LVH (1.1-1.4cm)", "Symmetric (no qualifiers)"},
                     {"Normal (<1.2cm)"})
    L["LVH moderate+"] = grade(w.lv_wall_thickness, lvh_mod, {"Normal (<1.2cm)", "Mild symmetric LVH (1.1-1.4cm)"})
    L["MAC"] = grade(w.mac_severity, {"Mild", "Mod MAC", "Severe"}, set(), "neg")
    # cath_wire exists in one source system only, and a blank with pacing-type septal motion may still have a lead
    lead = grade(w.cath_wire, {"Wire in RA and RV", "Cath/leade in RA/RV", "Cath/lead in RA", "Lead in RA"}, set(), "neg")
    pacing = w.cath_wire.isna() & w.septal_motion.str.contains("pacing", na=False)
    L["Pacemaker/ICD lead"] = lead.where(w.gender.notna() & ~pacing)
    L["Aortic root dilated"] = grade(w.aortic_sinus, {"Mild (3.7-4.4cm)", "Mod (4.5-5.4cm)"}, {"Nl (<3.7cm)", "Nl index"})
    L["Ascending aorta dilated"] = grade(w.ascending, {"Mild (3.5-4.4cm)", "Mod (4.5-5.4cm)", "Severe (>5.4cm)"},
                                         {"Nl (nl M<3.9;F<3.6)", "Nl index"})
    ef, bound = ef_target(w)
    full = ef.fillna(bound)  # a bound of >= 50 is enough for the thresholds below
    L["EF <50"] = (full < 50).astype(float).where(full.notna())
    L["EF <40"] = (full < 40).astype(float).where(full.notna())
    return pd.DataFrame(L), ef



BINARY = ["AS moderate+", "AS mild+", "TAVR", "Bicuspid AV", "AR moderate+", "MR moderate+", "TR moderate+", "MS mild+",
          "Effusion small+", "Effusion moderate+", "LA dilated", "LA dilated moderate+", "RA dilated",
          "RA dilated moderate+", "RV dilated", "RV dilated moderate+", "RV dysfunction", "LVH", "LVH moderate+", "MAC",
          "Pacemaker/ICD lead", "Aortic root dilated", "Ascending aorta dilated", "EF <50", "EF <40"]
# measurement -> factor that brings the report value to the units of the prediction (m/s -> cm/s)
MEASUREMENTS = {"LVEF (%)": 1, "lvedd": 1, "lvesd": 1, "septal_thickness": 1, "inf_lat_thickness": 1, "la_dimen": 1,
                "sinus_diam": 1, "ascending_diam": 1, "lvot_diam": 1, "av_pk_vel": 100, "av_mean_grad": 1,
                "av_pk_grad": 1, "tr_mmhg": 1, "tr_velocity": 100, "mv_peak_e": 100, "mv_peak_a": 100,
                "mv_peak_e_a": 1, "mv_e_decel": 1, "lvot_vti": 1, "tapse": 1, "lat_e_prime": 100, "sept_e_prime": 100}


def wide_reports(mimic_dir):
    """One row per report (measurement_id), one column per structured field. Needs about 20 GB of memory."""
    s = pd.read_csv(os.path.join(mimic_dir, "structured-measurement.csv.gz"), low_memory=False)
    return s.pivot_table(index="measurement_id", columns="measurement", values="result", aggfunc="first")


def boot_auroc(y, s, groups, B=300, seed=0):
    """Patient-level bootstrap, so repeat studies of one patient are resampled together."""
    rng = np.random.default_rng(seed)
    ids, inv_ = np.unique(groups, return_inverse=True)
    idx_of = [np.where(inv_ == i)[0] for i in range(len(ids))]
    vals = []
    for _ in range(B):
        i = np.concatenate([idx_of[k] for k in rng.integers(0, len(ids), len(ids))])
        if 0 < y[i].sum() < len(i):
            vals.append(roc_auc_score(y[i], s[i]))
    return np.percentile(vals, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mimic_dir", required=True, help="folder of MIMIC-IV-Echo 1.0.1 (echo-study-list.csv, structured-measurement.csv.gz)")
    ap.add_argument("--preds", required=True, help="study-level predictions, see the module docstring")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    st = pd.read_csv(os.path.join(args.mimic_dir, "echo-study-list.csv")).dropna(subset=["measurement_id"])
    st = st[~st.measurement_id.duplicated(keep=False)]  # a few measurement ids are shared by two studies
    w = wide_reports(args.mimic_dir)
    labels, ef = build_labels(w)
    labels = st[["study_id", "subject_id", "measurement_id"]].merge(labels, left_on="measurement_id", right_index=True)
    labels = labels.merge(ef.rename("LVEF (%)"), left_on="measurement_id", right_index=True).set_index("study_id")
    labels.to_csv(os.path.join(args.out_dir, "labels_all_studies.csv"))

    p = pd.read_csv(args.preds).groupby("study_id").mean(numeric_only=True)
    ids = sorted(set(labels.index) & set(p.index))
    lab, p = labels.loc[ids], p.loc[ids]
    print("studies with a structured report and a prediction:", len(ids), "| patients:", lab.subject_id.nunique())

    rows = []
    for f in [f for f in BINARY if f in p]:
        y = lab[f].dropna()
        s = p.loc[y.index, f]
        ok = s.notna()
        yy, ss = y[ok].values.astype(int), s[ok].values
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        lo, hi = boot_auroc(yy, ss, lab.loc[y.index[ok], "subject_id"].values) if yy.sum() >= 5 else (np.nan, np.nan)
        rows.append(dict(finding=f, n=len(yy), pos=int(yy.sum()), auroc=roc_auc_score(yy, ss), lo=lo, hi=hi,
                         ap=average_precision_score(yy, ss)))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out_dir, "binary.csv"), index=False)
    print(res.round(3).to_string(index=False))
    keep = res[res.pos >= 20]
    print(f"mean AUROC over the {len(keep)} findings with at least 20 positive studies: {keep.auroc.mean():.3f}")

    rows = []
    mid = lab.measurement_id
    for k, factor in MEASUREMENTS.items():
        if k not in p:
            continue
        y = lab[k] if k in lab else mid.map(pd.to_numeric(w[k], errors="coerce")) * factor
        y = y.dropna()
        s = p.loc[y.index, k]
        ok = s.notna()
        yy, ss = y[ok].values, s[ok].values
        if len(yy) < 2:
            continue
        rows.append(dict(measurement=k, n=len(yy), mae=np.abs(yy - ss).mean(),
                         r2=1 - ((yy - ss) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()))
    reg = pd.DataFrame(rows)
    reg.to_csv(os.path.join(args.out_dir, "measurements.csv"), index=False)
    print(reg.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
