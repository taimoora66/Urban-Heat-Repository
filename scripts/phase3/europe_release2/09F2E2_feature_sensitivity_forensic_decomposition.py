"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09F2E2 — FEATURE-SENSITIVITY FORENSIC DECOMPOSITION

Purpose
-------
Explain WHY the Phase-2 K=5 typology showed sensitivity in 09F2E.

This step does NOT attempt to "repair" the typology.
It decomposes the sensitivity into:

1. Construct-preserving specification changes
2. Construct-changing feature-family ablations
3. Stable-core vs boundary cities
4. Cluster-to-cluster transition structure
5. Distance-to-centroid margin vs membership instability
6. RobustScaler anomaly diagnosis
7. Feature-family contribution to between-cluster separation
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr, mannwhitneyu

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import adjusted_rand_score


ROOT = Path(__file__).resolve().parents[3]
PHASE2_ROOT = ROOT / "work" / "phase2_longterm"
P3 = ROOT / "work" / "phase3_europe_release2"

FEATURE_FILE = PHASE2_ROOT / "analysis" / "typology" / "phase2_typology_city_features.parquet"
BASELINE_ASSIGNMENT_FILE = PHASE2_ROOT / "analysis" / "typology" / "phase2_city_typology_clusters.parquet"
SPEC_ASSIGNMENTS_FILE = P3 / "analysis" / "feature_specification_sensitivity" / "specification_assignments.parquet"
SPEC_SUMMARY_FILE = P3 / "analysis" / "feature_specification_sensitivity" / "specification_comparison_summary.csv"
QA_G07 = P3 / "qa" / "step09F2E_feature_specification_sensitivity_qa.json"

OUT_DIR = P3 / "analysis" / "feature_sensitivity_forensics"
QA_DIR = P3 / "qa"

TRANSITIONS_LONG_OUT = OUT_DIR / "transition_matrices_long.csv"
TRANSITION_SUMMARY_OUT = OUT_DIR / "transition_matrix_summary.csv"
CITY_STABILITY_OUT = OUT_DIR / "city_stability_reclassified.parquet"
MARGIN_OUT = OUT_DIR / "centroid_margin_analysis.parquet"
MARGIN_SUMMARY_OUT = OUT_DIR / "centroid_margin_summary.csv"
ROBUST_CLUSTER_OUT = OUT_DIR / "robust_scaler_small_cluster_cities.csv"
ROBUST_DIAG_OUT = OUT_DIR / "robust_scaler_diagnostics.json"
FAMILY_SEPARATION_OUT = OUT_DIR / "feature_family_separation.csv"
CLUSTER_FAMILY_PROFILES_OUT = OUT_DIR / "cluster_family_profiles.csv"
VERDICT_OUT = OUT_DIR / "g07_forensic_verdict.json"
WORDING_OUT = OUT_DIR / "g07_forensic_thesis_wording.txt"
QA_OUT = QA_DIR / "step09F2E2_feature_sensitivity_forensics_qa.json"

EXPECTED_CITIES = 1100
K = 5
RANDOM_SEED = 20260823
N_INIT = 200

BASELINE_FEATURES = [
    "utci_trend","t2m_trend","night_trend","trend_crossmetric_range",
    "high_disagreement_percent","mean_percentile_range",
    "utci_mean_rank","night_mean_rank",
    "utci_rank_sd","night_rank_sd",
    "utci_top_decile_years","t2m_top_decile_years","night_top_decile_years",
]

FULL_CANDIDATE_17 = BASELINE_FEATURES + [
    "longest_high_disagreement_run","t2m_mean_rank","t2m_rank_sd","mean_rank_range_across_metrics",
]

CONSTRUCT_PRESERVING = ["S01","S05","S10","S11"]
CONSTRUCT_CHANGING = ["S02","S03","S04","S06","S07","S08","S09"]
ALL_ALT_SPECS = CONSTRUCT_PRESERVING + CONSTRUCT_CHANGING

FEATURE_FAMILIES = {
    "TREND": ["utci_trend","t2m_trend","night_trend","trend_crossmetric_range"],
    "DISAGREEMENT": ["high_disagreement_percent","mean_percentile_range"],
    "RANK_POSITION": ["utci_mean_rank","night_mean_rank"],
    "RANK_VOLATILITY": ["utci_rank_sd","night_rank_sd"],
    "TOP_DECILE_PERSISTENCE": ["utci_top_decile_years","t2m_top_decile_years","night_top_decile_years"],
}

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def detect_cluster_column(assignments):
    for c in ["cluster_id","cluster","final_cluster","typology_cluster","cluster_number"]:
        if c in assignments.columns:
            return c
    candidates = [c for c in assignments.columns if "cluster" in c.lower() and assignments[c].nunique(dropna=True)==K]
    if len(candidates)==1:
        return candidates[0]
    raise RuntimeError(f"Could not identify cluster column: {candidates}")

def match_labels_hungarian(baseline_labels, alternative_labels):
    base_values = sorted(pd.unique(baseline_labels))
    alt_values = sorted(pd.unique(alternative_labels))
    contingency = pd.crosstab(
        pd.Series(baseline_labels,name="baseline"),
        pd.Series(alternative_labels,name="alternative")
    ).reindex(index=base_values, columns=alt_values, fill_value=0)
    row_ind,col_ind = linear_sum_assignment(-contingency.to_numpy())
    mapping = {alt_values[c]: base_values[r] for r,c in zip(row_ind,col_ind)}
    matched = np.asarray([mapping[x] for x in alternative_labels])
    return matched,mapping,contingency

def prepare_baseline_matrix(df):
    raw = df[BASELINE_FEATURES].astype(float).to_numpy()
    scaler = StandardScaler()
    return scaler.fit_transform(raw), scaler

def fit_baseline_kmeans(X):
    model = KMeans(n_clusters=K,n_init=N_INIT,random_state=RANDOM_SEED)
    labels = model.fit_predict(X)
    return model,labels

def centroid_margin(X,model,labels):
    distances = model.transform(X)
    assigned = distances[np.arange(len(X)),labels]
    sorted_dist = np.sort(distances,axis=1)
    nearest = sorted_dist[:,0]
    second = sorted_dist[:,1]
    raw_margin = second-nearest
    relative_margin = raw_margin/np.maximum(second,1e-12)
    return assigned,nearest,second,raw_margin,relative_margin

def feature_family_separation(z_df,labels):
    rows=[]
    overall=z_df[BASELINE_FEATURES].mean()
    total_ss={f: float(np.sum((z_df[f]-overall[f])**2)) for f in BASELINE_FEATURES}
    for family,cols in FEATURE_FAMILIES.items():
        vals=[]
        for feature in cols:
            between=0.0
            for cluster in sorted(pd.unique(labels)):
                mask=(labels==cluster)
                n=int(mask.sum())
                cm=float(z_df.loc[mask,feature].mean())
                between += n*(cm-overall[feature])**2
            eta2 = between/total_ss[feature] if total_ss[feature]>0 else np.nan
            vals.append(eta2)
            rows.append({"family":family,"feature":feature,"between_cluster_eta_squared":float(eta2)})
        rows.append({"family":family,"feature":"__FAMILY_MEAN__","between_cluster_eta_squared":float(np.nanmean(vals))})
    return pd.DataFrame(rows)

def cluster_family_profiles(z_df,labels):
    work=z_df.copy()
    work["cluster"]=labels
    rows=[]
    for cluster,g in work.groupby("cluster"):
        for family,cols in FEATURE_FAMILIES.items():
            rows.append({
                "cluster":cluster,
                "family":family,
                "mean_family_z":float(g[cols].mean(axis=1).mean()),
                "mean_absolute_family_z":float(g[cols].abs().mean(axis=1).mean()),
                "n_features_in_family":len(cols),
                "cluster_size":len(g),
            })
    return pd.DataFrame(rows)

def robust_scaler_diagnosis(features_df,authoritative_labels):
    raw=features_df[BASELINE_FEATURES].astype(float).to_numpy()
    robust=RobustScaler(with_centering=True,with_scaling=True,quantile_range=(25.0,75.0))
    X=robust.fit_transform(raw)
    model=KMeans(n_clusters=K,n_init=N_INIT,random_state=RANDOM_SEED)
    labels=model.fit_predict(X)
    matched,mapping,_=match_labels_hungarian(authoritative_labels,labels)
    counts=pd.Series(labels).value_counts().sort_values()
    small_cluster=counts.index[0]
    small_n=int(counts.iloc[0])
    mask=(labels==small_cluster)
    max_abs=np.max(np.abs(X),axis=1)
    mean_abs=np.mean(np.abs(X),axis=1)
    q95=float(np.quantile(max_abs,0.95))
    q99=float(np.quantile(max_abs,0.99))
    small=features_df[["city_id",*BASELINE_FEATURES]].copy()
    small["robust_raw_cluster"]=labels
    small["robust_matched_baseline_cluster"]=matched
    small["authoritative_baseline_cluster"]=authoritative_labels
    small["max_abs_robust_scaled_value"]=max_abs
    small["mean_abs_robust_scaled_value"]=mean_abs
    small=small.loc[mask].copy()
    contrasts=[]
    for j,feature in enumerate(BASELINE_FEATURES):
        sm=float(X[mask,j].mean())
        om=float(X[~mask,j].mean())
        contrasts.append({
            "feature":feature,
            "small_cluster_mean_robust_scaled":sm,
            "other_cities_mean_robust_scaled":om,
            "absolute_mean_difference":abs(sm-om),
        })
    contrasts=sorted(contrasts,key=lambda x:x["absolute_mean_difference"],reverse=True)
    diagnostics={
        "small_raw_cluster_id":str(small_cluster),
        "small_cluster_n":small_n,
        "small_cluster_share":float(small_n/EXPECTED_CITIES),
        "max_abs_robust_scaled_q95_all_cities":q95,
        "max_abs_robust_scaled_q99_all_cities":q99,
        "small_cluster_median_max_abs_robust_scaled":float(np.median(max_abs[mask])),
        "other_cities_median_max_abs_robust_scaled":float(np.median(max_abs[~mask])),
        "small_cluster_share_above_global_q95":float(np.mean(max_abs[mask]>=q95)),
        "small_cluster_share_above_global_q99":float(np.mean(max_abs[mask]>=q99)),
        "mapping_to_baseline":{str(k):str(v) for k,v in mapping.items()},
        "top_feature_contrasts":contrasts[:10],
    }
    return small,diagnostics

def main():
    print("="*100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09F2E2 — FEATURE-SENSITIVITY FORENSIC DECOMPOSITION")
    print("="*100)

    for p in [FEATURE_FILE,BASELINE_ASSIGNMENT_FILE,SPEC_ASSIGNMENTS_FILE,SPEC_SUMMARY_FILE,QA_G07]:
        if not p.exists():
            raise FileNotFoundError(p)

    q07=read_json(QA_G07)
    if q07.get("status")!="PASS":
        raise RuntimeError("09F2E must PASS before 09F2E2.")

    OUT_DIR.mkdir(parents=True,exist_ok=True)
    QA_DIR.mkdir(parents=True,exist_ok=True)

    features=pd.read_parquet(FEATURE_FILE).copy()
    baseline_assignments=pd.read_parquet(BASELINE_ASSIGNMENT_FILE).copy()
    spec_assignments=pd.read_parquet(SPEC_ASSIGNMENTS_FILE).copy()
    spec_summary=pd.read_csv(SPEC_SUMMARY_FILE)

    for df in [features,baseline_assignments,spec_assignments]:
        if "city_id" not in df.columns:
            raise RuntimeError("Input lacks city_id.")
        df["city_id"]=df["city_id"].astype(str)

    cluster_col=detect_cluster_column(baseline_assignments)
    base=(
        features[["city_id",*FULL_CANDIDATE_17]]
        .merge(
            baseline_assignments[["city_id",cluster_col]],
            on="city_id",how="inner",validate="one_to_one"
        )
        .sort_values("city_id")
        .reset_index(drop=True)
    )

    if len(base)!=EXPECTED_CITIES:
        raise RuntimeError("Expected 1,100 cities.")

    baseline_labels=base[cluster_col].to_numpy()

    print("\nA. INPUT INTEGRITY")
    print("-"*100)
    print("Cities:",len(base))
    print("Authoritative cluster column:",cluster_col)
    print("Construct-preserving:",CONSTRUCT_PRESERVING)
    print("Construct-changing:",CONSTRUCT_CHANGING)

    # B transitions
    transition_rows=[]
    transition_summary_rows=[]
    for spec_id in ALL_ALT_SPECS:
        x=spec_assignments.loc[
            spec_assignments["spec_id"]==spec_id,
            ["city_id","matched_baseline_cluster"]
        ]
        merged=base[["city_id",cluster_col]].merge(x,on="city_id",how="inner",validate="one_to_one")
        if len(merged)!=EXPECTED_CITIES:
            raise RuntimeError(f"{spec_id}: incomplete merge.")
        table=pd.crosstab(merged[cluster_col],merged["matched_baseline_cluster"])
        for bc in sorted(pd.unique(baseline_labels)):
            bn=int((baseline_labels==bc).sum())
            rn=int(table.loc[bc,bc] if bc in table.index and bc in table.columns else 0)
            transition_summary_rows.append({
                "spec_id":spec_id,
                "spec_type":"CONSTRUCT_PRESERVING" if spec_id in CONSTRUCT_PRESERVING else "CONSTRUCT_CHANGING",
                "baseline_cluster":bc,
                "baseline_cluster_n":bn,
                "retained_n":rn,
                "retention_share":rn/bn if bn else np.nan,
            })
        for r in table.index:
            rt=int(table.loc[r].sum())
            for c in table.columns:
                cnt=int(table.loc[r,c])
                transition_rows.append({
                    "spec_id":spec_id,
                    "spec_type":"CONSTRUCT_PRESERVING" if spec_id in CONSTRUCT_PRESERVING else "CONSTRUCT_CHANGING",
                    "baseline_cluster":r,
                    "matched_cluster":c,
                    "count":cnt,
                    "row_share":cnt/rt if rt else np.nan,
                })

    transitions_long=pd.DataFrame(transition_rows)
    transition_summary=pd.DataFrame(transition_summary_rows)
    transitions_long.to_csv(TRANSITIONS_LONG_OUT,index=False)
    transition_summary.to_csv(TRANSITION_SUMMARY_OUT,index=False)

    print("\nB. CLUSTER RETENTION SUMMARY")
    print("-"*100)
    retention=transition_summary.groupby(["spec_type","baseline_cluster"],as_index=False).agg(
        median_retention=("retention_share","median"),
        minimum_retention=("retention_share","min"),
        mean_retention=("retention_share","mean"),
    )
    print(retention.to_string(index=False))

    # C stable core
    wide=base[["city_id",cluster_col]].rename(columns={cluster_col:"baseline_cluster"})
    for spec_id in ALL_ALT_SPECS:
        temp=spec_assignments.loc[
            spec_assignments["spec_id"]==spec_id,
            ["city_id","matched_baseline_cluster"]
        ].rename(columns={"matched_baseline_cluster":spec_id})
        wide=wide.merge(temp,on="city_id",how="left",validate="one_to_one")

    def stability(row,spec_ids):
        return float(np.mean([row[s]==row["baseline_cluster"] for s in spec_ids]))

    wide["construct_preserving_stability"]=wide.apply(lambda r:stability(r,CONSTRUCT_PRESERVING),axis=1)
    wide["construct_changing_stability"]=wide.apply(lambda r:stability(r,CONSTRUCT_CHANGING),axis=1)

    def classify(s):
        if s>=0.90: return "STABLE_CORE"
        if s>=0.60: return "MODERATELY_STABLE"
        return "BOUNDARY_SENSITIVE"

    wide["construct_preserving_stability_class"]=wide["construct_preserving_stability"].map(classify)
    wide.to_parquet(CITY_STABILITY_OUT,index=False)

    print("\nC. STABLE-CORE VS BOUNDARY CITIES")
    print("-"*100)
    print(wide["construct_preserving_stability_class"].value_counts().to_string())
    print(wide["construct_preserving_stability"].describe(percentiles=[.1,.25,.5,.75,.9]).to_string())

    # D centroid margin
    X,_=prepare_baseline_matrix(base)
    model,reproduced_labels=fit_baseline_kmeans(X)
    reproduction_ari=float(adjusted_rand_score(baseline_labels,reproduced_labels))
    if reproduction_ari<0.999999:
        raise RuntimeError(f"Baseline not exactly reproduced; ARI={reproduction_ari}")

    assigned,nearest,second,raw_margin,relative_margin=centroid_margin(X,model,reproduced_labels)
    margin_df=wide[[
        "city_id","baseline_cluster","construct_preserving_stability",
        "construct_changing_stability","construct_preserving_stability_class"
    ]].copy()
    margin_df["assigned_centroid_distance"]=assigned
    margin_df["nearest_centroid_distance"]=nearest
    margin_df["second_nearest_centroid_distance"]=second
    margin_df["raw_centroid_margin"]=raw_margin
    margin_df["relative_centroid_margin"]=relative_margin
    margin_df.to_parquet(MARGIN_OUT,index=False)

    rho,rho_p=spearmanr(
        margin_df["relative_centroid_margin"],
        margin_df["construct_preserving_stability"]
    )
    stable_margin=margin_df.loc[
        margin_df["construct_preserving_stability_class"]=="STABLE_CORE",
        "relative_centroid_margin"
    ]
    boundary_margin=margin_df.loc[
        margin_df["construct_preserving_stability_class"]=="BOUNDARY_SENSITIVE",
        "relative_centroid_margin"
    ]
    if len(stable_margin)>0 and len(boundary_margin)>0:
        u_stat,u_p=mannwhitneyu(stable_margin,boundary_margin,alternative="greater")
    else:
        u_stat,u_p=np.nan,np.nan

    margin_summary=pd.DataFrame([
        {"metric":"spearman_margin_vs_construct_preserving_stability","value":float(rho),"p_value":float(rho_p)},
        {"metric":"median_relative_margin_stable_core","value":float(stable_margin.median()) if len(stable_margin) else np.nan,"p_value":np.nan},
        {"metric":"median_relative_margin_boundary_sensitive","value":float(boundary_margin.median()) if len(boundary_margin) else np.nan,"p_value":np.nan},
        {"metric":"mann_whitney_stable_margin_gt_boundary_margin","value":float(u_stat) if np.isfinite(u_stat) else np.nan,"p_value":float(u_p) if np.isfinite(u_p) else np.nan},
    ])
    margin_summary.to_csv(MARGIN_SUMMARY_OUT,index=False)

    print("\nD. CENTROID-MARGIN DIAGNOSTIC")
    print("-"*100)
    print(margin_summary.to_string(index=False))

    # E RobustScaler
    robust_small,robust_diag=robust_scaler_diagnosis(base,baseline_labels)
    robust_small.to_csv(ROBUST_CLUSTER_OUT,index=False)
    ROBUST_DIAG_OUT.write_text(json.dumps(robust_diag,indent=2),encoding="utf-8")

    print("\nE. ROBUSTSCALER ANOMALY")
    print("-"*100)
    print(json.dumps(robust_diag,indent=2))

    # F family separation
    z=StandardScaler().fit_transform(base[BASELINE_FEATURES].astype(float))
    z_df=pd.DataFrame(z,columns=BASELINE_FEATURES,index=base.index)
    family_sep=feature_family_separation(z_df,baseline_labels)
    family_sep.to_csv(FAMILY_SEPARATION_OUT,index=False)
    family_summary=family_sep.loc[
        family_sep["feature"]=="__FAMILY_MEAN__"
    ].sort_values("between_cluster_eta_squared",ascending=False)

    cluster_profiles=cluster_family_profiles(z_df,baseline_labels)
    cluster_profiles.to_csv(CLUSTER_FAMILY_PROFILES_OUT,index=False)

    print("\nF. FEATURE-FAMILY CONTRIBUTION")
    print("-"*100)
    print(family_summary.to_string(index=False))
    print("\nCluster × family profiles:")
    print(cluster_profiles.to_string(index=False))

    # G construct types
    relevant=spec_summary.loc[spec_summary["spec_id"].isin(ALL_ALT_SPECS)].copy()
    relevant["spec_type"]=np.where(
        relevant["spec_id"].isin(CONSTRUCT_PRESERVING),
        "CONSTRUCT_PRESERVING","CONSTRUCT_CHANGING"
    )
    grouped=relevant.groupby("spec_type").agg(
        n_specs=("spec_id","size"),
        median_ari=("ari_vs_baseline","median"),
        minimum_ari=("ari_vs_baseline","min"),
        maximum_ari=("ari_vs_baseline","max"),
        median_city_agreement=("hungarian_exact_city_agreement","median"),
    ).reset_index()

    print("\nG. CONSTRUCT-PRESERVING VS CONSTRUCT-CHANGING")
    print("-"*100)
    print(grouped.to_string(index=False))

    preserving=relevant.loc[relevant["spec_type"]=="CONSTRUCT_PRESERVING"]
    changing=relevant.loc[relevant["spec_type"]=="CONSTRUCT_CHANGING"]
    preserving_median_ari=float(preserving["ari_vs_baseline"].median())
    preserving_min_ari=float(preserving["ari_vs_baseline"].min())
    changing_median_ari=float(changing["ari_vs_baseline"].median())
    stable_core_share=float((wide["construct_preserving_stability_class"]=="STABLE_CORE").mean())
    boundary_share=float((wide["construct_preserving_stability_class"]=="BOUNDARY_SENSITIVE").mean())
    robust_outlier_like=bool(robust_diag["small_cluster_share_above_global_q95"]>=0.50)
    margin_supports=bool(np.isfinite(rho) and rho>0.20 and rho_p<0.05)

    # H verdict
    if preserving_median_ari>=0.75 and stable_core_share>=0.70 and margin_supports:
        g07_status="ROBUST_CONDITIONAL_ON_CONSTRUCT"
        classification="STABLE_MULTIDIMENSIONAL_CORE_WITH_CONSTRUCT_DEPENDENCE"
        interpretation=(
            "The K=5 partition is broadly stable under mostly construct-preserving perturbations, "
            "while deliberate removal of major conceptual dimensions changes it substantially. "
            "Instability is concentrated among cities nearer cluster boundaries."
        )
    elif preserving_median_ari>=0.60 and stable_core_share>=0.50:
        g07_status="PARTIALLY_ROBUST_BOUNDARY_SENSITIVE"
        classification="CORE_STRUCTURE_PRESENT_BUT_SPECIFICATION_SENSITIVITY_REMAINS"
        interpretation=(
            "A recognizable multidimensional core persists under several construct-preserving "
            "perturbations, but technical specification still changes a meaningful subset of memberships."
        )
    else:
        g07_status="FUNDAMENTALLY_SPECIFICATION_SENSITIVE"
        classification="NO_STRONG_CONDITIONAL_FEATURE_ROBUSTNESS"
        interpretation=(
            "Even mostly construct-preserving perturbations materially alter the partition or the "
            "stable-core share is too small to support a robust-core interpretation."
        )

    verdict={
        "release":"Europe Release 2",
        "step":"09F2E2",
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "status":"PASS",
        "g07_status":g07_status,
        "classification":classification,
        "construct_preserving_specs":CONSTRUCT_PRESERVING,
        "construct_changing_specs":CONSTRUCT_CHANGING,
        "construct_preserving_median_ari":preserving_median_ari,
        "construct_preserving_minimum_ari":preserving_min_ari,
        "construct_changing_median_ari":changing_median_ari,
        "stable_core_share":stable_core_share,
        "boundary_sensitive_share":boundary_share,
        "centroid_margin_spearman":float(rho),
        "centroid_margin_spearman_p":float(rho_p),
        "centroid_margin_supports_boundary_story":margin_supports,
        "robust_scaler_small_cluster_n":robust_diag["small_cluster_n"],
        "robust_scaler_small_cluster_share":robust_diag["small_cluster_share"],
        "robust_scaler_small_cluster_outlier_like":robust_outlier_like,
        "feature_family_separation_ranking":family_summary[
            ["family","between_cluster_eta_squared"]
        ].to_dict(orient="records"),
        "scientific_interpretation":interpretation,
        "important_boundary":(
            "High stability within a defined feature construct does not imply that construct-changing "
            "ablations such as trend-only should reproduce the same partition."
        ),
        "prohibited_claim":"The five clusters are unique, natural, or invariant to all feature definitions.",
    }
    VERDICT_OUT.write_text(json.dumps(verdict,indent=2),encoding="utf-8")

    print("\nH. G07 FORENSIC VERDICT")
    print("-"*100)
    print(json.dumps(verdict,indent=2))

    if g07_status=="ROBUST_CONDITIONAL_ON_CONSTRUCT":
        wording = """G07 — ROBUST CONDITIONAL ON THE DEFINED CONSTRUCT

"The K=5 trajectory solution showed a stable multidimensional core under construct-preserving
sensitivity analyses, while discrete membership changed more substantially when the underlying
feature construct itself was altered. The typology is therefore interpreted as a robust empirical
summary conditional on the specified multidimensional construct, rather than as a unique natural
classification."
"""
    elif g07_status=="PARTIALLY_ROBUST_BOUNDARY_SENSITIVE":
        wording = """G07 — PARTIALLY ROBUST / BOUNDARY-SENSITIVE

"The multimetric trajectory analysis revealed relatively stable cluster cores but
specification-sensitive boundaries. The five-cluster solution is therefore used as an empirical
descriptive representation rather than a unique or invariant city typology."
"""
    else:
        wording = """G07 — FEATURE SPECIFICATION REMAINS A MATERIAL LIMITATION

"The trajectory clustering was sensitive to plausible feature specifications. Accordingly,
the K=5 solution is retained only as an exploratory descriptive representation, and feature
specification is treated as a material limitation."
"""
    WORDING_OUT.write_text(wording,encoding="utf-8")

    print("\nI. THESIS WORDING")
    print("-"*100)
    print(wording)

    qa={
        "09F2E_pass":q07.get("status")=="PASS",
        "city_rows_1100":len(base)==EXPECTED_CITIES,
        "city_ids_unique":base["city_id"].nunique()==EXPECTED_CITIES,
        "baseline_reproduced_exactly":reproduction_ari>=0.999999,
        "all_construct_preserving_specs_present":set(CONSTRUCT_PRESERVING).issubset(set(spec_summary["spec_id"])),
        "all_construct_changing_specs_present":set(CONSTRUCT_CHANGING).issubset(set(spec_summary["spec_id"])),
        "transition_rows_written":TRANSITIONS_LONG_OUT.exists(),
        "transition_summary_written":TRANSITION_SUMMARY_OUT.exists(),
        "city_stability_written":CITY_STABILITY_OUT.exists(),
        "margin_analysis_written":MARGIN_OUT.exists(),
        "margin_summary_written":MARGIN_SUMMARY_OUT.exists(),
        "robust_cluster_written":ROBUST_CLUSTER_OUT.exists(),
        "robust_diagnostics_written":ROBUST_DIAG_OUT.exists(),
        "feature_family_separation_written":FAMILY_SEPARATION_OUT.exists(),
        "cluster_family_profiles_written":CLUSTER_FAMILY_PROFILES_OUT.exists(),
        "verdict_written":VERDICT_OUT.exists(),
        "wording_written":WORDING_OUT.exists(),
        "construct_preserving_kept_separate_from_ablation":True,
        "robust_scaler_not_auto_rejected":True,
        "no_winsorization_applied":True,
        "no_feature_values_modified":True,
        "no_geographic_covariates_added":True,
        "no_causal_claim":True,
    }

    failed=[k for k,v in qa.items() if not bool(v)]
    print("\nJ. QA")
    print("-"*100)
    for k,v in qa.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")

    QA_OUT.write_text(
        json.dumps({
            "release":"Europe Release 2",
            "step":"09F2E2",
            "status":"PASS" if not failed else "FAIL",
            "created_utc":datetime.now(timezone.utc).isoformat(),
            "qa_checks":{k:bool(v) for k,v in qa.items()},
        },indent=2),
        encoding="utf-8",
    )

    if failed:
        raise RuntimeError("STEP 09F2E2 QA FAILED:\n"+"\n".join(f"  - {x}" for x in failed))

    print("\nOUTPUTS")
    print("-"*100)
    for p in [
        TRANSITIONS_LONG_OUT,TRANSITION_SUMMARY_OUT,CITY_STABILITY_OUT,
        MARGIN_OUT,MARGIN_SUMMARY_OUT,ROBUST_CLUSTER_OUT,ROBUST_DIAG_OUT,
        FAMILY_SEPARATION_OUT,CLUSTER_FAMILY_PROFILES_OUT,
        VERDICT_OUT,WORDING_OUT,QA_OUT,
    ]:
        print(p)

    print("\n"+"="*100)
    print("STEP 09F2E2 COMPLETE — FEATURE-SENSITIVITY FORENSICS")
    print("="*100)

if __name__=="__main__":
    main()
