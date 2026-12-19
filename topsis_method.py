import numpy as np
import pandas as pd


def calculate_topsis(df, weights, criteria_types):
    work_df = df.copy().set_index("Alternative")
    criteria_cols = list(work_df.columns)

    denominators = np.sqrt((work_df ** 2).sum(axis=0))
    normalized_df = work_df / denominators

    weighted_df = pd.DataFrame(index=work_df.index, columns=criteria_cols, dtype=float)
    for col in criteria_cols:
        weighted_df[col] = normalized_df[col] * weights[col]

    ideal_best = {}
    ideal_worst = {}
    for col in criteria_cols:
        if criteria_types[col] == "benefit":
            ideal_best[col] = weighted_df[col].max()
            ideal_worst[col] = weighted_df[col].min()
        else:
            ideal_best[col] = weighted_df[col].min()
            ideal_worst[col] = weighted_df[col].max()

    ideal_best_s = pd.Series(ideal_best)
    ideal_worst_s = pd.Series(ideal_worst)

    s_plus = np.sqrt(((weighted_df - ideal_best_s) ** 2).sum(axis=1))
    s_minus = np.sqrt(((weighted_df - ideal_worst_s) ** 2).sum(axis=1))

    total_dist = s_plus + s_minus
    with np.errstate(divide="ignore", invalid="ignore"):
        closeness = np.where(total_dist == 0, 0.5, s_minus / total_dist)

    closeness_s = pd.Series(closeness, index=work_df.index)
    # الترتيب على الدرجة المعروضة (4 أرقام) عشان يتفق مع جدول المقارنة
    closeness_display = closeness_s.round(4)
    ranks = closeness_display.rank(ascending=False, method="min").astype(int)

    results_df = pd.DataFrame({
        "Alternative": work_df.index,
        "S_Plus": s_plus.values.round(4),
        "S_Minus": s_minus.values.round(4),
        "TOPSIS_Score": closeness_s.values.round(4),
        "TOPSIS_Rank": ranks.values,
    }).sort_values(by=["TOPSIS_Rank", "TOPSIS_Score"], ascending=[True, False]).reset_index(drop=True)

    ideal_df = pd.DataFrame({
        "Criterion": criteria_cols,
        "Type": [criteria_types[c] for c in criteria_cols],
        "Ideal_Best (A+)": [round(ideal_best[c], 4) for c in criteria_cols],
        "Ideal_Worst (A-)": [round(ideal_worst[c], 4) for c in criteria_cols],
    })

    best_alternative = results_df.loc[0, "Alternative"]

    # تعادل في القمة: أي أكتر من بديل بنفس أعلى درجة
    top_score = results_df["TOPSIS_Score"].max()
    top_alternatives = results_df.loc[results_df["TOPSIS_Score"] == top_score, "Alternative"].astype(str).tolist()

    return {
        "normalized_df": normalized_df.round(4).reset_index(),
        "weighted_df": weighted_df.round(4).reset_index(),
        "ideal_df": ideal_df,
        "results_df": results_df,
        "best_alternative": best_alternative,
        "top_alternatives": top_alternatives,
        "is_tie": len(top_alternatives) > 1,
    }


if __name__ == "__main__":
    sample_df = pd.DataFrame({
        "Alternative": ["Aramex", "Bosta", "DHL Express", "Egypt Post Express"],
        "Cost (EGP)": [75.0, 55.0, 110.0, 45.0],
        "Delivery Time (Days)": [2.0, 3.0, 1.0, 5.0],
        "Service Quality (1-10)": [8.5, 7.5, 9.5, 6.0],
        "Risk Level (1-10)": [3.0, 4.0, 2.0, 7.0],
        "Coverage & Tracking (1-10)": [9.0, 8.0, 9.5, 6.5],
    })

    sample_weights = {
        "Cost (EGP)": 0.30,
        "Delivery Time (Days)": 0.25,
        "Service Quality (1-10)": 0.20,
        "Risk Level (1-10)": 0.15,
        "Coverage & Tracking (1-10)": 0.10,
    }

    sample_types = {
        "Cost (EGP)": "cost",
        "Delivery Time (Days)": "cost",
        "Service Quality (1-10)": "benefit",
        "Risk Level (1-10)": "cost",
        "Coverage & Tracking (1-10)": "benefit",
    }

    out = calculate_topsis(sample_df, sample_weights, sample_types)
    print(out["results_df"])
    print("\nBest Alternative:", out["best_alternative"])

    try:
        from pymcdm.methods import TOPSIS
        matrix = sample_df.drop(columns=["Alternative"]).to_numpy(dtype=float)
        w = np.array([sample_weights[c] for c in sample_df.columns if c != "Alternative"])
        t = np.array([1 if sample_types[c] == "benefit" else -1 for c in sample_df.columns if c != "Alternative"])
        print("\npymcdm Scores:", np.round(TOPSIS()(matrix, w, t), 4))
    except ImportError:
        print("\npymcdm is not installed.")
