import pandas as pd


def calculate_decision_matrix(df, weights, criteria_types):
    work_df = df.copy().set_index("Alternative")
    criteria_cols = list(work_df.columns)

    normalized_df = pd.DataFrame(index=work_df.index, columns=criteria_cols, dtype=float)
    for col in criteria_cols:
        col_min = work_df[col].min()
        col_max = work_df[col].max()
        if col_max == col_min:
            normalized_df[col] = 1.0
        elif criteria_types[col] == "benefit":
            normalized_df[col] = (work_df[col] - col_min) / (col_max - col_min)
        else:
            normalized_df[col] = (col_max - work_df[col]) / (col_max - col_min)

    weighted_df = pd.DataFrame(index=work_df.index, columns=criteria_cols, dtype=float)
    for col in criteria_cols:
        weighted_df[col] = normalized_df[col] * weights[col]

    scores = weighted_df.sum(axis=1)
    # الترتيب على الدرجة المعروضة (4 أرقام) عشان يتفق مع جدول المقارنة
    scores_display = scores.round(4)
    ranks = scores_display.rank(ascending=False, method="min").astype(int)

    results_df = pd.DataFrame({
        "Alternative": work_df.index,
        "DM_Score": scores.values.round(4),
        "DM_Rank": ranks.values,
    }).sort_values("DM_Rank").reset_index(drop=True)

    best_alternative = results_df.iloc[0]["Alternative"]

    # تعادل في القمة: أي أكتر من بديل بنفس أعلى درجة
    top_score = results_df["DM_Score"].max()
    top_alternatives = results_df.loc[results_df["DM_Score"] == top_score, "Alternative"].astype(str).tolist()

    return {
        "normalized_df": normalized_df.round(4).reset_index(),
        "weighted_df": weighted_df.round(4).reset_index(),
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

    output = calculate_decision_matrix(sample_df, sample_weights, sample_types)
    print(output["results_df"])
    print("Best Alternative:", output["best_alternative"])
