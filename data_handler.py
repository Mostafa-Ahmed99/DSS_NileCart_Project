import pandas as pd


def get_default_data():
    company_name = "NileCart E-Commerce"
    problem_desc = "Selecting the best shipping partner to reduce costs, improve delivery speed and service quality, and lower shipment risk."
    df = pd.DataFrame({
        "Alternative": ["Aramex", "Bosta", "DHL Express", "Egypt Post Express"],
        "Cost (EGP)": [75.0, 55.0, 110.0, 45.0],
        "Delivery Time (Days)": [2.0, 3.0, 1.0, 5.0],
        "Service Quality (1-10)": [8.5, 7.5, 9.5, 6.0],
        "Risk Level (1-10)": [3.0, 4.0, 2.0, 7.0],
        "Coverage & Tracking (1-10)": [9.0, 8.0, 9.5, 6.5],
    })
    criteria_types = {
        "Cost (EGP)": "cost",
        "Delivery Time (Days)": "cost",
        "Service Quality (1-10)": "benefit",
        "Risk Level (1-10)": "cost",
        "Coverage & Tracking (1-10)": "benefit",
    }
    weights = {
        "Cost (EGP)": 0.30,
        "Delivery Time (Days)": 0.25,
        "Service Quality (1-10)": 0.20,
        "Risk Level (1-10)": 0.15,
        "Coverage & Tracking (1-10)": 0.10,
    }
    return company_name, problem_desc, df, weights, criteria_types


def validate_inputs(df, weights, criteria_types, check_topsis=True):
    """Validate the table, the weights and the criteria types.

    check_topsis=False skips the all-zero-column rule, because only the TOPSIS
    vector normalization divides by the column norm; the Decision Matrix handles
    an all-zero column fine.
    """
    errors = []
    if df is None or len(df) < 2:
        errors.append("Please enter at least 2 alternatives.")
        return False, errors
    if "Alternative" not in df.columns:
        errors.append("The table must include an 'Alternative' column.")
        return False, errors
    if df["Alternative"].isna().any() or (df["Alternative"].astype(str).str.strip() == "").any():
        errors.append("Every alternative must have a name.")
    if df["Alternative"].duplicated().any():
        errors.append("Alternative names must be unique.")
    criteria_cols = [c for c in df.columns if c != "Alternative"]
    if len(criteria_cols) < 2:
        errors.append("Please include at least 2 criteria.")
    non_positive = []
    for col in criteria_cols:
        if df[col].isna().any():
            errors.append(f"Column '{col}' contains empty values.")
        elif (df[col] <= 0).any():
            bad = df.loc[df[col] <= 0, ["Alternative", col]]
            where = ", ".join(f"{str(a)} = {float(v):g}" for a, v in bad.itertuples(index=False))
            non_positive.append(f"{col} ({where})")
    if non_positive:
        # رسالة واحدة بالخانات الغلط كلها: العمود، والبديل، والقيمة
        errors.append(
            "Every value in the data table must be greater than zero. "
            "Zero and negative values are not allowed in: " + "; ".join(non_positive) + "."
        )
    weight_values = [weights.get(c, 0.0) for c in criteria_cols]
    if any(w < 0 for w in weight_values):
        errors.append("Weights cannot be negative.")
    total_weight = sum(weight_values)
    if abs(total_weight - 1.0) > 0.001:
        errors.append(f"Total weights = {total_weight:.2f}, but must equal 1.00.")
    missing = [c for c in criteria_cols if c not in criteria_types]
    if missing:
        errors.append("Missing criteria type for: " + ", ".join(missing))
    bad_types = [c for c, t in criteria_types.items() if str(t).strip().lower() not in ("cost", "benefit")]
    if bad_types:
        errors.append("Criteria type must be 'cost' or 'benefit' for: " + ", ".join(bad_types))
    return len(errors) == 0, errors


def _to_series(result):
    if isinstance(result, dict):
        if isinstance(result.get("results_df"), pd.DataFrame):
            return _to_series(result["results_df"])
        frames = [v for v in result.values() if isinstance(v, pd.DataFrame)]
        if len(frames) == 1:
            return _to_series(frames[0])
        try:
            s = pd.Series(result, dtype=float)
        except (TypeError, ValueError):
            raise ValueError("A dict result must map alternative names to scores, or contain one DataFrame.")
        s.index = s.index.astype(str)
        return s
    if isinstance(result, pd.DataFrame):
        df = result.copy()
        alt_col = None
        for c in df.columns:
            if str(c).strip().lower() in ("alternative", "alternatives", "البديل"):
                alt_col = c
                break
        if alt_col is None:
            alt_col = df.columns[0]
        numeric_cols = [c for c in df.columns if c != alt_col and pd.api.types.is_numeric_dtype(df[c])]
        if not numeric_cols:
            raise ValueError("No numeric score column found in the result.")
        preferred = ("dm_score", "topsis_score", "score", "closeness", "ci", "rank_score")
        score_col = None
        for name in preferred:
            for c in numeric_cols:
                if str(c).strip().lower() == name:
                    score_col = c
                    break
            if score_col is not None:
                break
        if score_col is None:
            score_col = numeric_cols[-1] if len(numeric_cols) > 1 else numeric_cols[0]
        return pd.Series(df[score_col].astype(float).values, index=df[alt_col].astype(str).values)
    raise ValueError("Each result must be a dict of {alternative: score} or a DataFrame.")


def compare_methods(decision_matrix_result, topsis_result, higher_is_better=True):
    """Compare Decision Matrix and TOPSIS outputs.

    Accepts either the full output dicts returned by calculate_decision_matrix /
    calculate_topsis, a results DataFrame, or a plain {alternative: score} dict.
    Returns a dict: comparison_df, agreement, explanation, dm_best, topsis_best.
    """
    dm = _to_series(decision_matrix_result)
    tp = _to_series(topsis_result)
    dm_top = []
    tp_top = []
    if isinstance(decision_matrix_result, dict):
        dm_top = [str(a) for a in (decision_matrix_result.get("top_alternatives") or [])]
    if isinstance(topsis_result, dict):
        tp_top = [str(a) for a in (topsis_result.get("top_alternatives") or [])]
    alternatives = list(dict.fromkeys(list(dm.index) + list(tp.index)))
    dm = dm.reindex(alternatives)
    tp = tp.reindex(alternatives)
    ascending = not higher_is_better
    table = pd.DataFrame({
        "Alternative": alternatives,
        "DM_Score": dm.values,
        "TOPSIS_Score": tp.values,
    })
    # الترتيب بيتحسب على الدرجة المعروضة نفسها (4 أرقام)، وإلا درجتين
    # بيتقربوا لنفس الرقم بياخدوا ترتيبين مختلفين في الجدولين
    table["DM_Score"] = table["DM_Score"].astype(float).round(4)
    table["TOPSIS_Score"] = table["TOPSIS_Score"].astype(float).round(4)
    table["DM_Rank"] = table["DM_Score"].rank(ascending=ascending, method="min").astype(int)
    table["TOPSIS_Rank"] = table["TOPSIS_Score"].rank(ascending=ascending, method="min").astype(int)
    table = table.sort_values(["TOPSIS_Rank", "DM_Rank"], na_position="last").reset_index(drop=True)
    dm_best = dm.idxmax() if higher_is_better else dm.idxmin()
    tp_best = tp.idxmax() if higher_is_better else tp.idxmin()
    agreement = dm_best == tp_best
    if agreement:
        explanation = f"Both methods agree: {tp_best} is the best alternative."
    else:
        explanation = (
            f"The two methods disagree: the Decision Matrix ranks {dm_best} first, "
            f"while TOPSIS ranks {tp_best} first. TOPSIS reacts more strongly to the "
            f"gap between the best and worst value on each criterion, so re-check the "
            f"criteria weights before deciding."
        )
    tie_notes = []
    if len(dm_top) > 1:
        tie_notes.append("the Decision Matrix has a tie at the top between " + " and ".join(dm_top))
    if len(tp_top) > 1:
        tie_notes.append("TOPSIS has a tie at the top between " + " and ".join(tp_top))
    if tie_notes:
        explanation += " Note: " + "; ".join(tie_notes) + ". The scores are equal, so there is no single winner."
    return {
        "comparison_df": table,
        "agreement": agreement,
        "explanation": explanation,
        "dm_best": dm_best,
        "topsis_best": tp_best,
    }


if __name__ == "__main__":
    company_name, problem_desc, df, weights, criteria_types = get_default_data()
    valid, errors = validate_inputs(df, weights, criteria_types)
    print(f"Company: {company_name}")
    print(f"Problem: {problem_desc}")
    print(f"Rows: {len(df)}  Criteria: {len(df.columns) - 1}")
    print(f"Valid: {valid}")
    for e in errors:
        print(f" - {e}")
