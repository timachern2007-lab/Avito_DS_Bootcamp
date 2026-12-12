import csv
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "outputs"
VERTICALS = ["Goods", "Transport", "Realty", "Services"]


def clean_span(text: str) -> str:
    s = str(text).strip()
    if not s or s.upper() == "NONE":
        return "NONE"
    s = s.rstrip(",?;:!").strip()
    return s if s else "NONE"


def infer_threshold(oof_df: pd.DataFrame) -> float:
    scores = oof_df["score"].astype(float)
    pos = scores[oof_df["pred_global_th"] != "NONE"]
    neg = scores[(oof_df["pred_global_th"] == "NONE") & (oof_df["raw_pred"] != "NONE")]
    low = float(neg.max()) if len(neg) else 0.0
    high = float(pos.min()) if len(pos) else 1.0
    return 0.5 * (low + high)


def compute_metrics(verticals: np.ndarray, targets: np.ndarray, preds: np.ndarray) -> dict:
    res = {}
    for v in VERTICALS:
        mask = verticals == v
        y_t, y_p = targets[mask], preds[mask]
        has_p, has_t = y_p != "NONE", y_t != "NONE"
        exact = has_p & has_t & (y_p == y_t)
        wrong = has_p & has_t & (y_p != y_t)
        fp = has_p & (~has_t)
        fn = (~has_p) & has_t

        C, P, T = int(exact.sum()), int(has_p.sum()), int(has_t.sum())
        f1 = (2 * C) / (P + T) if (P + T) > 0 else 0.0
        res[v] = {
            "f1": round(f1, 4),
            "C": C,
            "P": P,
            "T": T,
            "wrong_span": int(wrong.sum()),
            "fp": int(fp.sum()),
            "fn": int(fn.sum()),
        }
    res["macro_f1"] = round(float(np.mean([res[v]["f1"] for v in VERTICALS])), 4)
    return res


def print_table(title: str, metrics: dict) -> None:
    print(f"\n=== {title} (Macro-F1: {metrics['macro_f1']:.4f}) ===")
    print(f"{'Vertical':<12} {'F1':>7} {'C':>6} {'P':>6} {'T':>6} {'WrongSpan':>10} {'FP':>6} {'FN':>6}")
    for v in VERTICALS:
        m = metrics[v]
        print(
            f"{v:<12} {m['f1']:>7.4f} {m['C']:>6} {m['P']:>6} {m['T']:>6} "
            f"{m['wrong_span']:>10} {m['fp']:>6} {m['fn']:>6}"
        )


def hard_preds(df: pd.DataFrame, th: float) -> np.ndarray:
    raw = [clean_span(x) for x in df["raw_pred"]]
    sc = df["score"].astype(float).values
    return np.array([p if (p != "NONE" and s >= th) else "NONE" for p, s in zip(raw, sc)], dtype=object)


def majority_vote(p_rob: np.ndarray, p_bert: np.ndarray, p_xlm: np.ndarray, allow_none_override: bool) -> np.ndarray:
    out = p_rob.copy()
    agree = p_bert == p_xlm
    if not allow_none_override:
        agree = agree & (p_bert != "NONE")
    out[agree] = p_bert[agree]
    return out


def anchor_blend_scores(
    df_rob: pd.DataFrame,
    df_bert: pd.DataFrame,
    df_xlm: pd.DataFrame,
    weights: tuple[float, float, float] = (0.50, 0.25, 0.25),
) -> tuple[np.ndarray, np.ndarray]:
    w_r, w_b, w_x = weights
    r_p, r_s = [clean_span(x) for x in df_rob["raw_pred"]], df_rob["score"].astype(float).values
    b_p, b_s = [clean_span(x) for x in df_bert["raw_pred"]], df_bert["score"].astype(float).values
    x_p, x_s = [clean_span(x) for x in df_xlm["raw_pred"]], df_xlm["score"].astype(float).values

    n = len(df_rob)
    spans = np.empty(n, dtype=object)
    scores = np.zeros(n, dtype=float)
    for i in range(n):
        acc: dict[str, float] = {}
        if r_p[i] != "NONE":
            acc[r_p[i]] = acc.get(r_p[i], 0.0) + w_r * r_s[i]
        if b_p[i] != "NONE":
            acc[b_p[i]] = acc.get(b_p[i], 0.0) + w_b * b_s[i]
        if x_p[i] != "NONE":
            acc[x_p[i]] = acc.get(x_p[i], 0.0) + w_x * x_s[i]
        if not acc:
            spans[i], scores[i] = "NONE", 0.0
        else:
            spans[i], scores[i] = max(acc.items(), key=lambda kv: kv[1])
    return spans, scores


def make_stratified_folds(df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    folds = np.zeros(len(df), dtype=int)
    strata = df["vertical"].astype(str) + "_" + (df["target"] != "NONE").astype(str)
    for _, idx in df.groupby(strata).groups.items():
        idx_arr = np.array(list(idx))
        rng.shuffle(idx_arr)
        for k, i in enumerate(idx_arr):
            folds[i] = k % n_splits
    return folds


def save_submission(chat_ids: pd.Series, preds: np.ndarray, path: Path) -> None:
    cleaned = [str(p).strip() if (pd.notna(p) and str(p).strip()) else "NONE" for p in preds]
    sub = pd.DataFrame({"chat_id": chat_ids.astype(str), "target_price": cleaned})
    assert len(sub) == len(chat_ids) and sub["chat_id"].nunique() == len(chat_ids)
    assert (sub["target_price"] == "").sum() == 0
    sub.to_csv(path, index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)
    print(f"\nСабмит сохранён в {path} ({len(sub)} строк, не-NONE: {(sub['target_price'] != 'NONE').sum()})")


def main() -> None:
    oof_rob = pd.read_csv(OUTPUT_DIR / "oof_roberta.csv", dtype={"chat_id": str}, keep_default_na=False)
    oof_bert = pd.read_csv(OUTPUT_DIR / "oof_rubert_large.csv", dtype={"chat_id": str}, keep_default_na=False)
    oof_xlm = pd.read_csv(OUTPUT_DIR / "oof_xlm_roberta.csv", dtype={"chat_id": str}, keep_default_na=False)

    oof_bert = oof_rob[["chat_id"]].merge(oof_bert, on="chat_id", how="left", validate="one_to_one")
    oof_xlm = oof_rob[["chat_id"]].merge(oof_xlm, on="chat_id", how="left", validate="one_to_one")

    verticals = oof_rob["vertical"].values
    targets = oof_rob["target"].values

    th_r, th_b, th_x = infer_threshold(oof_rob), infer_threshold(oof_bert), infer_threshold(oof_xlm)
    print(f"Пороги соло-моделей: rob={th_r:.3f}, bert={th_b:.3f}, xlm={th_x:.3f}")

    p_r = hard_preds(oof_rob, th_r)
    p_b = hard_preds(oof_bert, th_b)
    p_x = hard_preds(oof_xlm, th_x)

    # 1. Полное голосование 2-из-3 (0 параметров)
    m_vote_full = compute_metrics(verticals, targets, majority_vote(p_r, p_b, p_x, allow_none_override=True))
    print_table("Vote 2-of-3 (полное большинство, 0 параметров)", m_vote_full)

    # 2. Консервативное 2-из-3 (Bert+XLM только спасают FN / чинят спан, не обнуляют ruRoberta)
    m_vote_rescue = compute_metrics(verticals, targets, majority_vote(p_r, p_b, p_x, allow_none_override=False))
    print_table("Vote 2-of-3 (только консенсус на спан, 0 параметров)", m_vote_rescue)

    # 3. Мягкий якорь (0.50, 0.25, 0.25) с проверкой 1 параметра (порога) на 5-fold Nested CV
    val_sp, val_sc = anchor_blend_scores(oof_rob, oof_bert, oof_xlm, (0.50, 0.25, 0.25))
    folds = make_stratified_folds(oof_rob, n_splits=5, seed=42)
    nested_preds = np.empty(len(oof_rob), dtype=object)
    for f in range(5):
        tr, va = np.where(folds != f)[0], np.where(folds == f)[0]
        best_th = max(
            np.linspace(0.35, 0.55, 41),
            key=lambda t: compute_metrics(
                verticals[tr], targets[tr], np.where((val_sp[tr] != "NONE") & (val_sc[tr] >= t), val_sp[tr], "NONE")
            )["macro_f1"],
        )
        nested_preds[va] = np.where((val_sp[va] != "NONE") & (val_sc[va] >= best_th), val_sp[va], "NONE")

    m_anchor_cv = compute_metrics(verticals, targets, nested_preds)
    best_th_all = max(
        np.linspace(0.35, 0.55, 41),
        key=lambda t: compute_metrics(
            verticals, targets, np.where((val_sp != "NONE") & (val_sc >= t), val_sp, "NONE")
        )["macro_f1"],
    )
    print_table(f"Soft Anchor (0.50/0.25/0.25) Nested CV (full th={best_th_all:.3f})", m_anchor_cv)

    # Выбираем лучший метод по честной оценке и пишем сабмит
    scores_map = {
        "vote_full": m_vote_full["macro_f1"],
        "vote_rescue": m_vote_rescue["macro_f1"],
        "anchor_cv": m_anchor_cv["macro_f1"],
    }
    winner = max(scores_map, key=scores_map.get)
    print(f"\nЛучший метод: {winner} (Macro-F1={scores_map[winner]:.4f})")

    test_rob = pd.read_csv(OUTPUT_DIR / "test_roberta_raw.csv", dtype={"chat_id": str}, keep_default_na=False)
    test_bert = pd.read_csv(OUTPUT_DIR / "test_rubert_large_raw.csv", dtype={"chat_id": str}, keep_default_na=False)
    test_xlm = pd.read_csv(OUTPUT_DIR / "test_xlm_roberta_raw.csv", dtype={"chat_id": str}, keep_default_na=False)

    test_bert = test_rob[["chat_id"]].merge(test_bert, on="chat_id", how="left", validate="one_to_one")
    test_xlm = test_rob[["chat_id"]].merge(test_xlm, on="chat_id", how="left", validate="one_to_one")

    if winner == "vote_full":
        test_preds = majority_vote(hard_preds(test_rob, th_r), hard_preds(test_bert, th_b), hard_preds(test_xlm, th_x), True)
    elif winner == "vote_rescue":
        test_preds = majority_vote(hard_preds(test_rob, th_r), hard_preds(test_bert, th_b), hard_preds(test_xlm, th_x), False)
    else:
        t_sp, t_sc = anchor_blend_scores(test_rob, test_bert, test_xlm, (0.50, 0.25, 0.25))
        test_preds = np.where((t_sp != "NONE") & (t_sc >= best_th_all), t_sp, "NONE")

    save_submission(test_rob["chat_id"], test_preds, OUTPUT_DIR / "answer_vote_3.csv")


if __name__ == "__main__":
    main()