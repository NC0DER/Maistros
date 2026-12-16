import os
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from src.config import project_dir_path, datasets_mc, datasets_oe
from src.utils import (
    extract_letter_from_generated_answer,
    calculate_mcnemar,
    calculate_wilcoxon_signed_rank,
)


def compute_mcqa_stats(orig_df, base_df, ft_df, n_iterations=10000, random_seed=42):
    np.random.seed(random_seed)

    y_base = np.array([
        extract_letter_from_generated_answer(ans, opts)
        for ans, opts in zip(base_df["generated_answer"], orig_df["answers"])
    ])
    y_ft = np.array([
        extract_letter_from_generated_answer(ans, opts)
        for ans, opts in zip(ft_df["generated_answer"], orig_df["answers"])
    ])
    y_true = np.array(base_df["correct_answer"].to_list())

    p_value = calculate_mcnemar(orig_df, base_df, ft_df)

    acc_base = accuracy_score(y_true, y_base)
    acc_ft = accuracy_score(y_true, y_ft)
    diff = acc_ft - acc_base

    base_correct = (y_base == y_true).astype(float)
    ft_correct = (y_ft == y_true).astype(float)
    n = len(y_true)

    idx = np.random.randint(0, n, size=(n_iterations, n))
    boot_diffs = ft_correct[idx].mean(axis=1) - base_correct[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])

    return {
        "Base_Score": round(acc_base * 100, 2),
        "Target_Score": round(acc_ft * 100, 2),
        "Diff": round(diff * 100, 2),
        "CI_95_Low": round(ci_low * 100, 2),
        "CI_95_High": round(ci_high * 100, 2),
        "p_value": p_value,
        "Significant_p05": p_value < 0.05,
        "CI_Above_Zero": ci_low > 0,
    }


def compute_bertscore_stats(base_f1, ft_f1, n_iterations=10000, random_seed=42):
    np.random.seed(random_seed)
    p_value = calculate_wilcoxon_signed_rank(base_f1, ft_f1)

    mean_base = float(np.mean(base_f1))
    mean_ft = float(np.mean(ft_f1))
    diff = mean_ft - mean_base

    n = len(base_f1)
    idx = np.random.randint(0, n, size=(n_iterations, n))
    boot_diffs = ft_f1[idx].mean(axis=1) - base_f1[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])

    return {
        "Base_Score": round(mean_base * 100, 2),
        "Target_Score": round(mean_ft * 100, 2),
        "Diff": round(diff * 100, 2),
        "CI_95_Low": round(ci_low * 100, 2),
        "CI_95_High": round(ci_high * 100, 2),
        "p_value": p_value,
        "Significant_p05": p_value < 0.05,
        "CI_Above_Zero": ci_low > 0,
    }


def run_all_tests():
    res_unq = os.path.join(project_dir_path, "results_unquantized")
    eval_unq = os.path.join(project_dir_path, "evaluations_unquantized")
    res_4bit = os.path.join(project_dir_path, "results_quantized")
    eval_4bit = os.path.join(project_dir_path, "evaluations_quantized")

    # Preload original datasets
    orig_datasets = {}
    for d in datasets_mc:
        orig_datasets[d] = pd.read_csv(os.path.join(project_dir_path, "datasets", f"{d}.csv"), index_col=False)

    # =========================================================================
    # TEST SET 1: Unquantized Maistros-8B-Instruct vs 6 Unquantized Baselines
    # =========================================================================
    ft_model = "Maistros-8B-Instruct"
    baselines = [
        "mistralai_Ministral-3-8B-Instruct-2512-BF16",
        "ilsp_Llama-Krikri-8B-Instruct",
        "google_gemma-3n-E4B-it",
        "TheFinAI_plutus-8B-instruct",
        "Qwen_Qwen3-8B",
        "utter-project_EuroLLM-9B-Instruct-2512",
    ]

    rows_vs_baselines = []
    for base in baselines:
        for d in datasets_mc:
            base_df = pd.read_csv(os.path.join(res_unq, d, f"{base}-{d}.csv"), index_col=False)
            ft_df = pd.read_csv(os.path.join(res_unq, d, f"{ft_model}-{d}.csv"), index_col=False)
            stats = compute_mcqa_stats(orig_datasets[d], base_df, ft_df)
            rows_vs_baselines.append({
                "Baseline": base,
                "Target": ft_model,
                "Dataset": d,
                "Test": "McNemar (exact)",
                **stats,
            })

        for d in datasets_oe:
            base_df = pd.read_csv(os.path.join(eval_unq, d, f"{base}-{d}_evaluated.csv"), index_col=False)
            ft_df = pd.read_csv(os.path.join(eval_unq, d, f"{ft_model}-{d}_evaluated.csv"), index_col=False)
            stats = compute_bertscore_stats(
                base_df["bertscore_f1"].to_numpy(),
                ft_df["bertscore_f1"].to_numpy(),
            )
            rows_vs_baselines.append({
                "Baseline": base,
                "Target": ft_model,
                "Dataset": d,
                "Test": "Wilcoxon signed-rank",
                **stats,
            })

    df_vs_baselines = pd.DataFrame(rows_vs_baselines)
    out1 = os.path.join(project_dir_path, "significance_unquantized_maistros_vs_baselines.csv")
    df_vs_baselines.to_csv(out1, index=False, encoding="utf-8-sig")

    # =========================================================================
    # TEST SET 2: Quantization Sensitivity (4-bit vs Unquantized BF16)
    # =========================================================================
    model_pairs = [
        ("Maistros-8B-Instruct", "Maistros-8B-Instruct-4bit", "Maistros-8B-Instruct"),
        ("Ministral-3-8B-Instruct", "Ministral-3-8B-Instruct-4bit", "mistralai_Ministral-3-8B-Instruct-2512-BF16"),
        ("EuroLLM-9B-Instruct", "EuroLLM-9B-Instruct-2512-4bit", "utter-project_EuroLLM-9B-Instruct-2512"),
        ("Llama-Krikri-8B", "ilsp_Llama-Krikri-8B-Instruct", "ilsp_Llama-Krikri-8B-Instruct"),
        ("Qwen3-8B", "Qwen_Qwen3-8B", "Qwen_Qwen3-8B"),
        ("Plutus-8B", "TheFinAI_plutus-8B-instruct", "TheFinAI_plutus-8B-instruct"),
        ("Gemma-3n-E4B", "google_gemma-3n-E4B-it", "google_gemma-3n-E4B-it"),
    ]

    rows_quant = []
    for label, name_4bit, name_bf16 in model_pairs:
        for d in datasets_mc:
            p4 = os.path.join(res_4bit, d, f"{name_4bit}-{d}.csv")
            p16 = os.path.join(res_unq, d, f"{name_bf16}-{d}.csv")
            if not (os.path.exists(p4) and os.path.exists(p16)):
                continue
            df_4 = pd.read_csv(p4, index_col=False)
            df_16 = pd.read_csv(p16, index_col=False)
            stats = compute_mcqa_stats(orig_datasets[d], df_4, df_16)
            rows_quant.append({
                "Model": label,
                "Dataset": d,
                "Test": "McNemar (exact)",
                "4bit_Score": stats["Base_Score"],
                "BF16_Score": stats["Target_Score"],
                "Diff_BF16_minus_4bit": stats["Diff"],
                "CI_95_Low": stats["CI_95_Low"],
                "CI_95_High": stats["CI_95_High"],
                "p_value": stats["p_value"],
                "Significant_p05": stats["Significant_p05"],
            })

        for d in datasets_oe:
            p4 = os.path.join(eval_4bit, d, f"{name_4bit}-{d}_evaluated.csv")
            p16 = os.path.join(eval_unq, d, f"{name_bf16}-{d}_evaluated.csv")
            if not (os.path.exists(p4) and os.path.exists(p16)):
                continue
            df_4 = pd.read_csv(p4, index_col=False)
            df_16 = pd.read_csv(p16, index_col=False)
            stats = compute_bertscore_stats(
                df_4["bertscore_f1"].to_numpy(),
                df_16["bertscore_f1"].to_numpy(),
            )
            rows_quant.append({
                "Model": label,
                "Dataset": d,
                "Test": "Wilcoxon signed-rank",
                "4bit_Score": stats["Base_Score"],
                "BF16_Score": stats["Target_Score"],
                "Diff_BF16_minus_4bit": stats["Diff"],
                "CI_95_Low": stats["CI_95_Low"],
                "CI_95_High": stats["CI_95_High"],
                "p_value": stats["p_value"],
                "Significant_p05": stats["Significant_p05"],
            })

    df_quant = pd.DataFrame(rows_quant)
    out2 = os.path.join(project_dir_path, "significance_4bit_vs_bf16.csv")
    df_quant.to_csv(out2, index=False, encoding="utf-8-sig")

    print("=== SAVED ===")
    print(out1)
    print(out2)
    print("\n=== Maistros-8B-Instruct (BF16) vs Ministral-3-8B-Instruct (BF16) ===")
    sub = df_vs_baselines[df_vs_baselines["Baseline"] == "mistralai_Ministral-3-8B-Instruct-2512-BF16"]
    print(sub[["Dataset", "Base_Score", "Target_Score", "Diff", "CI_95_Low", "CI_95_High", "p_value", "Significant_p05"]].to_string(index=False))

    print("\n=== Summary: Significant wins of Maistros (BF16) vs each Baseline (p < 0.05 & Diff > 0) ===")
    for base in baselines:
        s = df_vs_baselines[df_vs_baselines["Baseline"] == base]
        wins = ((s["Significant_p05"]) & (s["Diff"] > 0)).sum()
        losses = ((s["Significant_p05"]) & (s["Diff"] < 0)).sum()
        ties = (~s["Significant_p05"]).sum()
        print(f"  vs {base:<45} | Sig Wins: {wins}/9 | Sig Losses: {losses}/9 | Not Sig: {ties}/9")

    print("\n=== Summary: BF16 vs 4-bit per Model (McNemar/Wilcoxon p < 0.05) ===")
    for label, _, _ in model_pairs:
        s = df_quant[df_quant["Model"] == label]
        mc = s[s["Dataset"] != "CulturaQA"]
        oe = s[s["Dataset"] == "CulturaQA"]
        avg_diff_mc = mc["Diff_BF16_minus_4bit"].mean()
        sig_up = ((s["Significant_p05"]) & (s["Diff_BF16_minus_4bit"] > 0)).sum()
        sig_dn = ((s["Significant_p05"]) & (s["Diff_BF16_minus_4bit"] < 0)).sum()
        oe_diff = oe["Diff_BF16_minus_4bit"].values[0] if len(oe) else 0
        oe_p = oe["p_value"].values[0] if len(oe) else 1.0
        print(f"  {label:<25} | Avg MCQA Δ(BF16-4bit): {avg_diff_mc:+.2f}% | Sig Better: {sig_up}/9 | Sig Worse: {sig_dn}/9 | CulturaQA Δ: {oe_diff:+.2f} (p={oe_p:.4f})")


if __name__ == "__main__":
    run_all_tests()
