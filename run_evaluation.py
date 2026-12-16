import os
import sys
import time
import argparse
import torch

from src.config import (
    project_dir_path,
    model_aliases,
    unquantized_model_names,
    datasets_mc,
    datasets_oe
)


def get_available_models_info():
    lines = ["Available Model Aliases and Full Names:"]
    for alias, full_name in model_aliases.items():
        is_unquantized = full_name in unquantized_model_names
        tag = "[Open-Source / Unquantized BF16 capable]" if is_unquantized else "[Proprietary API]"
        lines.append(f"  - {alias:<10} -> {full_name} {tag}")
    return "\n".join(lines)


def parse_args():
    parser = argparse.ArgumentParser(
        description = "Run evaluations on 1 model per execution (Unquantized BF16 or 4-bit Quantized)."
    )

    parser.add_argument(
        "--model", "-m",
        type = str,
        default = None,
        help = "Model alias (e.g. maistros, ministral, eurollm, krikri, qwen, plutus, gemma) or exact HuggingFace/checkpoint path."
    )

    parser.add_argument(
        "--task", "-t",
        type = str,
        choices = ["all", "mcqa", "bertscore", "oe", "stats"],
        default = "all",
        help = "Task to run: 'all' (MCQA + CulturaQA/BERTScore), 'mcqa', 'bertscore' (or 'oe'), or 'stats' (significance testing)."
    )

    parser.add_argument(
        "--quantized", "-q",
        action = "store_true",
        default = False,
        help = "If set, loads model in 4-bit quantization. By default, unquantized (bfloat16) is used."
    )

    parser.add_argument(
        "--results-dir",
        type = str,
        default = None,
        help = "Custom directory to save MCQA & OE generation results. Defaults to 'results_unquantized' (or 'results_quantized' if quantized)."
    )

    parser.add_argument(
        "--evals-dir",
        type = str,
        default = None,
        help = "Custom directory to save BERTScore evaluation CSVs. Defaults to 'evaluations_unquantized' (or 'evaluations_quantized' if quantized)."
    )

    parser.add_argument(
        "--force", "-f",
        action = "store_true",
        default = False,
        help = "Force regeneration of answers even if cached files already exist."
    )

    parser.add_argument(
        "--dataset", "-d",
        type = str,
        default = None,
        help = "Optional single dataset name or comma-separated list of datasets to run."
    )

    parser.add_argument(
        "--list-models",
        action = "store_true",
        help = "List all supported models and aliases and exit."
    )

    return parser.parse_args()


def print_environment_info():
    print("=" * 70)
    print("SYSTEM & GPU ENVIRONMENT")
    print("=" * 70)
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        bf16_ok = torch.cuda.is_bf16_supported()
        print(f"CUDA Device:     {gpu_name}")
        print(f"Total VRAM:      {vram_gb:.2f} GB")
        print(f"BF16 Supported:  {bf16_ok}")
        if vram_gb < 18.0:
            print("WARNING: Unquantized 8B/9B models require ~18-24 GB VRAM for inference.")
            print("         Unquantized 8B/9B models require a GPU with at least 24 GB VRAM.")
    else:
        print("CUDA is NOT available. Running on CPU (slow!).")
    print("=" * 70)


def main():
    args = parse_args()

    if args.list_models:
        print(get_available_models_info())
        sys.exit(0)

    if not args.model and args.task != "stats":
        print("ERROR: --model is required unless running --task stats.")
        print(get_available_models_info())
        sys.exit(1)

    print_environment_info()

    # Resolve model alias if provided
    resolved_model = args.model
    if args.model:
        model_key = args.model.strip().lower()
        if model_key in model_aliases:
            resolved_model = model_aliases[model_key]

    # Directories
    if args.results_dir is None:
        results_dir = os.path.join(
            project_dir_path,
            "results_quantized" if args.quantized else "results_unquantized"
        )
    else:
        results_dir = args.results_dir

    if args.evals_dir is None:
        evals_dir = os.path.join(
            project_dir_path,
            "evaluations_quantized" if args.quantized else "evaluations_unquantized"
        )
    else:
        evals_dir = args.evals_dir

    # Datasets
    custom_datasets = [d.strip() for d in args.dataset.split(",")] if args.dataset else None

    start_time = time.time()
    precision_str = "4-bit Quantized" if args.quantized else "Unquantized (BF16)"
    print(f"\nRUN CONFIGURATION:")
    print(f"  Target Model:   {resolved_model}")
    print(f"  Precision:      {precision_str}")
    print(f"  Task:           {args.task}")
    print(f"  Results Dir:    {results_dir}")
    print(f"  Evals Dir:      {evals_dir}")
    print(f"  Force Rerun:    {args.force}")
    print("-" * 70)

    from src.evaluate import (
        run_mcqa_experiments,
        run_bertscore_experiments,
        run_statistical_significance_tests
    )

    if args.task in ["mcqa", "all"]:
        mc_datasets = custom_datasets if custom_datasets else datasets_mc
        print(f"\n[Phase 1] Running MCQA Benchmarks on {len(mc_datasets)} datasets...")
        run_mcqa_experiments(
            model_names_to_run = [resolved_model],
            results_dir = results_dir,
            quantized = args.quantized,
            force = args.force,
            datasets = mc_datasets
        )

    if args.task in ["bertscore", "oe", "all"]:
        oe_datasets = custom_datasets if custom_datasets else datasets_oe
        print(f"\n[Phase 2] Running Open-Ended QA & BERTScore on {len(oe_datasets)} datasets...")
        run_bertscore_experiments(
            model_names_to_run = [resolved_model],
            results_dir = results_dir,
            evals_dir = evals_dir,
            quantized = args.quantized,
            force = args.force,
            datasets = oe_datasets
        )

    if args.task == "stats":
        print(f"\nRunning Statistical Significance Tests...")
        run_statistical_significance_tests()

    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print(f"EXPERIMENT RUN FINISHED SUCCESSFULLY!")
    print(f"Model:        {resolved_model}")
    print(f"Precision:    {precision_str}")
    print(f"Elapsed Time: {elapsed / 60:.2f} minutes ({elapsed:.1f}s)")
    print(f"Saved Results to: {results_dir}")
    if args.task in ["bertscore", "oe", "all"]:
        print(f"Saved Evals to:   {evals_dir}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
