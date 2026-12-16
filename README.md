[![Python-Versions](https://img.shields.io/badge/python-3.13-blue.svg)]()
[![Open in HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97-Open_in_HuggingFace-orange)](https://huggingface.co/IMISLab/)
[![Software-License](https://img.shields.io/badge/License-Apache--2.0-green)](https://github.com/cmastrokostas/DemosQA/blob/main/LICENSE)

# Maistros: A Greek Large Language Model Adapted Through Knowledge Distillation From Large Reasoning Models

This repository stores the code to facilitate reproducibility for the [arxiv paper](https://arxiv.org/abs/2605.01870).  
The model (full 16-bit and 4-bit quantized versions) and dataset are hosted on [HuggingFace](https://huggingface.co/IMISLab).

<div align="center">
  <img src="images/maistros_approach.png" width="400"/>
</div>

## Installation
```bash
pip install -r requirements.txt
```

## First Time Setup
The project root path is resolved automatically in `src/config.py`.  
The processed datasets, generated answers (both 4-bit quantized and 16-bit full precision), statistical significance results, and human evaluation metrics are included for reproducibility.

* To reproduce the 4-bit experiments: `python reproduce_experiments.py`
* To evaluate a single model in full precision (BF16) or 4-bit:
  ```bash
  python run_evaluation.py --model maistros
  python run_evaluation.py --model maistros --quantized
  ```
* To run all statistical significance tests (McNemar, Wilcoxon signed-rank, and 95% bootstrap CIs):
  ```bash
  python run_significance_tests.py
  ```
* To reproduce the CulturaQA human evaluation metrics:
  ```bash
  python human_eval/compute_human_eval_metrics.py
  ```

Setting API keys via environment variables (`HF_TOKEN`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`) is only required when downloading gated models or running `overall_approach.py` (optional).

## Repository Structure
* `datasets/` — Evaluation datasets (8 MCQA benchmarks + CulturaQA).
* `results_quantized/` & `evaluations_quantized/` — Generated answers and CulturaQA BERTScores for 4-bit quantized models and proprietary API baselines.
* `results_unquantized/` & `evaluations_unquantized/` — Generated answers and CulturaQA BERTScores for full-precision (BF16) open-weights models.
* `human_eval/` — CulturaQA human evaluation ratings (`human_eval_detailed_results.csv`), summary metrics, and analysis script.

## Citation
```bibtex
@misc{
  giarelis2026maistrosgreeklargelanguage,
  title = {Maistros: A Greek Large Language Model Adapted Through Knowledge Distillation From Large Reasoning Models}, 
  author = {Nikolaos Giarelis and Charalampos Mastrokostas and Nikos Karacapilidis},
  year = {2026},
  eprint = {2605.01870},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL},
  url = {https://arxiv.org/abs/2605.01870}, 
}
```

## Contributors
* Nikolaos Giarelis (giarelis@ceid.upatras.gr)
* Charalampos Mastrokostas (cmastrokostas@ac.upatras.gr)
* Nikos Karacapilidis (karacap@upatras.gr)
