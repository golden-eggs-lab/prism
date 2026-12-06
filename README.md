# Prism: Private Relational Data Synthesis with Language Models

This repository contains the codebase for our research on differentially private (DP) relational data synthesis using large language models (LLMs).

**Paper:** [Prism: Private Relational Data Synthesis with Language Models](https://dl.acm.org/doi/abs/10.1145/3802102) (SIGMOD 2026)

---

## Abstract

Organizations increasingly rely on relational data containing sensitive personal information for downstream tasks. A common approach is to release synthetic data as a privacy-preserving substitute, typically by learning a generative model and sampling from it. Differential privacy (DP) provides a formal guarantee of data privacy, and existing data synthesis systems aim to balance its inherent trade-off between data privacy and task utility. The advent of pretrained large language models (LLMs) has reshaped this trade-off landscape: on the utility side, LLMs possess stronger representational capabilities and encode extensive prior knowledge that does not consume the privacy budget, leading to improved task utility; on the other hand, enforcing differential privacy for LLM-based relational data synthesis introduces new technical challenges.

We present Prism, an end-to-end framework for differentially private relational data synthesis using LLMs. Instead of perturbing model gradients, Prism privatizes the knowledge transfer from an ensemble of teacher LLMs to a student LLM as the generative model through differentially private output aggregation. We introduce three key innovations in the aggregation mechanism to address LLM-specific challenges, including 1) token pruning with tries to minimize teacher queries and hence the privacy cost; 2) a data-dependent DP mechanism that adaptively scales noise for efficient budget use; and 3) probabilistic sampling with threshold filtering to reduce bias and preserve diversity. Extensive empirical results across ten experiments show that Prism achieves substantially higher predictive utility than seven state-of-the-art methods under the same privacy budget.

---

## System Overview

![System Overview](./figures/overview.png)

---

## Hardware Requirements

Prism requires NVIDIA GPUs with CUDA. The experiments in the paper were run on 8 NVIDIA A100 GPUs.

---

## Setup

We use `conda` for dependency management. Run:

```bash
conda env create -f environment.yml
conda activate Prism
```

---

## Data Preparation

The five datasets used in the paper are located in `./data`:

| Dataset | File | Rows |
|---|---|---|
| Abalone | `data/abalone.csv` | 4,177 |
| Tax | `data/tax.csv` | 29,999 |
| Adult | `data/adult.csv` | 32,561 |
| Cardio | `data/cardio.csv` | 70,000 |
| Diabetes | `data/diabetes.csv` | 236,378 |

Select a dataset with `dataset_name` (`abalone`, `tax`, `adult`, `cardio`, or `diabetes`). A 100-row sample of Adult, `test_data/adult_100.csv` (`dataset_name=adult_100`), is used by `run.bash` for a quick test.

Data paths and metadata are set in:

```
./metadata.py
```

---

## Training and Generation

Use the bash script to run the pipeline:

```bash
bash run.bash
```

Set up your own parameters:

```
num_teachers=1800
dataset_name=adult
teacher_epochs=300
student_epochs=300
min_noise_multiplier=80
max_noise_multiplier=130
```

---

## Results

Synthetic data is generated at:

```
./exp/{dataset_name}/{model_name}_teacher{teacher_number}_teacherEpochs{teacher_epochs}/data/{dataset_name}_syn.csv
```

Each run outputs synthesized datasets under the experiment directory based on your configuration.

---

## Evaluation

`evaluate.py` trains 9 classifiers on the synthetic data, tests them on the real data, and reports F1, accuracy, recall, precision, AUROC, and AUPRC (Section 7.1 of the paper):

```bash
python evaluate.py --dataset_name adult --syn prism:<path to adult_syn.csv> true:data/adult.csv
```

---

## Project Structure

```
Prism/
├── data/                       # Datasets used in the paper
├── test_data/                  # Sample dataset
├── metadata.py                 # Metadata setup
├── evaluate.py                 # Evaluation
├── fine-tune.py                # Fine-tuning student model
├── train.py                    # Training teacher models
├── trienode.py                 # Build trie
├── sample.py                   # Sample generation pipeline
├── prism.py                    # Main logic
├── privacy_accounting.py       # DP accounting logic
├── run.bash                    # Shell script for complete run
├── environment.yml             # Conda environment spec
└── README.md                   # Project readme
```

## Citation

If you find this work useful, please cite our paper ([ACM DL](https://dl.acm.org/doi/abs/10.1145/3802102)):

```bibtex
@article{guan2026prism,
  author    = {Guan, Guohui and Ge, Chang},
  title     = {Prism: Private Relational Data Synthesis with Language Models},
  journal   = {Proceedings of the ACM on Management of Data},
  volume    = {4},
  number    = {3},
  articleno = {225},
  year      = {2026},
  doi       = {10.1145/3802102},
  url       = {https://dl.acm.org/doi/abs/10.1145/3802102}
}
```

---

## Acknowledgments

Thanks to [dp-transformers](https://github.com/microsoft/dp-transformers) for foundational resources and ideas adapted into this work.
