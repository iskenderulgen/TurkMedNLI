# TurkMedNLI

[![Version](https://img.shields.io/badge/version-v1.1-blue.svg)](#whats-new-v11)
[![Paper](https://img.shields.io/badge/PeerJ-TurkMedNLI-6f42c1.svg)](https://peerj.com/articles/cs-2662/)
[![PhysioNet Dataset](https://img.shields.io/badge/PhysioNet-10.13026%2Fq4m6--g967-00599C.svg)](https://doi.org/10.13026/q4m6-g967)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab.svg)](https://www.python.org/downloads/)
[![PyTorch 2.14+](https://img.shields.io/badge/PyTorch-2.14%2B-ee4c2c.svg)](https://pytorch.org/)
[![Transformers 5.x](https://img.shields.io/static/v1?label=HF&message=Transformers%205.x&color=ffcc00&logo=huggingface&logoColor=yellow)](https://huggingface.co/docs/transformers/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**TurkMedNLI** adapts the English **MedNLI** clinical natural language inference dataset to Turkish. Release **v1.1** preserves the core pipeline design of the peer-reviewed **v1.0** study while upgrading the models and engineering stack: **GPT-OSS-20B** with schema-constrained JSON reasoning for abbreviation extraction and normalization, **MADLAD-400-10B** for BF16 batched Turkish translation, **Stanford Stanza** for Turkish Universal Dependencies parsing, and transformers v5 encoder fine-tuning and inference visualization.

## Table of Contents

* [Overview](#overview)
* [What's New (v1.1)](#whats-new-v11)
* [Project Structure](#project-structure)
* [Requirements](#requirements)
* [Dataset & Compliance](#dataset--compliance)
* [License](#license)
* [Citation](#citation)
* [Acknowledgments](#acknowledgments)

## Overview

**TurkMedNLI** provides an end-to-end Turkish clinical NLI adaptation pipeline that:

* **Cleans de-identification markers**, **extracts/expands clinical abbreviations** (English + Turkish), and **normalizes imperial/12-hour units** (°F→°C, lbs→kg, AM/PM→24h) via a medical-aware reasoning LLM,
* **Translates** both cleaned original and normalized English sentences to Turkish with **MADLAD-400-10B**, exporting the canonical 16-column `tur_mli_{split}_v1.jsonl` schema,
* Optionally adds **Turkish Universal Dependencies POS tags and dependency parses** via **Stanford Stanza** (`tur_mli_{split}_v1_parsed.jsonl`, 20 columns),
* Provides transformers fine-tuning, held-out test evaluation, and **single-pair inference visualization** (probability simplex + cross-attention heatmaps) for **BioAtlasBERT** and standard BERT encoders.

Labels follow standard 3-way NLI classification: **entailment**, **contradiction**, **neutral**.

## What's New (v1.1)

* **Medical-aware refinement with constrained JSON**: Uses **GPT-OSS-20B** (Unsloth) with `xgrammar` `StructuralTag` + `Pydantic` validation so the Harmony analysis channel stays unconstrained while the final channel is guaranteed valid JSON, paired with a regex fast-path that skips LLM calls when no abbreviations or convertible units are present.
* **Upgraded translation**: Uses **MADLAD-400-10B** in BF16 with deterministic 5-beam search, symmetric `ngroup` + cross-column deduplication, length-sorted batching, and canonical 16-column `tur_mli_{split}_v1.jsonl` export.
* **Turkish UD dependency parsing**: Replaces legacy spaCy parsing with GPU-batched **Stanford Stanza** (`utilities/dependency_parser.ipynb`), fixing multi-sentence head-index offsets and validating all parse trees.
* **Modern encoder training & interpretability**: Upgraded `fine_tuning/bert_fine_tuning.ipynb` to transformers v5 + evaluate with early stopping and `BioAtlasBERT` / Hugging Face BERT support, and redesigned `inference/bert_inference.ipynb` for single-pair prediction with 3-class simplex triangle and bidirectional cross-attention heatmaps.
* **Resumable, null-safe I/O**: Adds stdlib `sqlite3` ACID checkpointing across long inference/translation runs and strict JSON `null` serialization/deserialization across all pipeline stages.

## Project Structure

```
TurkMedNLI/
├── src/
│   ├── __init__.py
│   ├── data_utils.py              # Schemas, nullable JSONL I/O, SQLite checkpoint, text cleaning
│   ├── harmony_utils.py           # GPT-OSS Harmony xgrammar & Pydantic JSON parser
│   ├── medal_utils.py             # MeDAL abbreviation expansion & SFT prompt streaming
│   ├── parse_utils.py             # Stanza Turkish UD parse formatting & validation
│   └── viz_utils.py               # BioAtlasBERT/BERT attention & NLI simplex plots
├── fine_tuning/
│   ├── bert_fine_tuning.ipynb     # 3-way NLI encoder fine-tuning & test evaluation
│   └── gpt_oss_fine_tuning.ipynb  # Experimental LoRA SFT on MeDAL (Unsloth)
├── inference/
│   ├── bert_inference.ipynb       # Single-pair NLI prediction, simplex & attention plots
│   ├── gpt_oss_inference.ipynb    # Abbreviation extraction & unit normalization
│   └── madlad400_inference.ipynb  # BF16 batched EN→TR translation (16-col export)
├── utilities/
│   ├── dependency_parser.ipynb    # Stanza Turkish UD dependency parsing (20-col export)
│   ├── medal_pre_processing.ipynb # MeDAL filtering & SFT dataset preparation
│   └── prompts.yaml               # CoT inference & MeDAL SFT prompt templates
├── LICENSE
└── README.md
```

## Requirements

```
Requirements/
├── Runtime
│   ├── Python        >= 3.11.18
│   └── CUDA GPU      Ampere / Ada / Hopper (24–80 GB VRAM by stage)
├── Core
│   ├── torch         >= 2.14.1
│   ├── pandas        >= 3.1.1
│   ├── numpy         >= 2.4.6
│   ├── datasets      >= 4.8.5
│   ├── pyyaml        >= 6.0.3
│   ├── tqdm          >= 4.70.2
│   └── matplotlib    >= 3.11.2
├── GPT-OSS Inference & SFT
│   ├── unsloth       >= 2026.12.14
│   ├── xgrammar      >= 0.2.9
│   ├── pydantic      >= 2.14.4
│   └── trl           >= 1.20.0
├── MADLAD-400 & BERT
│   ├── transformers  >= 5.18.0
│   ├── accelerate    >= 1.16.0
│   ├── sentencepiece >= 0.2.3
│   ├── evaluate      >= 0.4.6
│   └── scikit-learn  >= 1.9.1
└── Dependency Parsing
    └── stanza        >= 1.15.1
```

> Install PyTorch matching your CUDA toolkit first, then install only the packages needed for the stage you plan to run.

## Dataset & Compliance

* **Source**: **MedNLI** (clinical NLI). Access requires PhysioNet credentialing, a signed **Data Use Agreement (DUA)**, and compliance with the **PhysioNet Credentialed Health Data License**.
* **Published Dataset**: **TurkMedNLI** is available on [PhysioNet](https://doi.org/10.13026/q4m6-g967) (`RRID:SCR_007345`) under the same DUA and credentialed health data license terms. This pipeline exports the canonical 16-column `tur_mli_{split}_v1.jsonl` format (or 20 columns with optional Stanza parses).
* **De-identification markers** (e.g., `[**Person Name**]`) are removed during preprocessing before LLM refinement and translation.

> **Note:** This repository does not redistribute MedNLI or clinical text. Obtain MedNLI directly from PhysioNet and follow its terms before running this pipeline.

## License

This project is licensed under the **Apache License 2.0**. See [LICENSE](LICENSE).

## Citation

If you use this dataset or pipeline, please cite both the PhysioNet dataset and the PeerJ paper:


```bibtex
@misc{Ogul2026TurkMedNLIDataset,
  author    = {İskender Ülgen Oğul and Fatih Soygazi and Belgin Ergenç Bostanoğlu},
  title     = {TurkMedNLI: A Turkish Natural Language Inference Dataset for the Clinical Domain (version 1.0.0)},
  year      = {2026},
  publisher = {PhysioNet},
  doi       = {10.13026/q4m6-g967},
  url       = {https://doi.org/10.13026/q4m6-g967}
}

@article{Ogul2025TurkMedNLI,
  title   = {TurkMedNLI: a Turkish medical natural language inference dataset through large language model based translation},
  author  = {İskender Ülgen Oğul and Fatih Soygazi and Belgin Ergenç Bostanoğlu},
  journal = {PeerJ Computer Science},
  volume  = {11},
  year    = {2025},
  doi     = {10.7717/peerj-cs.2662}
}
```

## Acknowledgments

We thank the following projects, resources, and open-source communities:

- [MedNLI Dataset](https://jgc128.github.io/mednli/) — Original MedNLI dataset on PhysioNet
- [GPT-OSS-20B](https://arxiv.org/abs/2508.10925)
- [Google MADLAD-400](https://arxiv.org/abs/2309.04662)
- [Unsloth](https://github.com/unslothai/unsloth)
- [XGrammar](https://github.com/mlc-ai/xgrammar)
- [Pydantic](https://docs.pydantic.dev/)
- [Stanford Stanza](https://stanfordnlp.github.io/stanza/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [PyTorch](https://pytorch.org/)
- [BERT](https://arxiv.org/abs/1810.04805)
- [BioBERT](https://arxiv.org/abs/1901.08746)
- [BioBERTurk](https://link.springer.com/article/10.1007/s41666-023-00140-7)
- [BERTurk](https://huggingface.co/dbmdz/bert-base-turkish-cased)
- [MeDAL Dataset](https://aclanthology.org/2020.clinicalnlp-1.15/)
