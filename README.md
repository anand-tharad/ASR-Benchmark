# ASRBench

Production-quality ASR benchmarking package for fair comparison of recognition accuracy and latency.

## Overview

ASRBench is a benchmarking tool designed to evaluate ASR models in a fair and consistent manner. It supports benchmarking one model at a time and computes comprehensive metrics including latency, real-time factor (RTF), throughput, WER, and alignment statistics.

## Features

- **Single Model Benchmarking**: Focus on one model at a time for precise measurements
- **Multiple Model Support**: NeMo Hybrid RNNT CTC BPE, IndicConformer, and SraVaani 1.0
- **Comprehensive Metrics**:
  - Latency, RTF, Throughput
  - Peak GPU memory usage
  - Word Error Rate (WER)
  - Per-utterance and corpus-level accuracy
  - Kaldi-style alignment files, generated from the actual DP traceback
- **Clean Architecture**: Modular design with single responsibility principle
  - `benchmark.py` — orchestration only
  - `models.py` — inference only
  - `evaluator.py` — DP alignment + metrics only
  - `reports.py` — formatting/writing only
- **Production Quality**: Type hints, docstrings, exception handling, and logging

## Metric Definitions

For every utterance:

```
Errors   = Substitutions + Deletions + Insertions
WER      = Errors / Reference_Words * 100
Accuracy = 100 - WER
```

Corpus-level metrics are **not** an average of per-utterance WER/Accuracy.
Instead, correct/substitutions/deletions/insertions/reference-words are
accumulated across all utterances first, and the same WER/Accuracy formulas
are applied to the totals:

```
Corpus Errors   = Total Substitutions + Total Deletions + Total Insertions
Corpus WER      = Corpus Errors / Total Reference Words * 100
Corpus Accuracy = 100 - Corpus WER
```

Note that WER (and therefore Accuracy) can be worse than "0% accuracy" when
insertions dominate a short utterance (e.g. WER > 100%), which is expected
behavior for this formula and matches standard WER conventions.

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd asrbench

# Install dependencies
pip install -r requirements.txt

# For opensource models -> use nemo_asr_env (source /home/user1/ASR/nemo_asr_env/bin/activate)
# For Anand's models -> use nemo_toolkit env (source /home/user1/ASR/anand/Speech/.venv/bin/activate)

# For IndicConformer model
python benchmark.py \
    --model_path /home/user1/ASR/models/indic_conformer_hindi_600m_final_finetuned_v5.nemo \
    --model_type indic_conformer \
    --cuts /home/user1/ASR/anand/filtered_shar2/oss/val/unshar/cuts.jsonl.gz \
    --output latency_results/model1_indic_conformer \
    --max_cuts 500 \
    --language_id hi

# For HybridRNNT model
python benchmark.py \
    --model_path /home/user1/ASR/anand/scripts/experiment/hindi_base_256_v0.1.1/hindi_base_256_v0.1.1/checkpoints/hindi_base_256_v0.1.1.nemo \
    --model_type hybrid_rnnt \
    --cuts /home/user1/ASR/anand/filtered_shar2/oss/val/unshar/cuts.jsonl.gz \
    --output latency_results/model2_hindi_base \
    --max_cuts 500

# For SraVaani 1.0 -- note --model_path is the model DIRECTORY, not a .nemo file
python benchmark.py \
    --model_path /path/to/SraVaani-1.0 \
    --model_type sravaani \
    --cuts /home/user1/ASR/anand/filtered_shar2/oss/val/unshar/cuts.jsonl.gz \
    --output latency_results/model3_sravaani \
    --max_cuts 500 \
    --dtype float16
```

## Model Types

| `--model_type` | `--model_path` points at | Framework | Notes |
|---|---|---|---|
| `hybrid_rnnt` | `.nemo` file | NeMo | |
| `indic_conformer` | `.nemo` file | NeMo | Uses `--language_id`; audio goes via a temp WAV |
| `sravaani` | model **directory** | `transformers` (remote code) | Multilingual (65 Indic languages), ignores `--language_id`; supports `--dtype float16` |

Framework imports are lazy, so an environment only needs the dependencies of
the model type it actually benchmarks. SraVaani in particular ships TorchScript
graphs and needs `transformers` + `sentencepiece` but **no `nemo_toolkit`.**

### SraVaani specifics

- The model directory must contain `config.json`, `model-asr.fp16.ts`,
  `preproc.pt`, `tokenizer.model`, and the `*_sravaani.py` remote-code modules.
  It is loaded with `trust_remote_code=True`.
- Its TorchScript graphs load lazily on first use. The wrapper forces that load
  during `load_model()`, so the ~900MB graph load is not charged to the first
  benchmarked utterance's latency.
- The shipped graphs are fp16 on disk but the model upcasts to fp32 unless
  float16 is explicitly requested. Pass `--dtype float16` to benchmark it at its
  native precision. `float16` requires a GPU; on CPU it warns and uses fp32.
- Audio is passed as a raw waveform, so the measured latency is inference only
  (no WAV encode/decode round trip).

## Output

Each run writes to `--output`:

- `results.csv` — one row per utterance (timing + WER/accuracy/alignment counts)
- `summary.csv` / `summary.json` — corpus-level metrics
- `alignment.txt` — Kaldi-style REF/HYP/OPS alignment, built from the real
  DP traceback (word-for-word aligned, `*` marks insertions/deletions)

## Roadmap (not part of this release)

CER, SER, HTML reports, confusion matrix, Triton benchmarking, streaming,
multi-model benchmarking, text normalization, JiWER cross-verification, plots.
