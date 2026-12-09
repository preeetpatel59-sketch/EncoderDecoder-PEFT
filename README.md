# EncoderDecoder-PEFT

**Encoder-decoder Transformers, parameter-efficient fine-tuning and cross-architecture knowledge distillation for legal summarization.**

CS-781 Legal Language Model capstone experiments. Companion project: [LexFormer](https://github.com/preeetpatel59-sketch/LexFormer).

## Architecture

```mermaid
flowchart TD
 A[Legal corpus] --> B[Encoder-decoder pretraining]
 A --> C[Decoder-only legal checkpoint]
 B --> D[Rank-64 adapters and LayerNorm tuning]
 C --> E[Additive LoRA summarization]
 B --> F[Encoder-decoder student]
 G[External LoRMA teacher targets] --> F
 F --> H[Sentence-level distillation and summarization]
```

The supplied decoder-only notebook uses additive LoRA. The distillation notebook identifies its external teacher as LoRMA; the provenance of the target file is not verified. The diagram does not imply that the supplied LoRA run generated those exact targets.

## Experiments

| Notebook | Purpose |
|---|---|
| [01](notebooks/01_encoder_decoder_pretraining.ipynb) | From-scratch pretraining, BPE, resumable training and continuation decoding |
| [02](notebooks/02_encoder_decoder_summarization.ipynb) | Encoder and decoder adapters plus LayerNorm tuning |
| [03](notebooks/03_decoder_only_lora.ipynb) | Decoder-only additive LoRA and decoding search |
| [04](notebooks/04_knowledge_distillation.ipynb) | Sentence-level teacher rewrites and gold supervision |

## Recorded results

- Encoder-decoder: 101.9M parameters; 6 encoder layers, 8 decoder layers, width 672, 12 heads, vocabulary 16,000, configured length 1,024.
- Pretraining validation loss 1.742; perplexity 5.7. Best displayed continuation BERTScore F1 0.8290.

| Summarization experiment | Recorded validation/dev BERTScore F1 |
|---|---:|
| Encoder-decoder adapters | 0.8295 |
| Decoder-only LoRA | 0.8426 |
| Distilled student | 0.8146 |
| Source-copy diagnostic in decoder-only experiment | 0.8511 |

These are saved notebook results, not a rerun or a controlled cross-model comparison. The source-copy diagnostic outperformed generated summaries in its recorded experiment. Pretraining logs include a stream interruption (ProtocolError); absence of notebook error objects does not establish a flawless run.

## Setup and reproduction

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The notebooks were written for Kaggle with GPU access and use `%%writefile` cells to create their own local modules. Run in separate working directories or sessions to avoid overwriting modules. The `src/` folders preserve the exact stage-specific extracted implementations; they are reference snapshots, not an independently installable package. Requirements are indicative and unpinned.

1. Obtain authorized access to the `Exploration-Lab/CS-781-Capstone` dataset and configure the Kaggle secret `HF_TOKEN` without committing credentials.
2. Run notebook 01 to produce `legal_encdec.pt` and `tok_encdec.json`.
3. Supply those artifacts to notebook 02. Notebook 03 separately requires the decoder-only legal checkpoint and associated resources.
4. Notebook 04 requires the encoder-decoder artifacts and `p6_teacher_pairs.json` from the intended LoRMA teacher. Verify target provenance before running.

Adjust Kaggle paths to your environment. Checkpoints, datasets, teacher targets and submission files are not bundled. Full runtime and training reproduction have not been tested. Saved outputs are retained; review them for confidential material before publication.

## Source and attribution

Original CS-781 capstone notebook code and outputs are preserved except for targeted privacy redactions if matched. Stage-specific copies of `cs.py` are retained because the pretraining version differs from the later version. No license is asserted for course materials. Keep private until course and contributor permissions are confirmed.
