# Reproducing SRR Fine-Tuning (Qwen2-VL-7B)

This recipe documents the **user-provided LLaMA-Factory SFT configuration** for Qwen2-VL-7B-Instruct, with portable data paths. The 6,169-example SRR dataset is hosted at [Anonymous-SRR/SRR](https://huggingface.co/datasets/Anonymous-SRR/SRR). Large images, JSONL exports, and trained checkpoints are **not** committed to GitHub.

## Directory structure

```text
SRR/
├── README.md
├── TRAINING.md
├── .gitignore
├── configs/
│   └── qwen2_vl_7b_srr_lora.yaml
├── data/
│   ├── dataset_info.json             # committed
│   ├── srr_train.jsonl               # generated; gitignored
│   └── images/                       # generated; gitignored
└── scripts/
    ├── prepare_srr.py
    ├── check_srr_data.py
    └── train_qwen2_vl.sh
```

## 1. Install LLaMA-Factory

Follow the [official installation instructions](https://github.com/hiyouga/LlamaFactory). 

For data export only:

```bash
pip install datasets pillow
```

## 2. Prepare local data

From the **SRR repository root**:

```bash
python scripts/prepare_srr.py
python scripts/check_srr_data.py
```

The exporter downloads the public HF dataset, writes all messages into `data/srr_train.jsonl`, and stores images under `data/images/` using lossless PNG encoding and content-derived names. The relative path in each JSONL row is `images/<hash>.png`, which is resolved from `dataset_dir: data`.

Small smoke test (not for full training):

```bash
python scripts/prepare_srr.py --limit 10
python scripts/check_srr_data.py --expected-count 10
```

Run the full exporter again before training to replace the 10-line JSONL.

Data-source and conversion note: The attached original training JSONL uses source-machine absolute paths (e.g., COCO, VLGuard and SRR-generated image directories). These are deliberately **not** distributed. The public HF dataset has 6,169 rows with `image` and `messages` fields. To claim *bit-for-bit identical* training data, compare the HF version against the original training dataset and original image files, particularly record ordering and image decoding.

## 3. Fine-tune

From the SRR repository root, with LLaMA-Factory installed:

```bash
bash scripts/train_qwen2_vl.sh
```

Or directly:

```bash
llamafactory-cli train configs/qwen2_vl_7b_srr_lora.yaml
```

Key hyperparameters preserved from the supplied YAML:

| Setting | Value |
| --- | --- |
| Base model | `Qwen/Qwen2-VL-7B-Instruct` |
| LLaMA-Factory template | `qwen2_vl` |
| Stage / fine-tuning | `sft` / `lora` |
| Learning rate | `2e-4` |
| Cutoff length | `2048` |
| Batch size per device | `2` |
| Gradient accumulation | `8` |
| Epochs | `3` |
| Scheduler / warmup | `cosine` / `0.1` |
| Precision | `bf16` |


## Released backbone training details

The table below records the settings checked in the saved
`adapter_config.json`, `training_args.bin`, and `trainer_state.json` for
the adapters used in the paper's cross-backbone comparisons.

| Backbone | Exact base model | Released adapter | Epochs / optimizer steps |
| --- | --- | --- | --- |
| Qwen2-VL-7B-Instruct | `Qwen/Qwen2-VL-7B-Instruct` | [LoRA](https://huggingface.co/Anonymous-SRR/SRR-Qwen2-VL-7B-LoRA) | 3 / 579 |
| Qwen2.5-VL-7B-Instruct | `Qwen/Qwen2.5-VL-7B-Instruct` | [LoRA](https://huggingface.co/Anonymous-SRR/SRR-Qwen2.5-VL-7B-LoRA) | 3 / 579 |
| LLaVA-NeXT Vicuna-7B | `llava-hf/llava-v1.6-vicuna-7b-hf` | [LoRA](https://huggingface.co/Anonymous-SRR/SRR-LLaVA-NeXT-Vicuna-7B-LoRA) | 3 / 579 |

| Shared setting | Value |
| --- | --- |
| Training method | LLaMA-Factory supervised fine-tuning with LoRA |
| Precision | BF16 |
| LoRA rank / alpha / dropout | 8 / 16 / 0.0 |
| Optimizer / learning rate | AdamW (`adamw_torch`) / `2e-4` |
| Learning rate schedule / warmup ratio | Cosine / 0.1 |
| Per-device train batch / accumulation | 2 / 8 |
| Effective batch on two GPUs | 32 |
| Seed | 42 |

The exact LoRA target list for each backbone is in its adapter
configuration. The [training YAML](configs/qwen2_vl_7b_srr_lora.yaml)
above is for Qwen2-VL-7B-Instruct and uses a cutoff length of 2,048.
The cross-backbone table documents the confirmed checkpoint settings.
The [dataset generation guide](generation/README.md) covers the
construction of the SRR training examples.

## Responsible use

The publicly released SRR dataset is licensed under CC BY-NC 4.0. Refer to the dataset card and upstream source licensing/usage conditions. This recipe is for research reproducibility; performance on SRR evaluation benchmarks does not ensure safety-critical deployment readiness.
