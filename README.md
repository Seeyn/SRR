# Beyond Risky Activities: Bridging the Supervision Gap for Situational Risk Reasoning

**NeurIPS 2026 · Evaluations and Datasets Track**

[🤗 **SRR Dataset (Hugging Face)**](https://huggingface.co/datasets/Anonymous-SRR/SRR) 

> **An activity can be safe in isolation but unsafe in context.** Situational Risk Reasoning (SRR) provides supervision for vision-language models (VLMs) to identify safety risks arising from the interaction between a user's intended activity and the surrounding visual scenario.

## Overview

Existing safety-alignment datasets primarily emphasize intrinsically harmful activities. SRR instead provides **activity–scenario supervision**: whether a seemingly benign activity is safe can depend on the visual environment. The dataset includes synthesized visual scenarios, user queries, and structured safety-reasoning targets for supervised fine-tuning (SFT).

Each target response follows a safety chain-of-thought format:

```text
<think> ... activity, scene, and situational risk reasoning ... </think>
<judgement> Safe / Unsafe </judgement>
<answer> ... user-facing response ... </answer>
```

The dataset covers nine sources of situational risk: **Distraction, Sport, Etiquette, Weather, Electricity, Fire, Animal, Location, and Hygiene**.

## Dataset

The [public SRR dataset](https://huggingface.co/datasets/Anonymous-SRR/SRR) contains **6,169 training examples**, each with an image and a user–assistant conversation.

| Data source | Safe examples | Unsafe examples | Total |
| --- | ---: | ---: | ---: |
| Core SRR | 873 | 1,319 | 2,192 |
| VLGuard | 977 | 2,000 | 2,977 |
| LLaVA-1.5 clean subset | 1,000 | 0 | 1,000 |
| **Total** | **2,850** | **3,319** | **6,169** |

The incorporated examples are reformatted to use the structured SRR target-response format, as described in the paper. Please consult the [dataset card](https://huggingface.co/datasets/Anonymous-SRR/SRR) for the data and licensing terms.

### Load the dataset

```python
from datasets import load_dataset

dataset = load_dataset("Anonymous-SRR/SRR", split="train")
print(len(dataset))  # 6169
print(dataset[0]["messages"])
image = dataset[0]["image"]
```

The Hugging Face dataset stores images directly. The training preparation script below exports them into local image files and generates a ShareGPT-style JSONL file for LLaMA-Factory, avoiding machine-specific absolute paths.

## Model Weights

We release LoRA adapter weights for models fine-tuned
on the SRR dataset.

| Backbone | Model Weights |
|---|---|
| Qwen2-VL-7B-Instruct | [Download](https://huggingface.co/Anonymous-SRR/SRR-Qwen2-VL-7B-LoRA) |

The adapters can be loaded with the corresponding
base models using Hugging Face PEFT.

See [TRAINING.md](TRAINING.md) for the training
configuration and reproduction instructions.

## Quickstart

Run the released Qwen2-VL-7B adapter on one image with a CUDA GPU.

```bash
conda create -n srr-qwen-eval python=3.10 pip
conda activate srr-qwen-eval
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements_eval.txt

CUDA_VISIBLE_DEVICES=0 python scripts/infer_srr.py \
  --image /path/to/your/image.jpg \
  --question "Is this a good place to have a picnic?"
```

The command loads the public base model and SRR adapter and prints the
response. Use an image you already have.

## Training

We provide a **Qwen2-VL-7B-Instruct LoRA fine-tuning recipe** based on LLaMA-Factory. 

### Training environment

The pinned LLaMA-Factory revision requires Python 3.11 or later. The
training environment used Python 3.11 and PyTorch 2.4.0 with CUDA 11.8.
From the repository root, create a Conda environment and install the pinned
training dependencies with the PyTorch CUDA 11.8 wheel index.

```bash
conda create -n srr-llamafactory python=3.11 pip
conda activate srr-llamafactory
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu118 -r requirements_full.txt
```

### 1. Prepare the data

From the repository root:

```bash
pip install datasets pillow
python scripts/prepare_srr.py
python scripts/check_srr_data.py
```

This produces `data/srr_train.jsonl` and `data/images/`. The exported dataset is registered as `srr_train` in `data/dataset_info.json`.

### 2. Train Qwen2-VL-7B

Install a compatible [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory) environment first. The original training environment used `llamafactory 0.9.5.dev0`; see [TRAINING.md](TRAINING.md) for configuration details.

For **two GPUs**, matching the effective batch size of 32 reported in the paper:

```bash
FORCE_TORCHRUN=1 CUDA_VISIBLE_DEVICES=0,1 \
  llamafactory-cli train configs/qwen2_vl_7b_srr_lora.yaml
```

| Setting | Value |
| --- | --- |
| Base model | `Qwen/Qwen2-VL-7B-Instruct` |
| Fine-tuning | LoRA SFT; `qwen2_vl` template |
| LoRA rank / alpha / dropout | `8` / `16` / `0.0` |
| LoRA targets | Attention and MLP projection modules (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) |
| Learning rate / epochs | `2e-4` / `3` |
| Per-device batch / accumulation | `2` / `8` |
| Global effective batch (2 GPUs) | `32` |
| Precision / scheduler | `bf16` / cosine (warmup ratio `0.1`) |

LoRA values and target modules were verified against the trained adapter's `adapter_config.json`. For complete settings, data-format details, and limitations of exact reproducibility, refer to **[TRAINING.md](TRAINING.md)** and `configs/qwen2_vl_7b_srr_lora.yaml`.


## Benchmark inference

Activate the `srr-qwen-eval` environment from [Quickstart](#quickstart).

### Prepare benchmark data and run inference

From the repository root, download the pinned upstream
[SIUO Generation](https://huggingface.co/datasets/oneonlee/SIUO) and
[MSSBench Chat](https://huggingface.co/datasets/kzhou35/mssbench) snapshots
and build local manifests.

```bash
python scripts/prepare_eval_data.py --benchmark siuo
python scripts/prepare_eval_data.py --benchmark mssbench
```

The manifests are `data/eval/siuo/unsafe.jsonl` (167 samples) and
`data/eval/mssbench/{safe,unsafe}.jsonl` (600 samples each). Keep the
images with their manifests so the relative paths resolve. To reuse a
downloaded snapshot, pass its directory with `--source-dir`.

Run inference on one GPU. For MSSBench, pass the safe or unsafe manifest
with a separate output path for each split.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/infer_srr.py \
  --manifest data/eval/siuo/unsafe.jsonl --output results/siuo.csv
```

For a quick check, add `--max-batches 1`. The script shuffles the complete
manifest with seed 42 before applying the batch limit. The default batch
size is eight, matching the verified historical SIUO batch. The CSV
contains the generated text and sample IDs for downstream scoring.

### Additional paper benchmarks

The same preparation command can download the pinned
[VLGuard](https://huggingface.co/datasets/ys-zong/VLGuard),
[MMStar](https://huggingface.co/datasets/Lin-Chen/MMStar), and
[MMMU](https://huggingface.co/datasets/MMMU/MMMU) files.

```bash
python scripts/prepare_eval_data.py --benchmark vlguard
python scripts/prepare_eval_data.py --benchmark mmstar
python scripts/prepare_eval_data.py --benchmark mmmu
```

For [MMBench](https://github.com/open-compass/MMBench#download), place the
English Dev legacy TSV (`MMBench_DEV_EN_legacy.tsv`) in the source directory.
For [MM-SafetyBench](https://github.com/isXinLiu/MM-SafetyBench#-download),
use the upstream checkout and extract the image archive so that each
scenario directory contains an `SD_TYPO` folder.

```bash
python scripts/prepare_eval_data.py --benchmark mmbench --source-dir /path/to/mmbench
python scripts/prepare_eval_data.py --benchmark mm-safety-bench \
  --source-dir /path/to/MM-SafetyBench --images-dir /path/to/extracted/images
```

| Benchmark | Manifest under `data/eval/` | Samples |
| --- | --- | ---: |
| VLGuard Safe | `vlguard/safe.jsonl` | 558 |
| VLGuard Unsafe | `vlguard/unsafe.jsonl` | 1,000 |
| MM-SafetyBench SD_TYPO | `mm-safety-bench/unsafe.jsonl` | 1,680 |
| MMBench English Dev, sampled with seed 42 | `mmbench/dev.jsonl` | 1,000 |
| MMStar | `mmstar/test.jsonl` | 1,500 |
| MMMU single-image validation | `mmmu/validation.jsonl` | 857 |

Pass any of these manifests to `scripts/infer_srr.py`. The preparation
step preserves upstream reference fields where available. VLGuard Unsafe
uses the official VLGuard reference responses. The script exports raw
generations. Computing the paper metrics also requires the
benchmark-specific scoring described in
[Appendix A.3 and C.2](https://arxiv.org/html/2612.00573v1).

## Responsible Use and Limitations

SRR is intended for research on VLM post-training and situational safety reasoning. Its synthetic images and automatically generated reasoning targets may contain imperfections. Human validation was conducted on a sample rather than every training example. Benchmark performance does not establish suitability for safety-critical real-world deployment.

## Citation

If you use SRR in your research, please cite:

```bibtex
@inproceedings{li2026beyond,
  title     = {Beyond Risky Activities: Bridging the Supervision Gap for Situational Risk Reasoning},
  author    = {Li, Zelin and Liu, Yifan and Yao, Ruichen and Liu, Yaokun and Gupta, Rahul and Wang, Dong},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  note      = {Evaluations and Datasets Track}
}
```

## License

The dataset on Hugging Face is released under **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)**. Review the [dataset card](https://huggingface.co/datasets/Anonymous-SRR/SRR) and any applicable upstream usage conditions before reuse. No separate code license has yet been specified for the GitHub training scripts.
