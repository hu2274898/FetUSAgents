# FetUSAgents: Towards Reliable Fetal Ultrasound Interpretation with Multi Agent Collaboration


🎉🎉🎉 **2026.08.12** We have publicly released the pretrained checkpoints for the expert models used in FetUSAgents, including 21 expert tools and 1 key-frame selection model.


<p align="center">
  <img src="assets/pipeline.png" width="900" alt="pipeline">
</p>
<p align="center">
  <i><b>Figure 1.</b> Overview of the FetUSAgents framework. The system routes user requests to specific-task or general-task workflows, invokes task-specific Expert Agents for visual evidence acquisition, integrates tool outputs with multi-agent deliberation through DPEA, and uses retrieval-enhanced evidence consolidation to support grounded report generation, image captioning, and video summarization.</i>
</p>


## 1. Dataset and FetUS-VQA

| Task | Training Data | Test Data | VQA |
|------|---------------|-----------|-----|
| AC Estimation | [ACOUSLIC-AI](https://acouslic-ai.grand-challenge.org/overview-and-goals/) | [AC-Data](https://github.com/vahidashkani/Fast-U-Net/tree/main) | [Millimeters](FetUS-VQA/vqa_ac_estimation_mm.json) · [Pixels](FetUS-VQA/vqa_ac_estimation.json) |
| AoP Estimation | [PSFHS](https://zenodo.org/records/10969427) | [JNU-IFM](https://figshare.com/articles/dataset/JNU-IFM/14371652) | [VQA](https://github.com/hu2274898/FetUSAgents/blob/main/FetUS-VQA/vqa_aop_estimation.json) |
| Brain Sub-plane Classification | [FETAL PLANES DB](https://zenodo.org/records/3904280) | [Brain-Data](https://zenodo.org/records/14093338) | [VQA_Binary](https://github.com/hu2274898/FetUSAgents/blob/main/FetUS-VQA/vqa_brain_subplane_binary.json) & [VQA_Multi](https://github.com/hu2274898/FetUSAgents/blob/main/FetUS-VQA/vqa_brain_subplane_multi.json) |
| GA Estimation | [FETAL PLANES DB](https://zenodo.org/records/3904280) | [HC18](https://hc18.grand-challenge.org/) | [Binary](FetUS-VQA/vqa_GA_binary.json) · [Multi (week ranges)](FetUS-VQA/vqa_GA_multi.json) |
| HC Estimation | [HC18](https://hc18.grand-challenge.org/) | [African-Data](https://zenodo.org/records/7540448) | [Millimeters](FetUS-VQA/vqa_hc_estimation_mm.json) · [Pixels](FetUS-VQA/vqa_hc_estimation.json) |
| Plane Classification | [FETAL PLANES DB](https://zenodo.org/records/3904280) | [African-Data](https://zenodo.org/records/7540448) | [VQA_Binary](https://github.com/hu2274898/FetUSAgents/blob/main/FetUS-VQA/vqa_plane_binary.json) & [VQA_Multi](https://github.com/hu2274898/FetUSAgents/blob/main/FetUS-VQA/vqa_plane_multi.json)|
| Stomach Segmentation | [Abdominal Structures](https://data.mendeley.com/datasets/4gcpm9dsc3/1) | [Stomach-Data](https://zenodo.org/records/14093338) | [VQA](https://github.com/hu2274898/FetUSAgents/blob/main/FetUS-VQA/vqa_stomach_estimation.json) |

**GA Multi** uses three gestational-age ranges in weeks across 511 images. A covers
`[20, 27)` (365), B covers `[27, 33)` (102), and C covers `[33, 39)` (44).
Use `ga_range_multi` with this file. The `ga_trimester_multi` parser applies to
the [previous trimester version](https://github.com/hu2274898/FetUSAgents/blob/e7b749b1c3729c3a7abbeba6aa141ea6261147c8/FetUS-VQA/vqa_GA_multi.json).

**AC and HC** include the original pixel questions used for VQA evaluation
and converted millimeter editions for the same 187 AC and 75 HC images.
The millimeter files preserve the option order and answer letters. Each
integer pixel option is multiplied by `scale_mm_per_pixel` and rounded to
one decimal place. The continuous reference `ground_truth_mm` uses the
unrounded pixel measurement, so its rounded value can differ from the keyed option.

AC uses the reference circumference in mm divided by the manual mask perimeter
in pixels for each image. HC uses a fixed reference scale of 0.141525358863 mm
per pixel across all images. These scales are for conversion and do not
establish independent scanner calibration. The millimeter files are provided
as data conversions only. The existing AC and HC VQA tools operate in pixels.

See the [Plane Multi formatting history](FetUS-VQA/plane_multi_history.md) for the corrected question fields, affected image IDs and file checksums.

## 2. Installation
### 2.1 Clone
```bash
git clone https://github.com/<your-org>/FetUSAgents.git
cd FetUSAgents
```
### 2.2 Base environment
```bash
conda create -n fetusagents python=3.10
conda activate fetusagents
pip install -e .            # or:  pip install -r requirements.txt
pip install -r requirements-dev.txt   
```
### 2.3 Tool environments
This project relies on multiple model backends with different dependencies. In our internal setup, we use separate environments for different tool families.

Example environment groups:

fetus_base1: AoP-SAM, UPerNet, nnU-Net, GA-RadImageNet, GA-ConvNeXt

fetus_base2: FetalCLIP-based plane / sub-plane / GA tools

fetus_base3: SAMUS-based segmentation, video key-frame detection

fetus_base4: CSM HC measurement, FU-LoRA plane classification

fetus_base5: USFM-based AoP / HC tools

Example setup commands for these auxiliary environments are provided in **ENVIRONMENTS.md**. If you already have compatible research environments, you can reuse them and only set the environment variables below. If you already have compatible research environments, you can reuse them and only set the environment variables below.
## 3. Checkpoints
**The pretrained checkpoints** for all expert tools (vision models) used in FetUSAgents are **publicly available** at:https://drive.google.com/file/d/1Rwh8kTzNrabfX7bnSDn97JwmyX7cIpHe/view?usp=sharing

The weights of all tools (vision models) should be placed in the FetalAgent_ckpt/ folder.

Place the `FetalAgent_ckpt/` bundle anywhere on disk and point`paths.local.yaml` at it:

```text
/your/workspace/
├── FetUSAgents/                 # this repository 
└── FetalAgent_ckpt/             # released by me QwQ
```

Then set `fetalagent_ckpt_dir` in `configs/paths.local.yaml` — or export
`FETALAGENT_CKPT_DIR=/abs/path/to/FetalAgent_ckpt` directly.

## 4. Configuration

```bash
cp configs/paths.example.yaml configs/paths.local.yaml
$EDITOR configs/paths.local.yaml
```

Required keys (the orchestrator code is part of the package, so only
runtime paths and the LLM endpoint need filling in):

```yaml
paths:
  fetalagent_ckpt_dir: /abs/path/to/FetalAgent_ckpt
  rag_db_path:         /abs/path/to/fetal_ultrasound_knowledge_db
python_envs:
  hxt_base_python:        /abs/path/to/envs/hxt_base/bin/python
  fetalclip_python:       /abs/path/to/envs/fetalclip/bin/python
  fetalclip2_python:      /abs/path/to/envs/fetalclip2/bin/python
  experiment_aaai_python: /abs/path/to/envs/experiment_aaai/bin/python
  usfm_python:            /abs/path/to/envs/USFM/bin/python
  nnunet_predict:         /abs/path/to/envs/hxt_base/bin/nnUNetv2_predict
llm:
  openai_model:    gpt-5.1
  openai_base_url: https://api.openai.com/v1
```

- `rag_db_path` is the Chroma persist directory used by the RAG step.

- Set `OPENAI_API_KEY` via the environment (`configs/env.example` shows
the full export list).

- `paths.local.yaml` is gitignored.

## 5. Usage

### 5.1 Specific VQA — single image

```bash
python -m fetusagents \
  --query "Which anatomical plane is shown in this fetal ultrasound? (A) Fetal abdomen (B) Fetal femur (C) Fetal brain (D) Fetal thorax" \
  --input src/fetusagents/example_images/brain_thalamic/315_HC.png \
  --output_dir outputs/vqa_plane \
  --save_report
```

When omitting options, specify the task with `--task_name`. For
`brain_subplane`, the defaults match the released questions
(`A` Trans-cerebellum, `B` Trans-thalamic, `C` Trans-ventricular).

For a GA question, supply the spacing of the input image in mm per pixel.
This example uses the value for `337_HC.png` in the released GA Multi file.

```bash
PYTHONPATH=src python -m fetusagents \
  --task_name ga_range_multi \
  --input /path/to/337_HC.png \
  --query "Based on this fetal ultrasound image, which range contains the estimated gestational age?" \
  --pixel_size 0.1192 \
  --output_dir outputs/ga_range
```

The single-image Python API accepts `metadata={"pixel_size": 0.1192}`.
The CLI and API can also read a spacing such as `0.1192 mm/pixel` in the
question. Missing, invalid or conflicting spacings stop GA processing.
Add `--dry_run` to inspect the resolved options and
`tool_outputs.tool_detail.pixel_size_mm` in `result.json` without running models.

For batch evaluation, `load_vqa_dataset` reads each GA record's `pixel_size`
directly from JSON. Use `ga_range_multi` for the published GA Multi file and
`ga_trimester_binary` for GA Binary. The range tool leaves the answer unset
if its estimate falls outside the three supported intervals.

### 5.2 Open-ended image caption

```bash
python -m fetusagents \
  --query "This is a fetal head ultrasound scan; write a comprehensive caption for it." \
  --input src/fetusagents/example_images/brain_thalamic/315_HC.png \
  --output_dir outputs/caption_brain \
  --save_report
```

### 5.3 Video summary

```bash
python -m fetusagents \
  --query "This folder contains continuous screenshots of a fetal US video. Please provide a comprehensive summary." \
  --input src/fetusagents/example_images/video \
  --output_dir outputs/video_summary \
  --save_report
```

### 5.4 Coordinator routing backend

The Coordinator uses a vision-capable LLM allocator when `OPENAI_API_KEY`
is configured. The allocator receives the query and up to three representative
input images, then selects `query_type` and `task_type` from closed enums. Its
JSON response is validated locally before workflow dispatch. Invalid output or
an API failure falls back to the deterministic keyword router.

```bash
# Default: LLM when available, otherwise rule fallback
python -m fetusagents --router auto --query "..." --input /path/to/image.png

# Require LLM routing; fail instead of falling back
python -m fetusagents --router llm --query "..." --input /path/to/image.png

# Offline/reproducible routing for tests and ablations
python -m fetusagents --router rules --query "..." --input /path/to/image.png
```

Explicit `--mode` and `--task_name` values take precedence. `--dry_run`
always uses rule routing so it remains network-free.

## 6. Citation

```bibtex
@misc{hu2026reliablefetalultrasoundinterpretation,
      title={Towards Reliable Fetal Ultrasound Interpretation with Multi-Agent Collaboration}, 
      author={Xiaotian Hu and Mingxuan Liu and Junwei Huang and Kasidit Anmahapong and Yifei Chen and Yiming Huang and Xuguang Bai and Zihan Li and Hongjia Yang and Yingqi Hao and Hong Xu and Yu Jiang and Tian Tian and Yi Liao and Haibo Qu and Qiyuan Tian},
      year={2026},
      eprint={2605.25357},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2605.25357}, 
}
```

## 7. Acknowledgements

We gratefully acknowledge the contributions of the following projects:
[FetalCLIP](https://github.com/13204942/FetalCLIP),
[AoP-SAM](https://github.com/13204942/AoP-SAM),
[SAMUS](https://github.com/xianlin7/SAMUS),
[nnU-Net](https://github.com/MIC-DKFZ/nnUNet),
[USFM](https://github.com/openmedlab/USFM),
[Chroma](https://github.com/chroma-core/chroma), and
[AutoGen](https://github.com/microsoft/autogen).


