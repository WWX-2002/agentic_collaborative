<h1 align="center">Agentic Collaborative Cognition for Zero-Shot 3D Understanding</h1>

<p align="center">
    <a href="https://arxiv.org/abs/2606.24649">
        <img src="https://img.shields.io/badge/Paper-PDF-red?style=flat&logo=arXiv&logoColor=red" alt="Paper PDF">
    </a>
    <a href="https://zhangbo135.github.io/agentic-collaborative-cognition/">
        <img src="https://img.shields.io/badge/Project-Page-blue?style=flat&logo=Google%20chrome&logoColor=blue" alt="Project Page">
    </a>
</p>

| ![teaser](./figs/qualitative.png) |
|:-|
| Zero-shot 3D understanding aims to interpret object attributes, spatial layouts, and inter-object relationships without task-specific training, enabling applications in robotics and augmented reality. Existing methods typically rely on finite video keyframes and implicit spatial perception, limiting comprehensive observation and consistent scene understanding. |
| To overcome these limitations, we introduce **Agentic Collaborative Cognition**, a collaborative multi-agent framework that reformulates zero-shot 3D understanding as an iterative planning-perception process. We construct a holistic cognitive map to explicitly integrate spatial information and object-level semantic attributes, enabling consistent scene cognition across viewpoints. |
| We propose two specialized agents: Planning Agent, which retrieves query-relevant candidates, actively plans viewpoints, and supplements missing critical perspectives, and Perception Agent, which documents object attributes, updates the cognitive map, and provides feedback to refine candidates and guide subsequent viewpoint planning. Through closed-loop collaboration, the two agents progressively refine their understanding of the 3D scene. |
| Extensive experiments across six benchmarks demonstrate that our method surpasses previous state-of-the-art zero-shot methods and most fully supervised approaches, achieving improvements of 11.1 percentage points in Acc@0.5 on ScanRefer, 14.6 BLEU-1 points on 3D-assisted dialog, and 2.1 EM points on SQA3D, showcasing its effectiveness and generality. |

# Table of Contents

- [0. Framework Overview](#0-framework-overview)
- [1. Environment Setup](#1-environment-setup)
- [2. API Access Setup](#2-api-access-setup)
- [3. Download Datasets](#3-download-datasets)
  - [3.1. ScanRefer](#31-scanrefer)
  - [3.2. Nr3D](#32-nr3d)
  - [3.3. ScanQA](#33-scanqa)
  - [3.4. 3D-LLM Held-in Dataset](#34-3d-llm-held-in-dataset)
  - [3.5. Vil3dref Preprocessed Data](#35-vil3dref-preprocessed-data)
- [4. Data Processing](#4-data-processing)
- [5. Inference](#5-inference)
- [6. License](#6-license)
- [7. Citation](#7-citation)
- [8. Acknowledgments](#8-acknowledgments)

# 0. Framework Overview
| ![framework](./figs/main.png) |
|:-|
| Given a 3D scene and query, our method achieves zero-shot 3D understanding through collaboration of planning and perception agents. We first construct a holistic cognitive map that contains an information table and a BEV annotated with instance identifiers. Planning Agent conducts candidate filtering to retrieve query-relevant objects, plans viewpoints and maps them to obtain comprehensive views. Perception Agent then perceives the scene from these views, and updates this map with documented object attributes. It matches current observations with query, and provides feedback to refine candidates or generates answer.


# 1. Environment Setup

We recommend the [official Qwen-VL Docker image](https://hub.docker.com/r/qwenllm/qwenvl).

```bash
docker pull qwenllm/qwenvl
```

Run the following command from the project root in a Python 3.9+ environment with PyTorch and a compatible [PyTorch3D](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md) build.

```bash
python -m pip install -r requirements.txt
```

# 2. API Access Setup

Obtain an API key from one of the following MLLM providers:

- **OpenAI (GPT-4o):** [OpenAI API](https://platform.openai.com/api-keys)
- **Qwen (Qwen-VL series):** [Alibaba Cloud Model Studio](https://www.alibabacloud.com/help/en/model-studio/get-api-key)

Modify the corresponding code to configure the API key, base URL, and model name according to your selected provider before running inference.

# 3. Download Datasets

The source package contains empty input directories. Download the annotations for the tasks you want to run and the corresponding scene data separately.

## 3.1. ScanRefer

Download the validation annotations from [ScanRefer](https://github.com/daveredrum/ScanRefer).

```text
data/ScanRefer/ScanRefer_filtered_val.json
```

## 3.2. Nr3D

Download [Nr3D](https://github.com/referit3d/referit3d) and use the validation annotations in JSON Lines format. If the file contains multiple splits, pass the validation scene list with `--val_file`.

```text
data/Nr3D/Nr3D.jsonl
```

## 3.3. ScanQA

Download the validation annotations from [ScanQA](https://github.com/ATR-DBI/ScanQA/blob/main/docs/dataset.md).

```text
data/ScanQA/ScanQA_v1.0_val.json
```

## 3.4. 3D-LLM Held-in Dataset

Download the [3D-LLM held-in data](https://github.com/UMass-Embodied-AGI/3D-LLM#data). Place the JSON or JSONL annotations for each task in its own directory.

```text
data/3D-LLM/
├── assisted_dialog/
└── task_decomposition/
```

Each record needs a `scene_id` and a `question`. Include the dialogue history or completed actions in the question. The runner also accepts a combined file with a `task` field set to `dialog` or `task_decomposition`.

## 3.5. Vil3DRef Preprocessed Data

Download the preprocessed point clouds and annotations from [Vil3DRef](https://github.com/cshizhe/vil3dref).

```text
data/vil3dref/
├── annotations/
│   └── meta_data/
│       ├── cat2glove42b.json
│       ├── scannetv2-labels.combined.tsv
│       └── scannetv2_raw_categories.json
└── scan_data/
    ├── instance_id_to_name/
    └── pcd_with_global_alignment/
```

# 4. Data Processing

Download the [preprocessed Object Lookup Table](https://github.com/user-attachments/files/18056532/seeground_object_lookup_table.zip) and extract it under `data/`.

```text
data/seeground_object_lookup_table/
├── scanrefer/
│   ├── gt/
│   └── pred/
└── nr3d/
    └── gt/
```

ScanRefer and 3D-LLM use Mask3D predictions. Nr3D and ScanQA use ScanNet instances. ScanQA can also read instance labels directly from Vil3DRef. For scenes outside the downloaded tables, supply matching per-scene object tables and aligned point clouds with `--pred_bbox_dir` and `--pcd_dir`.

For real-frame matching, provide an aligned camera manifest directory with `--real_view_manifest_dir`, or configure ScanNet RGB frames, intrinsics and poses. With only point clouds, the runner uses rendered views and reports this at startup.

# 5. Inference

**ScanRefer**

```bash
python inference/inference_scanrefer.py
```

**Nr3D**

```bash
python inference/inference_nr3d.py
```

**ScanQA**

```bash
python inference/inference_scanqa.py
```

**3D-LLM**

```bash
python inference/inference_3d_llm.py
```

Use `--data_root` to point to an external data directory. Add `--check_inputs` to check the annotations and scene files without contacting a model. Predictions are saved under `outputs/<dataset>/pred/`.

# 6. License

This work is released under the [Apache 2.0 license](LICENSE).

# 7. Citation

If you find this work helpful, please consider starring the repository and citing our paper.

```bibtex
@inproceedings{wang2026agentic,
  title={Agentic Collaborative Cognition for Zero-Shot {3D} Understanding},
  author={Wang, Wenxin and Zhang, Bo and Chen, Feng and Wang, Zixuan and Li, Wen and Li, Changsheng and Lei, Yinjie},
  booktitle={European Conference on Computer Vision},
  pages={371--390},
  year={2026},
  organization={Springer}
}
```

# 8. Acknowledgments

We would like to thank the following repositories for their contributions.

- [SeeGround](https://github.com/iris0329/SeeGround)
- [ZSVG3D](https://github.com/CurryYuan/ZSVG3D)
- [ReferIt3D](https://github.com/referit3d/referit3d)
- [Vil3dref](https://github.com/cshizhe/vil3dref)
- [OpenIns3D](https://github.com/Pointcept/OpenIns3D)
