<p align="center">  
  <h1 align="center">Agentic Collaborative Cognition for Zero-Shot 3D Understanding</h1>
</p>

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
| We propose two specialized agents: the Planning Agent, which retrieves query-relevant candidates, actively plans viewpoints, and supplements missing critical perspectives, and the Perception Agent, which documents object attributes, updates the cognitive map, and provides feedback to refine candidates and guide subsequent viewpoint planning. Through closed-loop collaboration, the two agents progressively refine their understanding of the 3D scene. |
| Extensive experiments across six benchmarks demonstrate that our method surpasses previous state-of-the-art zero-shot methods and most fully supervised approaches, achieving improvements of 11.1 percentage points in Acc@0.5 on ScanRefer, 14.6 BLEU-1 points on 3D-assisted dialog, and 2.1 EM points on SQA3D. |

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
- [6. Citation](#6-citation)
- [7. Acknowledgments](#7-acknowledgments)



# 0. Framework Overview
| ![framework](./figs/main.png) |
|:-|
| Overview of our method: framework. 
| Given a 3D scene and query, our method achieves zero-shot 3D understanding through collaboration of planning and perception agents. We first construct a holistic cognitive map that contains an information table and a BEV annotated with instance identifiers. Planning Agent conducts candidate filtering to retrieve query-relevant objects, plans viewpoints and maps them to obtain comprehensive views. Perception Agent then perceives the scene from these views, and updates this map with documented object attributes. It matches current observations with query, and provides feedback to refine candidates or generates answer.


# 1. Environment Setup

We recommend using the [official Docker image](https://hub.docker.com/r/qwenllm/qwenvl) for environment setup
```
docker pull qwenllm/qwenvl
```

# 2. API Access Setup

Obtain an API key from one of the following MLLM providers:

- **OpenAI (GPT-4o):** [OpenAI API](https://platform.openai.com/api-keys)
- **Qwen (Qwen-VL series):** [Alibaba Cloud Model Studio](https://www.alibabacloud.com/help/en/model-studio/get-api-key)

Modify the corresponding code to configure the API key, base URL, and model name according to your selected provider before running inference.

# 3. Download Datasets

## 3.1. ScanRefer 

Download ScanRefer dataset from [official repo](https://github.com/daveredrum/ScanRefer), and place it in the following directory:
```
data/ScanRefer/ScanRefer_filtered_val.json
```

## 3.2. Nr3D 

Download the Nr3D dataset from the [official repo](https://github.com/referit3d/referit3d), and place it in the following directory:

```
data/Nr3D/Nr3D.jsonl
```

## 3.3. ScanQA

Download the ScanQA dataset from the [official repo](https://github.com/ATR-DBI/ScanQA/blob/main/docs/dataset.md), and place it in the following directory:

```
data/ScanQA/ScanQA_v1.0_val.json
```

## 3.4. 3D-LLM Held-in Dataset

Download the 3D-LLM held-in dataset from the [official repo](https://github.com/UMass-Embodied-AGI/3D-LLM#data) and place the corresponding data files in the following directory:

```
data/3D-LLM/
```

## 3.5. Vil3dref Preprocessed Data

Download the preprocessed Vil3dref data from [vil3dref](https://github.com/cshizhe/vil3dref).

The expected structure should look like this:
```
data/vil3dref
.
├── annotations
|   ├── meta_data
|   │   ├── cat2glove42b.json
|   │   ├── scannetv2-labels.combined.tsv
|   │   └── scannetv2_raw_categories.json
│   └── ...
├── ...
└── scan_data
    ├── ...
    ├── instance_id_to_name
    └── pcd_with_global_alignment
```

# 4. Data Processing

You can download the [preprocessed Object Lookup Table](https://github.com/user-attachments/files/18056532/seeground_object_lookup_table.zip).


# 5. Inference

- ScanRefer
```
python inference/inference_scanrefer.py
```

- Nr3D
```
python inference/inference_nr3d.py
```

- ScanQA
```
python inference/inference_scanrefer.py
```

- 3D-LLM
```
python inference/inference_nr3d.py
```


# 6. Citation 

If you find this work and code repository helpful, please consider starring it and citing the following paper:

```
@inproceedings{wang2026agentic,
  title={Agentic collaborative cognition for zero-shot 3d understanding},
  author={Wang, Wenxin and Zhang, Bo and Chen, Feng and Wang, Zixuan and Li, Wen and Li, Changsheng and Lei, Yinjie},
  booktitle={European Conference on Computer Vision},
  pages={371--390},
  year={2026},
  organization={Springer}
}
```

# 7. Acknowledgments

We would like to thank the following repositories for their contributions:
- [SeeGround](https://github.com/iris0329/SeeGround)
- [ZSVG3D](https://github.com/CurryYuan/ZSVG3D)
- [ReferIt3D](https://github.com/referit3d/referit3d)
- [Vil3dref](https://github.com/cshizhe/vil3dref)
- [OpenIns3D](https://github.com/Pointcept/OpenIns3D)
