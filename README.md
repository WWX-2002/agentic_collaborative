<h1 align="center">Agentic Collaborative Cognition for Zero-Shot 3D Understanding</h1>

# 0. Framework Overview

| ![Planning and perception agents share a cognitive map and refine their observations.](./figs/arch_1.png) |
|:---|
| **Overview of our framework** |
| Given a 3D scene and a query, the planning and perception agents work together to understand the scene without task-specific training. They share a cognitive map consisting of an object information table and a bird’s-eye view (BEV) annotated with instance IDs. The planning agent filters candidate objects, selects viewpoints and matches them to real frames or renders new views. The perception agent records object attributes in the map and checks the observations against the query. It then provides feedback to refine the candidates and plan another round, or returns the answer. |

## Method and Code

Start with the [collaborative loop](./agents/collaborative_loop.py). `run_agentic_grounding` returns an instance ID for ScanRefer and Nr3D. `run_qa` answers ScanQA questions and predicts robot dialogue or next actions for 3D-LLM. Both use the same viewpoint planner, scene representation and rendering pipeline.

| Component | Role in each round |
| --- | --- |
| [Planning Agent](./agents/planning_agent.py) | Uses the current candidates, prior views and feedback to plan close-up and co-visible views. |
| [Cognitive Map](./cognitive_map/cognitive_map.py) | Keeps a shared instance table for [candidate filtering](./cognitive_map/candidate_filtering.py) and [confidence-based attribute updates](./cognitive_map/attribute_update.py). |
| [Viewpoint Matching](./rendering/viewpoint_matching.py) | Matches planned poses to real frames. The [observation pipeline](./rendering/observations.py) renders missing views and labels visible objects. |
| [Perception Agent](./agents/perception_agent.py) | Checks object attributes, spatial relations and observation sufficiency, then returns an answer or feedback. |

The four [inference scripts](./inference/) pair each dataset’s [query parser](./parse_query/) with its inference loop. [Prompt templates](./prompts/), [evaluation scripts](./eval/) and [shared utilities](./utils/) are organized separately.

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

Obtain an API key from your multimodal model provider.

- **OpenAI (GPT-4o)** — [OpenAI API](https://platform.openai.com/api-keys)
- **Qwen (Qwen-VL series)** — [Alibaba Cloud Model Studio](https://www.alibabacloud.com/help/en/model-studio/get-api-key)

Set the following environment variables before running inference. Both agents require an OpenAI-compatible endpoint that accepts images.

| Agent | API key | Base URL | Model name |
| --- | --- | --- | --- |
| Planning | `OPENAI_API_KEY` | `OPENAI_BASE_URL` | `SEE_GROUND_MODEL` |
| Perception | `PERCEPTION_OPENAI_API_KEY` | `PERCEPTION_OPENAI_BASE_URL` | `PERCEPTION_MODEL` |

For a shared endpoint, set both model names and leave the two `PERCEPTION_OPENAI_*` variables unset. The default models are `Qwen2.5-VL-72B-Instruct` for planning and `gpt-4o-2024-08-06` for perception.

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

# 9. Acknowledgments

We would like to thank the following repositories for their contributions.

- [SeeGround](https://github.com/iris0329/SeeGround)
- [ZSVG3D](https://github.com/CurryYuan/ZSVG3D)
- [ReferIt3D](https://github.com/referit3d/referit3d)
- [Vil3dref](https://github.com/cshizhe/vil3dref)
- [OpenIns3D](https://github.com/Pointcept/OpenIns3D)
