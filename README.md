# Fine-Tuning Vision-Language Models for Automated Cattle Farm Video Question Answering

This project is the codebase for the paper "Fine-Tuning Vision-Language Models for Automated Cattle Farm Video Question Answering".

The goal is to fine-tune a Vision-Language Model (VLM) for monitoring Hanwoo (Korean cattle) behavior and early disease detection. By moving beyond simple classification, this system aims to generate natural language descriptions of behaviors and enable question-answering capabilities.

## Paper Information
This project is an official implementation of the paper submitted to **[The 22nd International Conference on Intelligent Environments (IE2026)](https://ie2026.pt/)**.

## Dataset Information

The dataset processed in this project is based on the **"[065-107. Smart Livestock Farm Integration Data (Korean Cattle)](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=621)"** provided by [AI Hub](https://aihub.or.kr).

**Important:**
*   This repository contains only the code for generating derived datasets.
*   The full original data must be downloaded directly from the AI Hub link above.
*   AI Hub data is available for non-commercial use only and redistribution is prohibited, in accordance with their [Terms of Use](https://aihub.or.kr).

## Project Structure

```
cow_vlm/
├── api/                # External API integration (e.g., Gemini API)
├── filtering/          # Scripts for clip creation and filtering
├── gen/                # Behavior captioning and QnA generation (Phase 1, 2)
├── prompts/            # LLM prompt files
├── utils/              # Utilities (downsampling, format conversion, etc.)
└── config.yaml         # Configuration file
```

## Data Processing Pipeline

The dataset creation and preprocessing workflow consists of the following 6 steps:

### 1. Create Clips (`create_durations.py`)
- **Description**: Generates clips with durations of 3 to 10 seconds from the original videos.
- **Command**:
  ```bash
  uv run python filtering/create_durations.py
  ```
- **Output**: `results/clips/`

### 2. Filter Clips (`filter_multilabel_clips.py`)
- **Description**: Selects valid clips from the generated clips.
  - Excludes simple clips with only a single label.
  - Selects only **clips with multiple labels (complex behaviors)**.
- **Command**:
  ```bash
  uv run python filtering/filter_multilabel_clips.py
  ```
- **Output**: `results/filtered_clips/per_duration`

### 3. Phase 1: Behavior Caption Generation (`phase1.py`)
- **Description**: Generates text captions for Hanwoo behaviors using the Google Gemini API.
  - Uses multi-behavior clips from `filtered_clips/per_duration/6` as input.
  - Reads image frames and metadata (JSON) for analysis.
  - Requires original dataset path configured in `config.yaml` (`hanwoo_root_dir`).
  - Requires `GEMINI_API_KEY` environment variable.
- **Command**:
  ```bash
  uv run python -m gen.phase1
  ```
- **Output**: `results/labels_phase1` (JSON format)

### 4. Phase 2: QnA Generation (`phase2.py`)
- **Description**: Generates 5 types of Question-Answer (QnA) pairs based on the captions from Phase 1.
  1. Overall Summary
  2. Temporal Dynamics
  3. Location Comparison
  4. Noteworthy Behavior
  5. Pattern Analysis
- Generates both Korean (kr) and English (en) versions.
- **Note**: Although both versions are generated, this project primarily utilizes the **English (en)** version for training and evaluation.
- Requires `GEMINI_API_KEY` environment variable.
- **Command**:
  ```bash
  uv run python -m gen.phase2
  ```
- **Output**: `results/labels_phase2`

### 5. Downsampling (`downsampling.py`)
- **Description**: Performs downsampling to address data imbalance.
  - Preserves rare behaviors (less than 10% of the total).
  - Downsamples non-rare data to 1/3.
  - Processes in units of Korean/English QnA pairs to maintain consistency.
- **Command**:
  ```bash
  uv run python utils/downsampling.py
  ```
- **Output**: `results/downsampled`

### 6. Create Playground Dataset (`make_playground.py`)
- **Description**: Creates the final dataset structure (Playground) for training.
  - Train/Val/Test Split (80% / 10% / 10%).
  - Splits by clip to prevent data leakage.
  - Converts to formats suitable for VLM training (e.g., LLaVA, InternVL).
- **Command**:
  ```bash
  uv run python utils/make_playground.py
  ```
- **Output Structure**:
  ```
  playground/
  ├── annotation/
  │   ├── hilab_vlm_train.jsonl
  │   ├── hilab_vlm_val.jsonl
  │   └── hilab_vlm_test.jsonl
  ├── data/                    # Train images (organized by clip)
  │   ├── clip_name_1/
  │   │   ├── frame_000001.jpg
  │   │   └── ...
  │   └── clip_name_2/
  ├── val_data/                # Validation images (organized by clip)
  │   └── clip_name_3/
  ├── test_data/               # Test images (organized by clip)
  │   └── clip_name_4/
  ├── meta_file_hilab_vlm_train.json
  ├── meta_file_hilab_vlm_val.json
  └── meta_file_hilab_vlm_test.json
  ```

## Model Fine-tuning

After creating the playground dataset, you can fine-tune Vision-Language Models (VLMs) on your custom dataset.

### InternVL Fine-tuning

We recommend using [InternVL](https://github.com/OpenGVLab/InternVL) for fine-tuning. The playground dataset format is compatible with InternVL's training pipeline.

The playground dataset generated in step 6 is already formatted to match InternVL's expected data structure. You can directly use the `meta_file_*.json` files with InternVL's training scripts.

For detailed instructions on fine-tuning InternVL models, please refer to the official documentation:
- [InternVL Fine-tuning Guide](https://internvl.readthedocs.io/en/latest/internvl3.0/finetune.html)

## Installation & Setup

### 1. Install Dependencies

This project recommends using `uv` for package management.

```bash
# Create virtual environment and install packages
uv sync
```

### 2. Configure Environment Variables

Create a `.env` file in the project root directory:

```bash
GEMINI_API_KEY=your_gemini_api_key_here
```

You can obtain a Gemini API key from [Google AI Studio](https://aistudio.google.com/).

### 3. Configure Data Path

Edit `config.yaml` to set your downloaded dataset path:

```yaml
data:
  hanwoo_root_dir: "./data/107.지능형 스마트축사 통합 데이터(한우)/01.데이터"
```

Make sure to download the original dataset from [AI Hub](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=621) first.

## Additional Utilities

### Wait for Batch Jobs

After running Phase 1 or Phase 2, you can manually wait for batch jobs to complete and download results:

```bash
uv run python utils/wait_job.py
```

This script monitors the status of all batch jobs and automatically downloads results when they are completed.

### Clear All Batches

If you need to cancel and delete all batch jobs (use with caution):

```bash
uv run python utils/clear_batches.py
```

This will prompt for confirmation before canceling and deleting all active batch jobs and uploaded files.

## License

This project is released for research purposes.
