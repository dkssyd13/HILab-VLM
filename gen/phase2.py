from utils.common import get_api_caller
import json
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
from utils.config import parse_yaml_config
from tqdm import tqdm


def process_batch(google_api_caller, batch_annotations, batch_jobs, clip_names):
    print(f"Processing batch of {len(batch_annotations)} items...")
    batch_job_name = google_api_caller.phase2(batch_annotations, clip_names)
    batch_jobs.append(batch_job_name)
    print(f"Batch job submitted: {batch_job_name}")


def main():
    CONFIG = parse_yaml_config()
    PHASE1_DIR = Path(CONFIG["gen"]["phase1"]["labels_dir"])
    if not PHASE1_DIR.exists():
        raise FileNotFoundError(f"Phase 1 directory not found: {PHASE1_DIR}")
    BATCH_SIZE = CONFIG["api"]["phase2_batch_size"]
    assert BATCH_SIZE is not None, "Batch size is not set"

    google_api_caller = get_api_caller(CONFIG, is_phase2=True)

    batch_jobs = []
    batch_annotations = []
    clip_names = []

    for clip in tqdm(PHASE1_DIR.iterdir(), desc="Processing clips"):
        if clip.is_file() and clip.suffix == ".json":
            with open(clip, "r", encoding="utf-8") as f:
                data = json.load(f)

            video_id = clip.stem.split(".")[0]
            captions = data["captions"]
            batch_annotations.append(captions)
            clip_names.append(video_id)
            if len(batch_annotations) == BATCH_SIZE:
                process_batch(
                    google_api_caller, batch_annotations, batch_jobs, clip_names
                )
                batch_annotations = []
                clip_names = []
    if batch_annotations:
        process_batch(google_api_caller, batch_annotations, batch_jobs, clip_names)

    # save the batch_jobs to a txt file
    time_stamp = datetime.now().strftime("%Y%m%d")
    BATCHES_PATH = Path(CONFIG["gen"]["batch_jobs_dir"])
    BATCHES_PATH.mkdir(exist_ok=True, parents=True)
    with open(BATCHES_PATH / f"phase2_{time_stamp}.txt", "w") as f:
        for batch_job_name in batch_jobs:
            f.write(batch_job_name + "\n")

    print(f"Batch jobs saved to {BATCHES_PATH / f'phase2_{time_stamp}.txt'}")



if __name__ == "__main__":
    load_dotenv()
    main()
