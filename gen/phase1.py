from utils.common import get_api_caller
from utils.common import get_hanwoo_reader
from utils.config import parse_yaml_config
from dotenv import load_dotenv
from tqdm import tqdm
import json
from pathlib import Path
from datetime import datetime


def process_batch(
    google_api_caller, batch_annotations, batch_frames, batch_jobs, clip_names
):
    print(f"Processing batch of {len(batch_annotations)} items...")
    batch_job_name = google_api_caller.phase1(
        batch_annotations, batch_frames, clip_names
    )
    batch_jobs.append(batch_job_name)
    print(f"Batch job submitted: {batch_job_name}")


def already_processed(clip_name, labels_dir):
    LABELS_PATH = Path(labels_dir)
    if not LABELS_PATH.exists():
        return False
    label_files = [label_file.stem for label_file in LABELS_PATH.glob("*.json")]
    return clip_name in label_files


def main():
    CONFIG = parse_yaml_config()
    CLIPS_DIR = Path(CONFIG["gen"]["phase1"]["clips_dir"])
    if not CLIPS_DIR.exists():
        raise FileNotFoundError(f"Clips directory not found: {CLIPS_DIR}")
    BATCH_SIZE = CONFIG["api"]["phase1_batch_size"]
    assert BATCH_SIZE is not None, "Batch size is not set"

    hanwoo_path_reader = get_hanwoo_reader(CONFIG)
    google_api_caller = get_api_caller(CONFIG)

    batch_jobs = []
    batch_frames = []
    batch_annotations = []
    clip_names = []

    for clip in tqdm(CLIPS_DIR.iterdir(), desc="Processing clips", position=0):
        if already_processed(clip.name, google_api_caller.labels_dir):
            continue
        if clip.is_file() and clip.suffix == ".json":
            with open(clip, "r", encoding="utf-8") as f:
                data = json.load(f)
            annotations_dict = data["annotations"]
            video_name = data["video_name"]
            annotation_type = data["annotation_type"]
            frame_names = [annotation["frame_name"] for annotation in annotations_dict]
            images_paths = hanwoo_path_reader.get_images_paths(
                video_name, frame_names, annotation_type
            )
            batch_annotations.append(annotations_dict)
            batch_frames.append(images_paths)
            clip_names.append(clip.name)
            if len(batch_annotations) == BATCH_SIZE:
                process_batch(
                    google_api_caller,
                    batch_annotations,
                    batch_frames,
                    batch_jobs,
                    clip_names,
                )
                batch_annotations = []
                batch_frames = []
                clip_names = []
    if batch_annotations:
        process_batch(
            google_api_caller, batch_annotations, batch_frames, batch_jobs, clip_names
        )

    # save the batch_jobs to a txt file
    time_stamp = datetime.now().strftime("%Y%m%d")
    BATCHES_PATH = Path(CONFIG["gen"]["batch_jobs_dir"])
    BATCHES_PATH.mkdir(exist_ok=True, parents=True)
    with open(BATCHES_PATH / f"phase1_{time_stamp}.txt", "w") as f:
        for batch_job_name in batch_jobs:
            f.write(batch_job_name + "\n")

    print(f"Batch jobs saved to {BATCHES_PATH / f'phase1_{time_stamp}.txt'}")



if __name__ == "__main__":
    load_dotenv()
    main()
