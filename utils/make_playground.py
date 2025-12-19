from pathlib import Path
import json
import random

from utils.config import parse_yaml_config
from utils.hanwoo import HanwooPathReader
import shutil
from tqdm import tqdm

config = parse_yaml_config()
LANGUAGE = config["make_playground"]["language"]
BUFFER_SIZE = config["make_playground"]["buffer_size"]
RANDOM_SEED = config["make_playground"]["random_seed"]
TRAIN_RATIO = config["make_playground"]["train_ratio"]
VAL_RATIO = config["make_playground"]["val_ratio"]
TEST_RATIO = config["make_playground"]["test_ratio"]

PLAYGROUND_PATH = Path(config["make_playground"]["playground_dir"])
if PLAYGROUND_PATH.exists():
    print(f"Deleting {PLAYGROUND_PATH}")
    shutil.rmtree(PLAYGROUND_PATH)
DATA_NAME = "hilab_vlm"
RESULTS_PATH = PLAYGROUND_PATH.parent

DATA_ROOT_TRAIN_PATH = Path("playground") / "data" / "train"
DATA_ROOT_VAL_PATH = Path("playground") / "data" / "val"
DATA_ROOT_TEST_PATH = Path("playground") / "data" / "test"

DATA_ANNOTATION_TRAIN_PATH = PLAYGROUND_PATH / f"annotation/{DATA_NAME}_train.jsonl"
DATA_ANNOTATION_VAL_PATH = PLAYGROUND_PATH / f"annotation/{DATA_NAME}_val.jsonl"
DATA_ANNOTATION_TEST_PATH = PLAYGROUND_PATH / f"annotation/{DATA_NAME}_test.jsonl"

for annotation_path in [
    DATA_ANNOTATION_TRAIN_PATH,
    DATA_ANNOTATION_VAL_PATH,
    DATA_ANNOTATION_TEST_PATH,
]:
    if annotation_path.exists():
        print(f"Deleting {annotation_path}")
        annotation_path.unlink()
DATA_ANNOTATION_TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)

META_FILE_TRAIN_PATH = PLAYGROUND_PATH / f"meta_file_{DATA_NAME}_train.json"
META_FILE_VAL_PATH = PLAYGROUND_PATH / f"meta_file_{DATA_NAME}_val.json"
META_FILE_TEST_PATH = PLAYGROUND_PATH / f"meta_file_{DATA_NAME}_test.json"
META_FILES_PATHS = [META_FILE_TRAIN_PATH, META_FILE_VAL_PATH, META_FILE_TEST_PATH]
for meta_file_path in META_FILES_PATHS:
    if meta_file_path.exists():
        print(f"Deleting {meta_file_path}")
        meta_file_path.unlink()
LABELS_PHASE1_PATH = Path(config["gen"]["phase1"]["labels_dir"])
if not LABELS_PHASE1_PATH.exists():
    raise FileNotFoundError(f"Labels path not found: {LABELS_PHASE1_PATH}")
DOWNSAMPLED_PATH = Path(config["downsampling"]["output_dir"])
if not DOWNSAMPLED_PATH.exists():
    raise FileNotFoundError(f"Downsampled labels path not found: {DOWNSAMPLED_PATH}")


def make_meta_file(num_samples: int, root_path: Path, annotation_path: Path):
    annotaion_posix = annotation_path.as_posix()
    if annotaion_posix.startswith("results/"):
        annotaion_posix = annotaion_posix.replace("results/", "", 1)

    root_posix = root_path.as_posix()

    return {
        DATA_NAME: {
            "root": root_posix,
            "annotation": annotaion_posix,
            "data_augment": False,
            "max_dynamic_patch": 1,
            "repeat_time": 1,
            "length": num_samples,
        },
    }


def make_video_data(id: int, video_name: str, label: dict):
    """
    Args:
        id: int, the id of the video
        video_name: str, the name of the video
        label: dict, the label of the video
        label["question"]: str, the question of the video
        label["answer"]: str, the answer of the video
    Returns:
        dict, the json object with the following structure:
        {
            "id": int,
            "video": str,
            "conversations": list[dict],
        }
    """
    return {
        "id": id,
        "video": video_name + "/",
        "conversations": [
            {
                "from": "human",
                "value": "<video>\n" + label["question"],
            },
            {
                "from": "gpt",
                "value": label["answer"],
            },
        ],
    }


def flush_buffer(buffer: list[dict], annotation_path: Path):
    with open(annotation_path, "a", encoding="utf-8") as f:
        for item in buffer:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    # 1. Collect all data grouped by clip
    print("Collecting all data...")
    clip_data_dict = {}  # {clip_name: [label1, label2, ...]}
    label_files = [
        f for f in DOWNSAMPLED_PATH.iterdir() if f.is_file() and f.suffix == ".json"
    ]

    for label_file in tqdm(sorted(label_files), desc="Collecting all data"):
        with open(label_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        clip_name = label_file.stem
        labels = data[LANGUAGE]
        if clip_name not in clip_data_dict:
            clip_data_dict[clip_name] = []
        clip_data_dict[clip_name].extend(labels)

    # 2. split data into train, val, test
    clip_names = list(clip_data_dict.keys())
    total_clips = len(clip_names)
    print(f"Total clips: {total_clips}")
    random.seed(RANDOM_SEED)
    random.shuffle(clip_names)
    train_end = int(total_clips * TRAIN_RATIO)
    val_end = train_end + int(total_clips * VAL_RATIO)

    train_clips = clip_names[:train_end]
    val_clips = clip_names[train_end:val_end]
    test_clips = clip_names[val_end:]

    train_data = []
    val_data = []
    test_data = []

    for clip_name in train_clips:
        for label in clip_data_dict[clip_name]:
            train_data.append((clip_name, label))

    for clip_name in val_clips:
        for label in clip_data_dict[clip_name]:
            val_data.append((clip_name, label))

    for clip_name in test_clips:
        for label in clip_data_dict[clip_name]:
            test_data.append((clip_name, label))

    total_samples = len(train_data) + len(val_data) + len(test_data)
    print(
        f"Train clips: {len(train_clips)} -> {len(train_data)} samples ({len(train_data) / total_samples * 100:.1f}%)"
    )
    print(
        f"Val clips: {len(val_clips)} -> {len(val_data)} samples ({len(val_data) / total_samples * 100:.1f}%)"
    )
    print(
        f"Test clips: {len(test_clips)} -> {len(test_data)} samples ({len(test_data) / total_samples * 100:.1f}%)"
    )

    splits = [
        ("train", train_data, DATA_ANNOTATION_TRAIN_PATH),
        ("val", val_data, DATA_ANNOTATION_VAL_PATH),
        ("test", test_data, DATA_ANNOTATION_TEST_PATH),
    ]

    split_counts = {}
    for split_name, split_data, split_annotation_path in splits:
        video_id = 0
        buffer = []
        for video_name, label in tqdm(
            split_data, desc=f"Creating {split_name} VIDEO DATA jsonl"
        ):
            buffer.append(make_video_data(video_id, video_name, label))
            video_id += 1
            if len(buffer) == BUFFER_SIZE:
                flush_buffer(buffer, split_annotation_path)
                buffer = []

        if buffer:
            flush_buffer(buffer, split_annotation_path)

        split_counts[split_name] = video_id

    # 3. create meta files
    meta_files = [
        make_meta_file(
            split_counts["train"], DATA_ROOT_TRAIN_PATH, DATA_ANNOTATION_TRAIN_PATH
        ),
        make_meta_file(
            split_counts["val"], DATA_ROOT_VAL_PATH, DATA_ANNOTATION_VAL_PATH
        ),
        make_meta_file(
            split_counts["test"], DATA_ROOT_TEST_PATH, DATA_ANNOTATION_TEST_PATH
        ),
    ]

    for meta_file_path, meta_file in zip(META_FILES_PATHS, meta_files):
        with open(meta_file_path, "w", encoding="utf-8") as f:
            json.dump(meta_file, f, ensure_ascii=False, indent=4)

    # 4. Copy images and save them according to the meta data
    hanwoo_root = Path(config["data"]["hanwoo_root_dir"])
    if not hanwoo_root.exists():
        raise FileNotFoundError(f"Hanwoo root directory not found: {hanwoo_root}")
    hanwoo_path_reader = HanwooPathReader(root_dir=hanwoo_root)
    train_clips_set = set(train_clips)
    val_clips_set = set(val_clips)
    test_clips_set = set(test_clips)
    phase1_files = [
        f for f in LABELS_PHASE1_PATH.iterdir() if f.is_file() and f.suffix == ".json"
    ]
    for file in tqdm(phase1_files, desc="Copying images"):
        clip_name = file.stem.split(".")[0]
        if clip_name in train_clips_set:
            original_video_name = "_".join(file.stem.split(".")[0].split("_")[:-1])
            with open(file, "r", encoding="utf-8") as f:
                data = json.load(f)
            captions = data["captions"]
            dir_path = PLAYGROUND_PATH / "data" / clip_name
            dir_path.mkdir(parents=True, exist_ok=True)
            for caption in captions:
                frame_name = caption["frame_name"]
                image_path = hanwoo_path_reader.get_images_paths(
                    original_video_name, [frame_name]
                )
                assert len(image_path) == 1
                shutil.copy(image_path[0], dir_path / frame_name)
        elif clip_name in val_clips_set:
            original_video_name = "_".join(file.stem.split(".")[0].split("_")[:-1])
            with open(file, "r", encoding="utf-8") as f:
                data = json.load(f)
            captions = data["captions"]
            dir_path = PLAYGROUND_PATH / "val_data" / clip_name
            dir_path.mkdir(parents=True, exist_ok=True)
            for caption in captions:
                frame_name = caption["frame_name"]
                image_path = hanwoo_path_reader.get_images_paths(
                    original_video_name, [frame_name]
                )
                assert len(image_path) == 1
                shutil.copy(image_path[0], dir_path / frame_name)
        elif clip_name in test_clips_set:
            original_video_name = "_".join(file.stem.split(".")[0].split("_")[:-1])
            with open(file, "r", encoding="utf-8") as f:
                data = json.load(f)
            captions = data["captions"]
            dir_path = PLAYGROUND_PATH / "test_data" / clip_name
            dir_path.mkdir(parents=True, exist_ok=True)
            for caption in captions:
                frame_name = caption["frame_name"]
                image_path = hanwoo_path_reader.get_images_paths(
                    original_video_name, [frame_name]
                )
                assert len(image_path) == 1
                shutil.copy(image_path[0], dir_path / frame_name)
