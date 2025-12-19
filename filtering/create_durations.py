from dotenv import load_dotenv

from utils.config import parse_yaml_config
from utils.hanwoo import HanwooPathReader
import json
from pathlib import Path
from tqdm import tqdm


def create_durations():
    config = parse_yaml_config()
    start_duration = config["durations"]["start_duration"]
    end_duration = config["durations"]["end_duration"]
    hanwoo_root = Path(config["data"]["hanwoo_root_dir"])
    if not hanwoo_root.exists():
        raise FileNotFoundError(f"Hanwoo root directory not found: {hanwoo_root}")

    for duration in tqdm(range(start_duration, end_duration+1), desc="Processing durations", position=0):
        hanwoo_path_reader = HanwooPathReader(root_dir= hanwoo_root, duration = duration)

        last_video_name = None
        cur_clips_in_video = 0
        for _, annotations_dict_list in tqdm(hanwoo_path_reader, desc=f"Processing hanwoo for duration {duration}", position=1, leave=False):
            video_name = annotations_dict_list[0]
            if video_name != last_video_name:
                last_video_name = video_name
                cur_clips_in_video = 0
            cur_clips_in_video += 1
            annotation_type = annotations_dict_list[1]["annotation_type"]
            clip_data = {
                "video_name": video_name,
                "annotation_type": annotation_type,
                "annotations": []
            }
            for annotation in annotations_dict_list[1:]:
                clip_data["annotations"].append(annotation)

            CLIPS_PATH = Path(f"{config['durations']['clips_dir']}/{duration}")
            CLIPS_PATH.mkdir(parents=True, exist_ok=True)
            file_name = f"{video_name}_{cur_clips_in_video}.json"
            with open(CLIPS_PATH / file_name, "w") as f:
                json.dump(clip_data, f, ensure_ascii=False, indent=4)



if __name__ == "__main__":
    load_dotenv()
    create_durations()