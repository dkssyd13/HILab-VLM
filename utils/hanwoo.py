from collections import defaultdict
from pathlib import Path
import random
import xml.etree.ElementTree as ET
import os
from typing import Iterator


class HanwooPathReader:
    def __init__(
            self,
            root_dir: Path,
            data_split: str = "Training",
            duration: int = 3,
            min_duration: int = 3,
            max_duration: int = 10,
    ):
        """
        Initialize the HanwooPathReader object.

        Args:
            root_dir: The root directory of the data.
            data_split: The data split to use.
            duration: The duration in seconds of the clips. (if set, min_duration and max_duration will be ignored)
            min_duration: The minimum duration in seconds of the clips. (if duration is set, this will be ignored)
            max_duration: The maximum duration in seconds of the clips. (if duration is set, this will be ignored)
        """
        if data_split == "Training":
            self.data_split = "1.Training"
        elif data_split == "Validation":
            self.data_split = "2.Validation"
        else:
            raise ValueError(
                f"Invalid data_split: {data_split}. It should be 'Training' or 'Validation'."
            )

        # self.batch = batch
        # self.already_processed_videos = already_processed_videos
        self.root_dir = root_dir / self.data_split
        self.data = defaultdict(dict)
        self._init_data_paths()
        self.fps = 30
        self.duration = duration
        self.min_duration = min_duration
        self.max_duration = max_duration
        random.seed(1301)

    def _init_data_paths(self):
        FRAME_DATA_PATTERN = "**/*.jpg"
        LABEL_DATA_PATTERN = "**/*.xml"
        for frame_path in self.root_dir.glob(FRAME_DATA_PATTERN):
            # frame_path ex: C:\Users\user02\HiLab\data\107.지능형 스마트축사 통합 데이터(한우)\01.데이터\1.Training\1.원천데이터_240426_add\02.폴리곤\TS01\02.새봄농장\F.암소(번식우)\01.육성우\C02_F01_20210801_0710_0719\frame_000000.jpg
            original_video_path = frame_path.parent
            # if original_video_path.name in self.already_processed_videos:
            #     continue

            if "키포인트" not in str(frame_path):
                continue
            self.data["raw_data"][original_video_path.name] = original_video_path
        for label_path in self.root_dir.glob(LABEL_DATA_PATTERN):
            original_video_path = label_path.parent
            # if original_video_path.name in self.already_processed_videos:
            #     continue

            if "키포인트" not in str(label_path):
                continue
            self.data["labels"][original_video_path.name] = original_video_path

    def read_as_posix(self, frames_path: Path) -> str:
        # parts: ('C:\\', 'Users', 'user02', 'HiLab', 'data', '107.지능형 스마트축사 통합 데이터(한우)', '01.데이터', '1.Training', '1.원천데이터_240426_add', '02.폴리곤', 'TS01', '02.새봄농장', 'F.암소(번식우)', '01.육성우', 'C02_F01_20210801_0719_0724')
        parts = frames_path.parts
        parts = parts[parts.index("01.데이터") + 1:]
        frames_path = Path(*parts)
        return frames_path.as_posix()

    def __iter__(self) -> Iterator[tuple[list[Path], list[dict]]]:
        """프레임 파일과 해당 프레임의 애노테이션 딕셔너리를 반환"""

        for original_video_name, frames_path in self.data["raw_data"].items():
            annotation_type = None
            if "폴리곤" in str(frames_path):
                # We don't use polygon annotations for now.
                # annotation_type = "polygon"
                continue
            elif "바운딩박스" in str(frames_path):
                # We don't use bbox annotations for now.
                # annotation_type = "bbox"
                continue
            elif "키포인트" in str(frames_path):
                annotation_type = "keypoint"
            else:
                raise ValueError(f"Invalid annotation type: {frames_path.name}")

            # 해당 비디오의 레이블 경로가 존재하는지 확인
            if original_video_name not in self.data["labels"]:
                continue

            label_path = self.data["labels"][original_video_name]

            # XML 파일 찾기 (일반적으로 하나의 XML 파일이 있음)
            xml_files = list(label_path.glob("*.xml"))
            if not xml_files:
                continue

            xml_file = xml_files[0]  # 첫 번째 XML 파일 사용
            xml_root = self.parse_xml_file(xml_file)

            frames_iterdir = sorted(
                (f for f in frames_path.iterdir() if not ("_" in f.name and "-" in f.name)),
                key=lambda p: self.parse_filename(p.name)
            )

            if len(frames_iterdir) < 2:
                continue

            interval = self.parse_filename(frames_iterdir[1].name) - self.parse_filename(frames_iterdir[0].name)
            if interval < 10:
                continue

            # 전체 프레임을 처음부터 끝까지 순회하면서 여러 개의 클립으로 나누기
            current_idx = 0

            while current_idx < len(frames_iterdir):
                # 각 클립마다 랜덤한 duration 선택 (3~10초)
                if self.duration is not None:
                    duration = self.duration * self.fps
                else:
                    duration = random.randint(self.min_duration, self.max_duration) * self.fps

                frames = []
                annotations = [original_video_name]

                start_frame_path = frames_iterdir[current_idx]
                start_frame_number = self.parse_filename(start_frame_path.name)

                # 현재 시작점부터 duration만큼의 프레임 수집
                for idx in range(current_idx, len(frames_iterdir)):
                    frame_path = frames_iterdir[idx]
                    frame_name = frame_path.name
                    frame_number = self.parse_filename(frame_name)

                    # duration 범위를 벗어나면 중단
                    if frame_number - start_frame_number >= duration:
                        break

                    # XML에서 해당 프레임의 애노테이션 추출
                    try:
                        annotation = self.parse_xml_annotations(
                            xml_root, frame_name, annotation_type
                        )
                    except Exception as e:
                        print(f"Error parsing XML file {frame_path}: {e}")
                        raise e

                    frames.append(frame_path)
                    annotations.append(annotation)
                    current_idx = idx + 1

                if len(frames) > 2:
                    first_frame_number = self.parse_filename(frames[0].name)
                    last_frame_number = self.parse_filename(frames[-1].name)
                    interval = last_frame_number - first_frame_number
                    if interval >= self.fps - 1:
                        yield frames, annotations

    def parse_filename(self, filename):
        """
        Parse the frame number from the filename.
        형태: frame_x.jpg
        예: frame_00020.jpg
        """
        # .jpg 확장자 제거
        name_without_ext = os.path.splitext(filename)[0]

        if "-" in name_without_ext:
            # '-'로 분할
            parts = name_without_ext.split("-")
        elif "_" in name_without_ext:
            # '_'로 분할
            parts = name_without_ext.split("_")
        else:
            raise ValueError(f"Invalid filename: {filename}")

        if len(parts) != 2:
            raise ValueError(f"Invalid filename: {filename}")
            # return None

        try:
            frame_number = int(parts[1])
        except ValueError as e:
            raise e
        return frame_number

    def parse_xml_file(self, xml_file_path: Path):
        tree = ET.parse(xml_file_path)
        root = tree.getroot()
        return root

    def parse_xml_annotations(
            self, root: ET.Element, frame_name: str, annotation_type: str = "keypoint"
    ):
        try:
            image_elem = None

            for image in root.findall(".//image"):
                frame_number_xml = self.parse_filename(image.get("name"))
                frame_number = self.parse_filename(frame_name)
                if frame_number_xml == frame_number:
                    image_elem = image
                    break

            if image_elem is None:
                raise ValueError(f"Missing image element. {frame_name=}")
                # return None

            # 애노테이션 정보 추출
            annotations = self._extract_frame_info(
                image_elem, frame_name, annotation_type
            )

            if annotation_type == "bbox":
                # annotations['boxes'] = self._parse_bbox_annotations(image_elem)
                raise NotImplementedError("We don't use bbox annotations for now.")
            elif annotation_type == "polygon":
                annotations["polygons"] = self._parse_polygon_annotations(image_elem)
            elif annotation_type == "keypoint":
                annotations["keypoints"] = self._parse_keypoint_annotations(image_elem)

            return annotations
        except Exception as e:
            print(f"Error parsing XML file {root.get('name')}: {e}")
            raise e

    def _extract_frame_info(
            self, image_elem: ET.Element, frame_name: str, annotation_type: str
    ):
        frame_id = image_elem.get("id")
        width = image_elem.get("width")
        height = image_elem.get("height")
        if frame_id is None:
            raise ValueError(f"Missing 'id' attribute in image element. {frame_id=}")
        if width is None or height is None:
            raise ValueError(
                f"Missing 'width' or 'height' attribute in image element. {width=} {height=}"
            )
        return {
            "frame_id": int(frame_id),
            "annotation_type": annotation_type,
            "frame_name": frame_name,
            "width": int(width),
            "height": int(height),
        }

    def _parse_bbox_annotations(self, image_elem: ET.Element):
        """XML 파일에서 특정 프레임의 바운딩 박스 애노테이션을 파싱하여 딕셔너리로 반환"""
        boxes = []
        # 바운딩 박스 정보 추출
        for box in image_elem.findall("box"):
            xtl = box.get("xtl")
            ytl = box.get("ytl")
            xbr = box.get("xbr")
            ybr = box.get("ybr")
            if xtl is None or ytl is None or xbr is None or ybr is None:
                raise ValueError(
                    f"One or more box coordinates (xtl, ytl, xbr, ybr) are None: xtl={xtl}, ytl={ytl}, xbr={xbr}, ybr={ybr}"
                )
            box_info = {
                "label": box.get("label"),
                "occluded": int(box.get("occluded", 0)),
                "source": box.get("source"),
                "xtl": float(xtl),
                "ytl": float(ytl),
                "xbr": float(xbr),
                "ybr": float(ybr),
                "z_order": int(box.get("z_order", 0)),
            }
            boxes.append(box_info)

        return boxes

    def _parse_polygon_annotations(self, image_elem: ET.Element):
        polygons = []
        # 폴리곤 정보 추출
        for polygon in image_elem.findall("polygon"):
            # points 문자열을 파싱하여 좌표 리스트로 변환
            points_str = polygon.get("points", "")
            points = []
            if points_str:
                point_pairs = points_str.split(";")
                for pair in point_pairs:
                    if "," in pair:
                        x, y = pair.split(",")
                        points.append([float(x), float(y)])

            polygon_info = {
                "label": polygon.get("label"),
                "occluded": int(polygon.get("occluded", 0)),
                "source": polygon.get("source"),
                "points": points,  # [[x1, y1], [x2, y2], ...] 형태의 좌표 리스트
                "z_order": int(polygon.get("z_order", 0)),
            }
            polygons.append(polygon_info)

        return polygons

    def _parse_keypoint_annotations(self, image_elem: ET.Element):
        """XML 파일에서 특정 프레임의 키포인트 애노테이션을 파싱하여 딕셔너리로 반환"""
        keypoints = []
        # 키포인트 정보 추출
        for points in image_elem.findall("points"):
            # points 문자열을 파싱하여 좌표 리스트로 변환
            points_str = points.get("points", "")
            coordinates = []
            if points_str:
                point_pairs = points_str.split(";")
                for pair in point_pairs:
                    if "," in pair:
                        x, y = pair.split(",")
                        coordinates.append([float(x), float(y)])

            keypoint_info = {
                "label": points.get("label"),
                "occluded": int(points.get("occluded", 0)),
                "source": points.get("source"),
                "points": coordinates,  # [[x1, y1], [x2, y2], ...] 형태의 좌표 리스트
                "z_order": int(points.get("z_order", 0)),
            }
            keypoints.append(keypoint_info)

        return keypoints

    def get_video_path(self, video_name: str, label_type: str = "keypoint"):
        if label_type != "keypoint":
            raise ValueError(f"Invalid label type: {label_type}")
        found_paths = []
        for path in self.root_dir.rglob(video_name):
            if "원천데이터_" in str(path):
                found_paths.append(path)

        if len(found_paths) != 1:
            raise ValueError(f"Invalid video name: {video_name}. Found {len(found_paths)} paths. {found_paths=}")

        result = found_paths[0]
        if result is None or not result.is_dir() or not result.exists():
            raise FileNotFoundError(f"Video path not found for {video_name}. {result=}")

        return result

    def get_images_paths(self, video_name: str, frame_names: list[str], annotation_type: str = "keypoint"):
        if annotation_type != "keypoint":
            raise ValueError(f"Invalid annotation type: {annotation_type}")
        VIDEO_FOUND_PATHS = []
        for path in self.root_dir.rglob(video_name):
            if "원천데이터_" in str(path) and "키포인트" in str(path):
                VIDEO_FOUND_PATHS.append(path)
        if len(VIDEO_FOUND_PATHS) != 1:
            raise ValueError(
                f"Invalid video name: {video_name}. Found {len(VIDEO_FOUND_PATHS)} paths. {VIDEO_FOUND_PATHS=}")

        IMAGES_PATHS = []

        for frame_name in frame_names:
            frame_path = VIDEO_FOUND_PATHS[0] / frame_name
            if not frame_path.exists() or not frame_path.is_file():
                raise FileNotFoundError(f"Frame path not found for {frame_name}. {frame_path=}")
            IMAGES_PATHS.append(frame_path)
        return IMAGES_PATHS

    def get_label_path(self, video_name: str, label_type: str = "keypoint"):
        if label_type != "keypoint":
            raise ValueError(f"Invalid label type: {label_type}")
        found_paths = []
        for path in self.root_dir.rglob(video_name):
            if "라벨링데이터_" in str(path):
                found_paths.append(path)
        if len(found_paths) != 1:
            raise ValueError(f"Invalid video name: {video_name}. Found {len(found_paths)} paths. {found_paths=}")
        result = found_paths[0] / "annotations.xml"
        if result is None or not result.is_file() or not result.exists():
            raise FileNotFoundError(f"Label file not found for {video_name}. {result=}")
        return result
