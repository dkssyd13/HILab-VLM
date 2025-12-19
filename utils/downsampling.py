import json
from pathlib import Path
from collections import defaultdict, Counter
import random
from tqdm import tqdm
from utils.config import parse_yaml_config

config = parse_yaml_config()
# ============ 설정 변수 ============

DOWNSAMPLE_RATIO = config["downsampling"]["ratio"]  # 다운샘플링 비율 (남길 비율)
RARE_THRESHOLD = config["downsampling"]["rare_threshold"]  # 희소 레이블 임계값 (10% 이하면 희소)
LABELS_PHASE2_DIR = Path(config["gen"]["phase2"]["labels_dir"])
FILTERED_CLIPS_DIR = Path(config["downsampling"]["filtered_clips_dir"])
OUTPUT_DIR = Path(config["downsampling"]["output_dir"])
RANDOM_SEED = config["downsampling"]["random_seed"]
# ===================================

random.seed(RANDOM_SEED)


def get_question_type(question: str) -> str:
    """질문 텍스트를 기반으로 질문 유형을 분류"""
    question_lower = question.lower()

    if (
        "요약" in question
        or "summarize" in question_lower
        or "overall" in question_lower
    ):
        return "전반적_요약"
    elif (
        "시간" in question
        or "변화" in question
        or "time" in question_lower
        or "over time" in question_lower
        or "changes" in question_lower
    ):
        return "시간_변화"
    elif (
        "위치" in question
        or "비교" in question
        or "location" in question_lower
        or "compare" in question_lower
        or "each location" in question_lower
    ):
        return "위치별_비교"
    elif (
        "주목" in question
        or "noteworthy" in question_lower
        or "most" in question_lower
        or "single cow" in question_lower
    ):
        return "주목할만한_행동"
    elif (
        "패턴" in question
        or "경향" in question
        or "pattern" in question_lower
        or "tendenc" in question_lower
        or "analyze" in question_lower
    ):
        return "패턴_분석"
    else:
        return "기타"


def extract_actions_from_filtered_clips(clip_name: str) -> set:
    """filtered_clips 디렉토리에서 해당 클립의 행동 라벨들을 추출"""
    clip_file = FILTERED_CLIPS_DIR / f"{clip_name}.json"

    if not clip_file.exists():
        # print(f"Warning: Clip file not found for {clip_name}")
        return set()

    with open(clip_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    actions = set()
    for annotation in data.get("annotations", []):
        for keypoint in annotation.get("keypoints", []):
            label = keypoint.get("label", "")
            if label:
                actions.add(label)

    return actions


def get_all_action_counts():
    """모든 filtered clips에서 행동 라벨 개수를 세기"""
    action_counts = Counter()

    print("행동 라벨 카운트 중...")
    for clip_file in tqdm(
        list(FILTERED_CLIPS_DIR.glob("*.json")), desc="행동 라벨 수집"
    ):
        with open(clip_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        for annotation in data.get("annotations", []):
            for keypoint in annotation.get("keypoints", []):
                label = keypoint.get("label", "")
                if label:
                    action_counts[label] += 1

    return action_counts


def load_all_qna_data():
    """모든 QnA 데이터를 로드하고 질문 유형 × 행동 라벨 조합으로 분류

    주의: 한국어와 영어 QnA 쌍을 하나의 단위로 처리 (language를 키에 포함하지 않음)
    """
    # 데이터 구조: {(question_type, action_label): [(file_path, qna_index), ...]}
    qna_by_combination = defaultdict(list)

    print("\nPhase2 라벨 파일 로딩 중...")
    phase2_files = list(LABELS_PHASE2_DIR.glob("*.json"))

    for file_path in tqdm(phase2_files, desc="파일 처리"):
        clip_name = file_path.stem

        # 해당 클립의 행동 라벨 추출 (filtered_clips에서)
        actions = extract_actions_from_filtered_clips(clip_name)

        if not actions:
            continue

        # Phase2 QnA 데이터 로드
        with open(file_path, "r", encoding="utf-8") as f:
            phase2_data = json.load(f)

        # 한국어 QnA를 기준으로 처리 (한국어/영어 쌍으로 처리)
        if "kr" in phase2_data:
            for qna_idx, qna in enumerate(phase2_data["kr"]):
                question = qna.get("question", "")
                q_type = get_question_type(question)

                # 각 행동 라벨과 조합
                for action in actions:
                    combination = (q_type, action)
                    qna_by_combination[combination].append(
                        {
                            "file_path": file_path,
                            "clip_name": clip_name,
                            "qna_index": qna_idx,
                            "question_type": q_type,
                            "action": action,
                        }
                    )

    return qna_by_combination


def identify_rare_actions(action_counts, rare_threshold):
    """희소 행동 라벨 식별"""
    total_count = sum(action_counts.values())

    rare_actions = set()
    for action, count in action_counts.items():
        ratio = count / total_count
        if ratio <= rare_threshold:
            rare_actions.add(action)

    print("\n=== 행동 라벨 통계 ===")
    print(f"총 행동 종류: {len(action_counts)}")
    print(f"총 행동 인스턴스 수: {total_count}")
    print(f"희소 행동 수 (전체의 {rare_threshold * 100}% 이하): {len(rare_actions)}")

    print("\n=== 모든 행동 라벨 분포 ===")
    for action, count in action_counts.most_common():
        ratio = (count / total_count) * 100
        is_rare = "★ 희소" if action in rare_actions else ""
        print(f"  {action}: {count} ({ratio:.2f}%) {is_rare}")

    print("\n희소 행동 라벨 목록:")
    for action in sorted(rare_actions):
        count = action_counts[action]
        percentage = (count / total_count) * 100
        print(f"  {action}: {count} ({percentage:.2f}%)")

    return rare_actions


def downsample_qna_data(qna_by_combination, rare_actions, downsample_ratio):
    """QnA 데이터 다운샘플링

    중요:
    1. 하나의 QnA가 여러 행동 라벨을 가질 수 있으므로,
       QnA가 하나라도 희소 행동 라벨을 포함하면 반드시 보존해야 함
    2. 한국어/영어 QnA 쌍을 하나의 단위로 처리 (함께 제거하거나 보존)
    """
    # 먼저 모든 QnA를 추적 (file_path, qna_index) -> 속한 행동들
    qna_to_actions = defaultdict(set)

    for combination, qna_list in qna_by_combination.items():
        q_type, action = combination
        for qna_info in qna_list:
            qna_key = (qna_info["file_path"], qna_info["qna_index"])
            qna_to_actions[qna_key].add(action)

    # 각 QnA가 희소 행동에 속하는지 확인
    qna_must_keep = set()
    for qna_key, actions in qna_to_actions.items():
        # 하나라도 희소 행동에 속하면 보존
        if any(action in rare_actions for action in actions):
            qna_must_keep.add(qna_key)

    print("\n=== 다운샘플링 시작 ===")
    print(f"희소 행동으로 인해 보존되는 QnA 쌍: {len(qna_must_keep)} (한국어+영어)")

    # 비희소 QnA들을 수집
    non_rare_qnas = []
    for qna_key in qna_to_actions:
        if qna_key not in qna_must_keep:
            non_rare_qnas.append(qna_key)

    # 전체 목표 개수 계산 (전체 QnA의 downsample_ratio)
    total_qnas = len(qna_to_actions)
    target_total = int(total_qnas * downsample_ratio)

    # 희소 QnA를 제외한 나머지 자리 계산
    # 만약 희소 QnA가 이미 목표보다 많으면, 비희소는 0개 유지
    keep_count = max(0, target_total - len(qna_must_keep))

    # 비희소 QnA 중에서 유지할 개수가 전체 비희소보다 많을 수 없음
    keep_count = min(keep_count, len(non_rare_qnas))

    # 랜덤하게 유지할 QnA 선택
    keep_qnas = set(random.sample(non_rare_qnas, keep_count))

    # 제거할 QnA 목록 생성 (한국어와 영어 모두 제거)
    qna_to_remove = defaultdict(set)
    for qna_key in non_rare_qnas:
        if qna_key not in keep_qnas:
            file_path, qna_idx = qna_key
            qna_to_remove[file_path].add(qna_idx)

    print(
        f"전체 QnA: {total_qnas} (희소: {len(qna_must_keep)}, 비희소: {len(non_rare_qnas)})"
    )
    print(f"목표 유지 개수 (전체의 {downsample_ratio * 100:.1f}%): {target_total}")
    print(f"희소 QnA 보존: {len(qna_must_keep)}")
    print(f"비희소 QnA에서 유지: {keep_count} / {len(non_rare_qnas)}")
    print(
        f"최종 보존: {len(qna_must_keep) + keep_count} / {total_qnas} (한국어+영어 쌍)"
    )

    return qna_to_remove


def save_downsampled_data(qna_to_remove):
    """다운샘플링된 데이터를 저장

    한국어와 영어 QnA를 동일한 인덱스로 함께 제거
    QnA가 없는 파일은 저장하지 않음
    """
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

    print("\n=== 다운샘플링된 데이터 저장 ===")

    phase2_files = list(LABELS_PHASE2_DIR.glob("*.json"))
    saved_files = 0
    skipped_empty_files = 0

    for file_path in tqdm(phase2_files, desc="파일 저장"):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 이 파일에서 제거할 QnA 인덱스들 (한국어/영어 공통)
        remove_indices = qna_to_remove.get(file_path, set())

        # 새로운 데이터 구조
        new_data = {}

        for lang in ["kr", "en"]:
            if lang not in data:
                continue

            # 제거할 인덱스가 아닌 QnA만 유지 (한국어와 영어 동일한 인덱스 제거)
            new_data[lang] = [
                qna for idx, qna in enumerate(data[lang]) if idx not in remove_indices
            ]

        # QnA가 없는 파일은 저장하지 않음
        if not new_data.get("kr", []) and not new_data.get("en", []):
            skipped_empty_files += 1
            continue

        # 저장
        output_file = OUTPUT_DIR / file_path.name
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(new_data, f, ensure_ascii=False, indent=2)
        saved_files += 1

    print(f"다운샘플링된 데이터가 {OUTPUT_DIR}에 저장되었습니다.")
    print(f"저장된 파일: {saved_files}개")
    print(f"건너뛴 빈 파일: {skipped_empty_files}개")


def main():
    print("다운샘플링 설정:")
    print(
        f"  - 다운샘플링 비율: {DOWNSAMPLE_RATIO} ({DOWNSAMPLE_RATIO * 100:.1f}% 유지)"
    )
    print(
        f"  - 희소 레이블 임계값: {RARE_THRESHOLD} ({RARE_THRESHOLD * 100:.1f}% 이하)"
    )
    print(f"  - Phase2 라벨 디렉토리: {LABELS_PHASE2_DIR}")
    print(f"  - 필터링된 클립 디렉토리: {FILTERED_CLIPS_DIR}")
    print(f"  - 출력 디렉토리: {OUTPUT_DIR}")
    print(f"  - 랜덤 시드: {RANDOM_SEED}")

    # 1. 모든 행동 라벨 개수 세기
    action_counts = get_all_action_counts()

    # 2. 희소 행동 식별
    rare_actions = identify_rare_actions(action_counts, RARE_THRESHOLD)

    # 3. 모든 QnA 데이터 로드 및 분류
    qna_by_combination = load_all_qna_data()

    # 4. 다운샘플링
    qna_to_remove = downsample_qna_data(
        qna_by_combination, rare_actions, DOWNSAMPLE_RATIO
    )

    # 5. 결과 저장
    save_downsampled_data(qna_to_remove)

    # 6. 최종 통계
    print("\n=== 최종 통계 ===")

    # 고유한 QnA 개수 계산 (한국어/영어 쌍으로 계산)
    unique_qnas = set()
    for combination, qna_list in qna_by_combination.items():
        for qna_info in qna_list:
            qna_key = (qna_info["file_path"], qna_info["qna_index"])
            unique_qnas.add(qna_key)

    original_total = len(unique_qnas)

    # 제거된 QnA 개수 계산
    removed_count = sum(len(indices) for indices in qna_to_remove.values())

    downsampled_total = original_total - removed_count

    print(f"원본 QnA 쌍 수 (한국어+영어): {original_total}")
    print(f"다운샘플링 후 QnA 쌍 수: {downsampled_total}")
    print(f"제거된 QnA 쌍 수: {removed_count}")
    print(f"유지 비율: {downsampled_total / original_total * 100:.2f}%")
    print("\n참고: 1개 QnA 쌍 = 한국어 QnA 1개 + 영어 QnA 1개")


if __name__ == "__main__":
    main()
