from utils.config import parse_yaml_config
import json
from pathlib import Path
from collections import Counter
from tqdm import tqdm


def get_clip_labels(clip_data):
    clip_labels = set()

    for annotation in clip_data.get("annotations", []):
        for keypoint in annotation.get("keypoints", []):
            label = keypoint.get("label", "")
            if label:
                clip_labels.add(label)

    return clip_labels


def filter_clips_by_duration():
    config = parse_yaml_config()
    clips_path = Path(config["filtering"]["clips_dir"])
    output_base_path = Path(config["filtering"]["output_base_dir"])
    output_base_path.mkdir(parents=True, exist_ok=True)

    # Duration 폴더 찾기
    duration_folders = sorted([d for d in clips_path.iterdir() if d.is_dir()],
                              key=lambda x: int(x.name))

    print("=" * 80)
    print("Duration별 하나의 레이블만 있는 클립 필터링")
    print("=" * 80)
    print(f"발견된 duration 폴더: {[d.name for d in duration_folders]}\n")

    # 전체 통계
    total_stats = {
        'total_clips': 0,
        'filtered_clips': 0,
        'only_one_label_clips': 0
    }

    duration_results = {}

    # 각 duration 폴더 처리
    for duration_folder in tqdm(duration_folders, desc="Processing duration folders", position=0):
        duration = duration_folder.name
        print(f"\n{'=' * 80}")
        print(f"Duration {duration}초 처리 중...")
        print(f"{'=' * 80}")

        # 출력 디렉토리 생성
        output_dir = output_base_path / duration
        output_dir.mkdir(parents=True, exist_ok=True)

        # JSON 파일 찾기
        json_files = list(duration_folder.glob("*.json"))
        print(f"총 클립 파일 수: {len(json_files)}")

        # 필터링 수행
        filtered_clips = []
        only_one_label_clips = []
        label_distribution = Counter()

        for json_file in tqdm(json_files, desc="Processing json files", position=1, leave=False):
            with open(json_file, 'r', encoding='utf-8') as f:
                clip_data = json.load(f)

            # 클립의 모든 레이블 추출
            clip_labels = get_clip_labels(clip_data)

            # 레이블 분포 업데이트
            for label in clip_labels:
                label_distribution[label] += 1

            # Standing만 있는 클립인지 확인
            # if clip_labels == {"Standing"}:
            if len(clip_labels) == 1:
                only_one_label_clips.append(json_file.name)
            elif clip_labels:  # 다른 레이블이 포함된 클립
                filtered_clips.append({
                    'file': json_file,
                    'data': clip_data,
                    'labels': clip_labels
                })

        # 필터링된 클립 저장
        for clip_info in tqdm(filtered_clips, desc="Saving filtered clips", position=2, leave=False):
            output_file = output_dir / clip_info['file'].name
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(clip_info['data'], f, ensure_ascii=False, indent=2)

        # 통계 정보 출력
        print(f"\n--- 필터링 결과 ---")
        print(f"총 클립 수: {len(json_files)}")
        print(f"하나의 레이블만 있는 클립: {len(only_one_label_clips)} ({len(only_one_label_clips) / len(json_files) * 100:.1f}%)")
        print(f"필터링된 클립 (저장됨): {len(filtered_clips)} ({len(filtered_clips) / len(json_files) * 100:.1f}%)")

        print(f"\n--- 레이블 분포 ---")
        for label, count in label_distribution.most_common():
            print(f"  {label}: {count}개 클립")

        # 하나의 레이블만 있는 클립 샘플 출력
        if only_one_label_clips:
            print(f"\n--- 하나의 레이블만 있는 클립 샘플 (처음 5개) ---")
            for clip_name in only_one_label_clips[:5]:
                print(f"  - {clip_name}")

        print(f"\n저장 위치: {output_dir.absolute()}")

        # 전체 통계 업데이트
        total_stats['total_clips'] += len(json_files)
        total_stats['filtered_clips'] += len(filtered_clips)
        total_stats['only_one_label_clips'] += len(only_one_label_clips)

        # Duration별 결과 저장
        duration_results[duration] = {
            'total_clips': len(json_files),
            'filtered_clips': len(filtered_clips),
            'only_one_label_clips': len(only_one_label_clips),
            'label_distribution': dict(label_distribution),
            'output_dir': str(output_dir.absolute())
        }

    # 전체 요약 출력
    print_summary(total_stats, duration_results)

    return duration_results


def print_summary(total_stats, duration_results):
    """전체 요약 통계를 출력합니다."""
    print("\n" + "=" * 80)
    print("전체 요약")
    print("=" * 80)

    print(f"\n총 처리된 클립: {total_stats['total_clips']:,}개")
    print(f"하나의 레이블만 있는 클립 (제외됨): {total_stats['only_one_label_clips']:,}개 "
          f"({total_stats['only_one_label_clips'] / total_stats['total_clips'] * 100:.1f}%)")
    print(f"필터링된 클립 (저장됨): {total_stats['filtered_clips']:,}개 "
          f"({total_stats['filtered_clips'] / total_stats['total_clips'] * 100:.1f}%)")

    print(f"\n{'=' * 80}")
    print("Duration별 상세 통계")
    print(f"{'=' * 80}")
    print(f"{'Duration':<10} {'총 클립':<12} {'하나의 레이블만 있는 클립':<15} {'필터링됨':<12} {'비율':<10}")
    print("-" * 80)

    for duration in sorted(duration_results.keys(), key=lambda x: int(x)):
        result = duration_results[duration]
        total = result['total_clips']
        only_one_label = result['only_one_label_clips']
        filtered = result['filtered_clips']
        ratio = filtered / total * 100 if total > 0 else 0

        print(f"{duration + '초':<10} {total:<12} {only_one_label:<15} {filtered:<12} {ratio:.1f}%")

    print("=" * 80)


if __name__ == "__main__":
    results = filter_clips_by_duration() # (output_base_dir="results/filtered_clips/per_duration_only_one_label")
    print("\n✅ 필터링 완료!")