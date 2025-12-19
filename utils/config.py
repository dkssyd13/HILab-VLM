import yaml
from pathlib import Path
from typing import Dict, Any



def parse_yaml_config() -> Dict[str, Any]:
    current_file_path = Path(__file__)
    project_root_path = current_file_path.resolve().parents[1]
    config_path = project_root_path / "config.yaml"
    try:
        with open(config_path, 'r', encoding='utf-8') as file:
            config = yaml.safe_load(file)
            return config if config is not None else {}
    except FileNotFoundError:
        raise FileNotFoundError(f"설정 파일을 찾지 못했습니다. 경로: {config_path}")
    except yaml.YAMLError as e:
        raise ValueError(f"YAML 파일을 파싱하지 못했습니다. 에러: {e}")
    except Exception as e:
        raise Exception(f"예상하지 못한 에러: {e}")
