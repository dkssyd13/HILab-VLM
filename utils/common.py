from api.gemini import GoogleApiCaller
from pathlib import Path
from utils.hanwoo import HanwooPathReader


def get_prompt(config, is_phase2: bool = False):
    if not is_phase2:
        prompt_dir = config["prompt"]["phase1"]
    else:
        prompt_dir = config["prompt"]["phase2"]
    with open(prompt_dir, "r", encoding="utf-8") as f:
        prompt = f.read()
    return prompt


def get_hanwoo_reader(config):
    HANWOO_ROOT = Path(config["data"]["hanwoo_root_dir"])
    if not HANWOO_ROOT.exists():
        raise FileNotFoundError(f"Hanwoo root directory not found: {HANWOO_ROOT}")
    return HanwooPathReader(root_dir=HANWOO_ROOT)


def get_api_caller(config, is_phase2: bool = False):
    PROMPT = get_prompt(config, is_phase2)
    MODEL_NAME = config["api"]["model_name"]
    TEMPERATURE = config["api"]["temperature"]
    TOP_P = config["api"]["topP"]
    MAX_RETRIES = config["api"].get("max_retries", 6)
    TOKENS_PER_BATCH = config["api"].get("tokens_per_batch", 500000)
    if not is_phase2:
        LABELS_DIR = Path(config["gen"]["phase1"]["labels_dir"])
    else:
        LABELS_DIR = Path(config["gen"]["phase2"]["labels_dir"])
    RAW_RESPONSES_DIR = Path(config["api"]["raw_responses_dir"])
    RAW_UPLOADED_DIR = Path(config["api"]["raw_uploaded_dir"])

    if MODEL_NAME == "gemini-2.5-pro":
        MAX_ENQUEUE_TOKENS = 5000000
    elif MODEL_NAME == "gemini-2.5-flash":
        MAX_ENQUEUE_TOKENS = 3000000
    else:
        raise ValueError(
            f"Model name {MODEL_NAME} not supported. Only gemini-2.5-pro and gemini-2.5-flash are supported."
        )

    return GoogleApiCaller(
        model_name=MODEL_NAME,
        system_prompt=PROMPT,
        labels_dir=LABELS_DIR,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_retries=MAX_RETRIES,
        max_enqueue_tokens=MAX_ENQUEUE_TOKENS,
        tokens_per_batch=TOKENS_PER_BATCH,
        raw_responses_dir=RAW_RESPONSES_DIR,
        raw_uploaded_dir=RAW_UPLOADED_DIR,
    )
