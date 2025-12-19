"""
배치 작업 완료를 기다렸다가 수동으로 결과를 다운로드하고 저장합니다.
"""
from utils.config import parse_yaml_config
import time
from pathlib import Path
from google import genai
import os
from dotenv import load_dotenv
import json
from datetime import datetime

load_dotenv()
config = parse_yaml_config()
FILE_PATH = Path(config["gen"]["phase1"]["labels_dir"])

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

batches = [batch for batch in client.batches.list()]

completed_states = set([
    'JOB_STATE_SUCCEEDED',
    'JOB_STATE_FAILED',
    'JOB_STATE_CANCELLED',
    'JOB_STATE_EXPIRED',
])

print(f"Total batches: {len(batches)}")

while True:
    all_completed = True
    not_completed = 0
    for batch_job in batches:
        if batch_job.state.name not in completed_states:
            all_completed = False
            not_completed += 1
    if all_completed:
        print("All jobs are in a completed state.")
        break
    else:
        print(f"All jobs are not in a completed state. {not_completed}/{len(batches)} jobs are not completed.")
    time.sleep(60)
    batches = [batch for batch in client.batches.list()]

time_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
error_batches = {}
for batch_job in batches:

    if batch_job.state.name == 'JOB_STATE_SUCCEEDED':

        # If batch job was created with a file
        if batch_job.dest and batch_job.dest.file_name:
            # Results are in a file
            result_file_name = batch_job.dest.file_name
            print(f"Results are in file: {result_file_name}")

            print("Downloading result file content...")
            file_content = client.files.download(file=result_file_name)
            # Process file_content (bytes) as needed
            # print(file_content.decode('utf-8'))

            # Save file_content to disk
            # Extract only the filename from the path (e.g., "files/batch-xxx" -> "batch-xxx")
            file_name_only = result_file_name.split('/')[-1]

            # Save as jsonl
            RAW_RESPONSES_PATH = Path("./results/batches/raw_responses") / time_stamp
            RAW_RESPONSES_PATH.mkdir(exist_ok=True, parents=True)
            output_file_jsonl = RAW_RESPONSES_PATH / f"result_{file_name_only}.jsonl"
            with open(output_file_jsonl, "wb") as f:
                f.write(file_content)
            print(f"\n결과 파일이 저장되었습니다 (JSONL): {output_file_jsonl}")

            # Convert jsonl to json and save
            try:
                for line in file_content.decode('utf-8').strip().split('\n'):
                    if line.strip():
                        obj = json.loads(line)
                        video_name = obj.get("key")
                        if "error" in obj:
                            print(f"⚠️  {video_name}: {obj['error']['message']}")
                            error_batches[video_name] = {
                                "batch": batch_job.name,
                                "error": obj['error']['message']
                            }
                            continue
                        response = obj.get("response", {}).get("candidates", [])[0] \
                            .get("content", {}).get("parts", [])[0].get("text")
                        response_json = json.loads(response)
                        FILE_PATH.mkdir(exist_ok=True, parents=True)
                        output_file_json = FILE_PATH / f"{video_name}.json"
                        with open(output_file_json, "w", encoding='utf-8') as f:
                            json.dump(response_json, f, ensure_ascii=False, indent=2)
                        print(f"결과 파일이 저장되었습니다 (JSON): {video_name}.json")
            except Exception as e:
                print(f"JSON 변환 중 오류 발생: {e}")

        # If batch job was created with inline request
        # (for embeddings, use batch_job.dest.inlined_embed_content_responses)
        elif batch_job.dest and batch_job.dest.inlined_responses:
            raise NotImplementedError("Inline responses are not implemented yet")
        else:
            print("No results found (neither file nor inline).")
    else:
        print(f"Job did not succeed. Final state: {batch_job.state.name}")
        if batch_job.error:
            # print(f"Error: {batch_job.error}")
            raise Exception(f"Error: {batch_job.error}")

    print(f"Job finished with state: {batch_job.state.name}")
    if batch_job.state.name == 'JOB_STATE_FAILED':
        # print(f"Error: {batch_job.error}")
        raise Exception(f"BATCH JOB FAILED: {batch_job.error}")

with open("json_error.json", "w", encoding='utf-8') as f:
    f.write(json.dumps(error_batches, ensure_ascii=False, indent=2))