import os
from pathlib import Path
from google import genai
from google.genai import types
import json
from typing import Union
from pydantic import BaseModel
from datetime import datetime
import time


class Object(BaseModel):
    id: int
    action: str
    approximate_location: str


class Caption(BaseModel):
    frame_name: str
    caption: str
    objects: list[Object]


class Response(BaseModel):
    captions: list[Caption]


class GoogleApiCaller:
    def __init__(
        self,
        model_name: str,
        system_prompt: str,
        labels_dir: str,
        temperature: float = 1.0,
        top_p: float = 0.95,
        max_retries: int = 6,
        max_enqueue_tokens: int = 5000000,
        tokens_per_batch: int = 500000,
        raw_responses_dir: str = "./results/batches/raw_responses",
        raw_uploaded_dir: str = "./results/batches/raw_uploaded",
    ):
        self._init_client()
        self.model_name = model_name
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.labels_dir = labels_dir
        self.top_p = top_p
        self.time_stamp = datetime.now().strftime("%Y%m%d")
        self.max_retries = max_retries
        self.max_enqueue_tokens = max_enqueue_tokens
        self.tokens_per_batch = tokens_per_batch
        self.raw_responses_dir = raw_responses_dir
        self.raw_uploaded_dir = raw_uploaded_dir

        # 토큰 추적을 위한 변수들
        self.active_batch_tokens = {}  # {batch_name: tokens}
        self.total_sent_batches = 0  # 전송한 배치 총 개수

    def _init_client(self):
        self.__client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    
    def _get_current_enqueued_tokens(self) -> int:
        """현재 대기 중인 배치들의 총 토큰 수를 반환합니다."""
        return sum(self.active_batch_tokens.values())
    
    def _cleanup_completed_batches(self):
        """완료된 배치들을 활성 목록에서 제거합니다."""
        try:
            completed_batches = []
            all_done = True
            for batch_name in list(self.active_batch_tokens.keys()):
                batch = self.__client.batches.get(name=batch_name)
                # 완료, 실패, 취소된 배치는 제거
                if batch.state and batch.state.name in ['JOB_STATE_SUCCEEDED', 'JOB_STATE_FAILED', 'JOB_STATE_CANCELLED', 'JOB_STATE_EXPIRED']:
                    self._convert_to_json_and_save(batch)
                    self.__client.batches.delete(name=batch_name)
                    completed_batches.append(batch_name)
                    print(f"✅ 배치 완료: {batch_name} (상태: {batch.state.name})")
                else:
                    all_done = False
            if all_done:
                files = self.__client.files.list()
                for f in files:
                    self.__client.files.delete(name=f.name)
            
            # 완료된 배치 제거
            for batch_name in completed_batches:
                tokens = self.active_batch_tokens.pop(batch_name, 0)
                print(f"🔓 토큰 해제: {batch_name} ({tokens:,} 토큰)")
                
        except Exception as e:
            print(f"⚠️  배치 정리 중 에러: {e}")
    
    def _convert_to_json_and_save(self, batch_job):
        result_file_name = batch_job.dest.file_name
        file_content = self.__client.files.download(file=result_file_name)
        file_name_only = result_file_name.split('/')[-1]
        
        time_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        RAW_RESPONSES_PATH = Path(self.raw_responses_dir) / time_stamp
        RAW_RESPONSES_PATH.mkdir(exist_ok=True, parents=True)
        output_file_jsonl = RAW_RESPONSES_PATH / f"result_{file_name_only}.jsonl"
        with open(output_file_jsonl, "wb") as f:
            f.write(file_content)

        error_batches = {}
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
                response = obj.get("response", {}).get("candidates", [])[0]\
                    .get("content", {}).get("parts", [])[0].get("text")
                response_json = json.loads(response)
                FILE_PATH = Path(self.labels_dir)
                FILE_PATH.mkdir(exist_ok=True, parents=True)
                output_file_json = FILE_PATH / f"{video_name}.json"
                with open(output_file_json, "w", encoding='utf-8') as f:
                    json.dump(response_json, f, ensure_ascii=False, indent=2)
        
        if error_batches:
            with open(f"json_error_{time_stamp}.json", "w", encoding='utf-8') as f:
                f.write(json.dumps(error_batches, ensure_ascii=False, indent=2))
    
    def _wait_for_token_space(self):
        """
        토큰 공간이 충분할 때까지 대기합니다.
        현재 토큰 + 다음 배치 토큰이 MAX를 초과하면 대기합니다.
        """
        current_tokens = self._get_current_enqueued_tokens()
        
        if current_tokens + self.tokens_per_batch > self.max_enqueue_tokens:
            print("\n⚠️  토큰 제한 도달!")
            print(f"   현재 사용 중: {current_tokens:,} 토큰")
            print(f"   다음 배치: {self.tokens_per_batch:,} 토큰")
            print(f"   최대 허용: {self.max_enqueue_tokens:,} 토큰")
            print(f"   활성 배치 수: {len(self.active_batch_tokens)}개")
            print("\n⏳ 진행 중인 작업이 완료될 때까지 대기합니다...")
            
            wait_count = 0
            while current_tokens + self.tokens_per_batch > self.max_enqueue_tokens:
                wait_count += 1
                wait_time_minutes = 5  # 5분마다 체크
                
                if wait_count == 1:
                    print(f"⏰ 대기 시작: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                
                print(f"🔄 {wait_time_minutes}분 후 배치 완료 상태 확인... (체크 {wait_count}회)")
                time.sleep(wait_time_minutes * 60)
                
                # 완료된 배치 정리
                self._cleanup_completed_batches()
                current_tokens = self._get_current_enqueued_tokens()
                
                print(f"📊 현재 토큰: {current_tokens:,} / {self.max_enqueue_tokens:,} ({current_tokens/self.max_enqueue_tokens*100:.1f}%)")
            
            print(f"✅ 토큰 공간 확보 완료: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"   사용 가능 토큰: {self.max_enqueue_tokens - current_tokens:,}\n")
    
    def _retry_with_exponential_backoff(self, func, *args, **kwargs):
        """
        Rate limit에 걸렸을 때 10분씩 증가하는 대기 시간으로 재시도합니다.
        
        Args:
            func: 실행할 함수
            *args, **kwargs: 함수에 전달할 인자
            
        Returns:
            함수 실행 결과
            
        Raises:
            Exception: 최대 재시도 횟수를 초과한 경우
        """
        
        for attempt in range(self.max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                # 429 에러 (Resource Exhausted) 또는 rate limit 관련 에러 확인
                error_message = str(e).lower()
                is_rate_limit_error = (
                    "429" in error_message or 
                    "rate limit" in error_message or
                    "resource exhausted" in error_message or
                    "quota exceeded" in error_message
                )
                
                if is_rate_limit_error and attempt < self.max_retries - 1:
                    # 10분, 20분, 30분, 40분, 50분, 60분 순으로 대기
                    retry_delay_minutes = (attempt + 1) * 10
                    retry_delay_seconds = retry_delay_minutes * 60
                    
                    print(f"⚠️  Rate limit 감지: {e}")
                    print(f"🔄 재시도 {attempt + 1}/{self.max_retries} - {retry_delay_minutes}분 대기 중...")
                    print(f"⏰ 대기 시작: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                    
                    time.sleep(retry_delay_seconds)
                    
                    print(f"✅ 대기 완료: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                else:
                    # rate limit 에러가 아니거나 최대 재시도 횟수 초과
                    print(f"❌ 에러 발생: {e}")
                    raise
        
        raise Exception(f"최대 재시도 횟수({self.max_retries})를 초과했습니다.")

    def chat(self, user_message: str) -> str:
        def _generate():
            response = self.__client.models.generate_content(
                model=self.model_name,
                contents=user_message,
                config=types.GenerateContentConfig(
                    temperature=self.temperature,
                    top_p=self.top_p,
                    system_instruction=self.system_prompt,
                ),
            )
            assistant_response = response.text
            if assistant_response is None:
                raise Exception("Assistant response is None")
            return assistant_response
        
        return self._retry_with_exponential_backoff(_generate)

    def chat_multimodal(self, annotations_dict: list[dict], images: list[Path]):
        def _generate():
            contents = self._construct_contents(annotations_dict, images)

            response = self.__client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=self.temperature,
                    top_p=self.top_p,
                    system_instruction=self.system_prompt,
                    response_schema=Response,
                    response_mime_type="application/json",
                ),
            )
            return response.text
        
        return self._retry_with_exponential_backoff(_generate)

    def _process_batch_job(self, request_builder_func):
        # 1. 토큰 공간 확인 및 필요시 대기
        self._wait_for_token_space()

        self.total_sent_batches += 1
        batch_number = self.total_sent_batches

        def _upload_with_retry():
            requests = request_builder_func()

            # create a jsonl file
            UPLOADED_BATCHES_PATH = Path(self.raw_uploaded_dir) / self.time_stamp
            UPLOADED_BATCHES_PATH.mkdir(exist_ok=True, parents=True)
            batch_time_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            file_path = UPLOADED_BATCHES_PATH / f"batch_{batch_time_stamp}.jsonl"
            with open(file_path, "w", encoding="utf-8") as f:
                for request in requests:
                    # DEBUG: request ex = {'key': 'multi-image-request-1', 'request': {'contents': [...]}, 'system_instructions': {'parts': [...]}, 'config': {'response_mime_type': 'application/json', 'response_schema': <class 'api.google.Response'>, 'temperature': 0.4, 'top_p': 0.8}}
                    f.write(json.dumps(request, ensure_ascii=False) + "\n")

            # upload the file to the file api
            uploaded_file = self.__client.files.upload(
                file=file_path,
                config=types.UploadFileConfig(
                    display_name=f"batch_{batch_time_stamp}.jsonl",
                    # mime_type="jsonl", # TODO: GEMINI API has bug right now(https://github.com/googleapis/python-genai/issues/1590)
                    mime_type="text/plain",
                ),
            )
            print(f"✅ 파일 업로드 완료: {uploaded_file.name}")
            return uploaded_file, batch_time_stamp

        def _create_batch(uploaded_file, batch_time_stamp):
            file_batch_job = self.__client.batches.create(
                model=self.model_name,
                src=uploaded_file.name,
                config={
                    "display_name": f"batch_{batch_time_stamp}",
                },
            )
            print(f"✅ 배치 작업 생성 완료: {file_batch_job.name}")
            return file_batch_job.name

        # 파일 업로드 단계를 재시도 로직으로 감싸기
        uploaded_file, batch_time_stamp = self._retry_with_exponential_backoff(_upload_with_retry)

        # 배치 작업 생성 단계를 재시도 로직으로 감싸기
        file_batch_job_name = self._retry_with_exponential_backoff(_create_batch, uploaded_file, batch_time_stamp)

        # 2. 배치 토큰 추적에 추가
        self.active_batch_tokens[file_batch_job_name] = self.tokens_per_batch

        # 3. 현재 상태 출력
        current_total = self._get_current_enqueued_tokens()
        usage_percent = (current_total / self.max_enqueue_tokens * 100) if self.max_enqueue_tokens > 0 else 0

        print(f"📊 배치 #{batch_number} 전송 완료")
        print(f"   토큰 사용: {current_total:,} / {self.max_enqueue_tokens:,} ({usage_percent:.1f}%)")
        print(f"   활성 배치: {len(self.active_batch_tokens)}개\n")

        return file_batch_job_name

    def phase1(self, annotations: list[list[dict]], images: list[list[Path]], clip_names: list[str]):
        def build_requests():
            requests = []
            for annotations_dict, images_path, clip_name in zip(annotations, images, clip_names):
                parts = self._construct_parts(annotations_dict, images_path)
                key = clip_name #  + "_" + uuid.uuid4().hex
                batch = self._construct_batch_phase1(parts, key)
                requests.append(batch)
            return requests

        return self._process_batch_job(build_requests)

    def _construct_batch_phase1(self, parts: list[dict], key: str):
        return {
            "key": key,
            "request": {
                "contents": [{"parts": parts}],
                "system_instruction": {"parts": [{"text": self.system_prompt}]},
                "generation_config": {
                    "response_mime_type": "application/json",
                    "response_schema": self._get_inline_schema_phase1(),
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                },
            },
        }

    def _get_inline_schema_phase1(self):
        # $ref와 $defs 없이 inline으로 펼쳐진 스키마 생성
        return {
            "type": "OBJECT",
            "properties": {
                "captions": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "frame_name": {
                                "type": "STRING",
                                "description": "Name or identifier of the video frame",
                            },
                            "caption": {
                                "type": "STRING",
                                "description": "Descriptive caption for the frame",
                            },
                            "objects": {
                                "type": "ARRAY",
                                "items": {
                                    "type": "OBJECT",
                                    "properties": {
                                        "id": {
                                            "type": "INTEGER",
                                            "description": "Unique identifier for the object",
                                        },
                                        "action": {
                                            "type": "STRING",
                                            "description": "Action being performed by the object",
                                        },
                                        "approximate_location": {
                                            "type": "STRING",
                                            "description": "Approximate location of the object in the frame",
                                        },
                                    },
                                    "required": [
                                        "id",
                                        "action",
                                        "approximate_location",
                                    ],
                                    "propertyOrdering": [
                                        "id",
                                        "action",
                                        "approximate_location",
                                    ],
                                },
                                "description": "List of objects detected in the frame",
                            },
                        },
                        "required": ["frame_name", "caption", "objects"],
                        "propertyOrdering": ["frame_name", "caption", "objects"],
                    },
                    "description": "List of frame captions",
                }
            },
            "required": ["captions"],
            "propertyOrdering": ["captions"],
        }

    def _construct_parts(self, annotations_dict: list[dict], images_path: list[Path]):
        image_files = self._upload_files(images_path)
        parts = []
        for image_file in image_files:
            parts.append(
                {
                    "file_data": {
                        "mime_type": image_file.mime_type,
                        "file_uri": image_file.uri,
                    }
                }
            )
        parts.append({"text": json.dumps({"annotations": annotations_dict})})
        return parts

    def _upload_files(self, images: list[Path]):
        def _upload_single_file(image_path):
            return self.__client.files.upload(file=image_path)
        
        image_files = []
        for image_path in images:
            uploaded_file = self._retry_with_exponential_backoff(_upload_single_file, image_path)
            image_files.append(uploaded_file)
        return image_files

    def _construct_contents(
        self, annotations_dict: list[dict], images: list[Path]
    ) -> list[Union[types.Part, str]]:
        contents = []

        for image_path in images:
            image_bytes = self._get_image_bytes(image_path)
            image_extension = image_path.suffix.lstrip(".")
            if image_extension == "jpg":
                image_mime_type = "jpeg"
            else:
                image_mime_type = image_extension
            part = types.Part.from_bytes(
                data=image_bytes, mime_type=f"image/{image_mime_type}"
            )
            contents.append(part)

        json_annotations = json.dumps({"annotations": annotations_dict})
        contents.append(json_annotations)
        return contents

    def _get_image_bytes(self, image_path: Path) -> bytes:
        with open(image_path, "rb") as f:
            image_bytes = f.read()
        return image_bytes

    def phase2(self, annotations: list[list[dict]], clip_names: list[str]):
        def build_requests():
            requests = []
            for annotations_dict, clip_name in zip(annotations, clip_names):
                parts = [{"text": json.dumps({"annotations": annotations_dict})}]
                key = clip_name  # + "_" + uuid.uuid4().hex
                batch = self._construct_batch_phase2(parts, key)
                requests.append(batch)
            return requests

        return self._process_batch_job(build_requests)

    def _construct_batch_phase2(self, parts: list[dict], key: str):
        return {
            "key": key,
            "request": {
                "contents": [{"parts": parts}],
                "system_instruction": {"parts": [{"text": self.system_prompt}]},
                "generation_config": {
                    "response_mime_type": "application/json",
                    "response_schema": self._get_inline_schema_phase2(),
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                },
            },
        }
    
    def _get_inline_schema_phase2(self):
    # 다국어 QA 데이터를 위한 inline 스키마 생성
        return {
            "type": "OBJECT",
            "properties": {
                "kr": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "question": {
                                "type": "STRING",
                                "description": "Korean language question about the video content",
                            },
                            "answer": {
                                "type": "STRING",
                                "description": "Korean language answer to the question",
                            },
                        },
                        "required": ["question", "answer"],
                        "propertyOrdering": ["question", "answer"],
                    },
                    "description": "List of Korean Q&A pairs",
                },
                "en": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "question": {
                                "type": "STRING",
                                "description": "English language question about the video content",
                            },
                            "answer": {
                                "type": "STRING",
                                "description": "English language answer to the question",
                            },
                        },
                        "required": ["question", "answer"],
                        "propertyOrdering": ["question", "answer"],
                    },
                    "description": "List of English Q&A pairs",
                },
            },
            "required": ["kr", "en"],
            "propertyOrdering": ["kr", "en"],
        }