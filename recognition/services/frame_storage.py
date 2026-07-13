import json
from dataclasses import asdict, dataclass
from datetime import datetime

import redis
from django.conf import settings


@dataclass(frozen=True)
class StoredFrame:
    content: bytes
    metadata: dict


class FrameStorage:
    def __init__(self, client=None) -> None:
        self.client = client or redis.Redis.from_url(settings.REDIS_URL)

    @staticmethod
    def keys(identifier) -> tuple[str, str]:
        prefix = f"camera:{identifier}"
        return f"{prefix}:latest_frame", f"{prefix}:latest_frame_metadata"

    @staticmethod
    def recognition_result_key(identifier) -> str:
        return f"camera:{identifier}:latest_recognition_result"

    def store_latest(self, identifier, content: bytes, metadata: dict) -> None:
        frame_key, metadata_key = self.keys(identifier)
        with self.client.pipeline(transaction=True) as pipe:
            pipe.set(frame_key, content, ex=settings.FRAME_TTL_SECONDS)
            pipe.set(metadata_key, json.dumps(metadata), ex=settings.FRAME_TTL_SECONDS)
            pipe.execute()

    def take_latest(self, identifier) -> StoredFrame | None:
        frame_key, metadata_key = self.keys(identifier)
        script = """
        local frame = redis.call('GET', KEYS[1])
        local metadata = redis.call('GET', KEYS[2])
        if frame and metadata then
            redis.call('DEL', KEYS[1], KEYS[2])
            return {frame, metadata}
        end
        return nil
        """
        result = self.client.eval(script, 2, frame_key, metadata_key)
        if not result:
            return None
        return StoredFrame(content=result[0], metadata=json.loads(result[1]))

    def store_recognition_result(self, identifier, result: dict) -> None:
        self.client.set(
            self.recognition_result_key(identifier),
            json.dumps(result),
            ex=settings.FRAME_TTL_SECONDS,
        )

    def get_recognition_result(self, identifier) -> dict | None:
        content = self.client.get(self.recognition_result_key(identifier))
        return json.loads(content) if content else None
