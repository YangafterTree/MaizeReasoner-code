from __future__ import annotations

from typing import Any

from vision_inputs import (
    image_data_uri,
    image_data_uri_dimensions,
    load_manifest,
    locate_inputs,
    parse_json_object,
    percentile,
)

MAX_FINAL_CLAIMS = 64

class TruncatedResponseError(ValueError):
    def __init__(self, stage: str, raw_text: str, usage: dict[str, Any]):
        super().__init__(f"{stage} response was truncated at max_tokens")
        self.stage = stage
        self.raw_text = raw_text
        self.usage = usage
