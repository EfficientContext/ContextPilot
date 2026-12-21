"""
OpenAI Cloud Provider Adapter.

Supports both ``/v1/chat/completions`` (default) and ``/v1/responses`` with
per-chunk ``developer`` message framing, explicit ``prompt_cache_key`` routing,
and optional ``prompt_cache_retention="24h"`` extended caching.
"""

import copy
import logging
from typing import Any, Dict, List, Optional, Set

from .base import CacheMetrics, CloudProviderAdapter, TTLTier

logger = logging.getLogger(__name__)

_OPENAI_API_BASE = "https://api.openai.com"


class OpenAIAdapter(CloudProviderAdapter):
    def __init__(
        self,
        *,
        use_responses_api: bool = False,
        prompt_cache_key: Optional[str] = None,
    ):
        super().__init__()
        self.use_responses_api = use_responses_api
        self.prompt_cache_key = prompt_cache_key

    @property
    def provider_name(self) -> str:
        return "openai"

    def get_api_url(self, path: str = "") -> str:
        return f"{_OPENAI_API_BASE}{path}"

    def get_auth_headers(self, api_key: str) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    def get_target_path(self) -> str:
        return "/v1/responses" if self.use_responses_api else "/v1/chat/completions"

    def get_default_ttl_seconds(self) -> int:
        return 3600

    def get_extended_ttl_seconds(self):
        return 86400

    def inject_cache_control(
        self,
        body: Dict[str, Any],
        cached_hashes: Set[str],
        *,
        prompt_cache_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        key = prompt_cache_key or self.prompt_cache_key
        needs_copy = (self.configured_ttl == TTLTier.LONG) or bool(key)
        if not needs_copy:
            return body
        body = copy.deepcopy(body)
        if self.configured_ttl == TTLTier.LONG:
            body["prompt_cache_retention"] = "24h"
        if key and "prompt_cache_key" not in body:
            body["prompt_cache_key"] = key
        return body

    def build_responses_payload(
        self,
        *,
        model: str,
        instructions: str,
        reordered_docs: List[str],
        original_docs: List[str],
        query: str,
        prompt_cache_key: Optional[str] = None,
        include_relevance_hint: str = "if_reordered",
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build a ``/v1/responses`` payload with per-chunk ``developer`` items."""
        from ...api import build_cloud_messages

        input_items = build_cloud_messages(
            reordered_docs,
            original_docs,
            query,
            cloud_format="openai_responses",
            include_relevance_hint=include_relevance_hint,
        )
        payload: Dict[str, Any] = {
            "model": model,
            "instructions": instructions,
            "input": input_items,
        }
        key = prompt_cache_key or self.prompt_cache_key
        if key:
            payload["prompt_cache_key"] = key
        if self.configured_ttl == TTLTier.LONG:
            payload["prompt_cache_retention"] = "24h"
        if extra:
            payload.update(extra)
        return payload

    def parse_cache_metrics(self, response_body: Dict[str, Any]) -> CacheMetrics:
        usage = response_body.get("usage", {})
        # Supports both Chat Completions (prompt_tokens / prompt_tokens_details)
        # and Responses API (input_tokens / input_tokens_details).
        prompt_tokens = usage.get("prompt_tokens", usage.get("input_tokens", 0))
        completion_tokens = usage.get(
            "completion_tokens", usage.get("output_tokens", 0)
        )

        details = usage.get("prompt_tokens_details") or usage.get(
            "input_tokens_details", {}
        )
        cached_tokens = 0
        if isinstance(details, dict):
            cached_tokens = details.get("cached_tokens", 0)

        return CacheMetrics(
            cache_creation_tokens=max(0, prompt_tokens - cached_tokens)
            if cached_tokens
            else 0,
            cache_read_tokens=cached_tokens,
            input_tokens=prompt_tokens,
            output_tokens=completion_tokens,
        )
