"""Built-in empirical model policy presets, isolated from core config schemas.

Keeping vendor/model pricing and reordering defaults here ensures ``core/config.py``
contains only pure schema definitions and validation, while callers can load,
override, or replace presets from external JSON/YAML config files cleanly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

from .config import ModelPolicyProfile, PolicyRegistry

DEFAULT_MODEL_PROFILES: Dict[str, ModelPolicyProfile] = {
    "gpt-6.3-astra": ModelPolicyProfile(
        name="gpt-6.3-astra",
        provider="openai_responses",
        allow_chunk_reorder=True,
        min_shared_tokens=2048,
        input_uncached_per_m=8.00,
        cache_read_per_m=0.40,
        cache_write_surcharge_per_m=0.00,
        output_per_m=40.00,
        max_cache_breakpoints=0,
    ),
    "gpt-6.2-sol": ModelPolicyProfile(
        name="gpt-6.2-sol",
        provider="openai_responses",
        allow_chunk_reorder=True,
        min_shared_tokens=2048,
        input_uncached_per_m=2.00,
        cache_read_per_m=0.10,
        cache_write_surcharge_per_m=0.00,
        output_per_m=10.00,
        max_cache_breakpoints=0,
    ),
    "claude-sonnet-5": ModelPolicyProfile(
        name="claude-sonnet-5",
        provider="anthropic_messages",
        allow_chunk_reorder=True,
        min_shared_tokens=1024,
        input_uncached_per_m=2.00,
        cache_read_per_m=0.20,
        cache_write_surcharge_per_m=0.50,
        output_per_m=10.00,
        max_cache_breakpoints=3,
    ),
    "claude-opus-5-5": ModelPolicyProfile(
        name="claude-opus-5-5",
        provider="anthropic_messages",
        allow_chunk_reorder=True,
        min_shared_tokens=1024,
        input_uncached_per_m=4.00,
        cache_read_per_m=0.20,
        cache_write_surcharge_per_m=1.00,
        output_per_m=20.00,
        max_cache_breakpoints=3,
    ),
    "deepseek-v4-pro": ModelPolicyProfile(
        name="deepseek-v4-pro",
        provider="deepseek_chat",
        allow_chunk_reorder=True,
        min_shared_tokens=1024,
        input_uncached_per_m=0.55,
        cache_read_per_m=0.30,
        cache_write_surcharge_per_m=0.00,
        output_per_m=2.00,
        max_cache_breakpoints=0,
    ),
    "deepseek-v4.1-flash": ModelPolicyProfile(
        name="deepseek-v4.1-flash",
        provider="deepseek_chat",
        allow_chunk_reorder=False,
        min_shared_tokens=4096,
        input_uncached_per_m=0.034,
        cache_read_per_m=0.013,
        cache_write_surcharge_per_m=0.00,
        output_per_m=0.55,
        max_cache_breakpoints=0,
    ),
}


def build_default_policy_registry(
    extra_profiles: Tuple[ModelPolicyProfile, ...] = (),
) -> PolicyRegistry:
    """Create a :class:`PolicyRegistry` populated with built-in model presets."""
    reg = PolicyRegistry(DEFAULT_MODEL_PROFILES)
    for p in extra_profiles:
        reg.register(p)
    reg.register_matcher(
        lambda m: "claude" in m.lower() or "anthropic" in m.lower(),
        lambda m: ModelPolicyProfile(name=m, provider="anthropic_messages"),
    )
    reg.register_matcher(
        lambda m: "deepseek" in m.lower() and "flash" in m.lower(),
        lambda m: ModelPolicyProfile(
            name=m,
            provider="deepseek_chat",
            allow_chunk_reorder=False,
            input_uncached_per_m=0.034,
            cache_read_per_m=0.013,
            output_per_m=0.55,
        ),
    )
    reg.register_matcher(
        lambda m: "deepseek" in m.lower(),
        lambda m: ModelPolicyProfile(
            name=m,
            provider="deepseek_chat",
            input_uncached_per_m=0.55,
            cache_read_per_m=0.30,
            output_per_m=2.00,
        ),
    )
    return reg


def load_policy_registry_from_json(
    path: Union[str, Path], *, include_defaults: bool = True
) -> PolicyRegistry:
    """Load model policy profiles cleanly from an external JSON configuration file."""
    reg = build_default_policy_registry() if include_defaults else PolicyRegistry()
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw.values() if isinstance(raw, dict) else raw
    for item in items:
        reg.register(ModelPolicyProfile(**item))
    return reg


def resolve_model_profile(
    model_name: Optional[str],
    custom_profiles: Optional[Dict[str, ModelPolicyProfile]] = None,
) -> ModelPolicyProfile:
    reg = build_default_policy_registry(
        tuple(custom_profiles.values()) if custom_profiles else ()
    )
    return reg.resolve(model_name)
