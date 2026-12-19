from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from nmesh.paths import nmesh_home

REQUIRED_KEYS: tuple[str, ...] = (
    "id",
    "family",
    "params",
    "n_layers",
    "n_heads",
    "n_kv_heads",
    "head_dim",
    "hidden_size",
    "max_context",
    "roles",
    "quality",
    "license",
    "sources",
)


@dataclass(frozen=True)
class ModelSpec:
    id: str
    family: str
    params: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    hidden_size: int
    max_context: int
    roles: list[str]
    quality: float | None
    license: str
    sources: dict[str, str]
    languages: tuple[str, ...] = ("en",)
    pooling: str = ""
    vocab_size: int = 0
    head_layout: str = "separate"
    kv_layers: int = 0
    sliding_window: int = 0
    sliding_window_pattern: int = 0
    # MoE anatomy: active_params is the per-token activated parameter count
    # (shared + routed experts actually read), moe_expert_params the params
    # inside routed-expert tensors, n_moe_layers the number of MoE layers.
    # All zero on dense models.
    active_params: int = 0
    moe_expert_params: int = 0
    n_moe_layers: int = 0
    # Hybrid (Mamba/GDN+attention) models: fixed recurrent conv+SSM state
    # bytes per sequence slot (llama.cpp llama_memory_recurrent), zero on
    # pure-attention models.
    recurrent_state_bytes: int = 0


# Model ids become filename components (models/{id}-{quant}.gguf,
# ollama/nmesh-{id}-c{ctx}.Modelfile): anything else can escape NMESH_HOME.
_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _catalog_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer")
    return value


def _catalog_str(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    return value


def _model_from_mapping(
    item: object, problems: list[str] | None = None
) -> ModelSpec | None:
    def reject(reason: str) -> None:
        if problems is not None:
            label = item.get("id") if isinstance(item, dict) else None
            problems.append(f"{label}: {reason}" if label else reason)
    if not isinstance(item, dict):
        reject("entry is not a mapping")
        return None
    missing = [key for key in REQUIRED_KEYS if key not in item]
    if missing:
        reject(f"missing required keys: {', '.join(missing)}")
        return None
    try:
        roles_value = item["roles"]
        sources_value = item["sources"]
        if not isinstance(roles_value, list) or not isinstance(sources_value, dict):
            reject("roles must be a list and sources a mapping")
            return None
        languages_value = item.get("languages", ["en"])
        if not isinstance(languages_value, list):
            reject("languages must be a list")
            return None
        language_values = [
            _catalog_str(value, "languages element") for value in languages_value
        ]
        normalized_languages = [
            value.strip().lower().split("-", 1)[0].split("_", 1)[0]
            for value in language_values
        ]
        if any(not value for value in normalized_languages):
            reject("languages element normalizes to an empty language tag")
            return None
        languages = tuple(normalized_languages) or ("en",)
        quality_value = item["quality"]
        if quality_value is None:
            quality = None
        elif (
            isinstance(quality_value, bool)
            or not isinstance(quality_value, (int, float))
            or not math.isfinite(float(quality_value))
        ):
            raise ValueError("quality must be a finite number or null")
        else:
            quality = float(quality_value)
            if not 0.0 <= quality <= 100.0:
                raise ValueError("quality must be between 0 and 100 or null")
        spec = ModelSpec(
            id=_catalog_str(item["id"], "id"),
            family=_catalog_str(item["family"], "family"),
            params=_catalog_int(item["params"], "params"),
            n_layers=_catalog_int(item["n_layers"], "n_layers"),
            n_heads=_catalog_int(item["n_heads"], "n_heads"),
            n_kv_heads=_catalog_int(item["n_kv_heads"], "n_kv_heads"),
            head_dim=_catalog_int(item["head_dim"], "head_dim"),
            hidden_size=_catalog_int(item["hidden_size"], "hidden_size"),
            max_context=_catalog_int(item["max_context"], "max_context"),
            roles=[_catalog_str(role, "roles element") for role in roles_value],
            quality=quality,
            license=_catalog_str(item["license"], "license"),
            sources={
                _catalog_str(key, "sources key"): _catalog_str(value, "sources value")
                for key, value in sources_value.items()
            },
            languages=languages,
            pooling=_catalog_str(item.get("pooling", ""), "pooling"),
            vocab_size=_catalog_int(item.get("vocab_size", 0), "vocab_size"),
            head_layout=_catalog_str(item.get("head_layout", "separate"), "head_layout"),
            kv_layers=_catalog_int(item.get("kv_layers", 0), "kv_layers"),
            sliding_window=_catalog_int(item.get("sliding_window", 0), "sliding_window"),
            sliding_window_pattern=_catalog_int(item.get("sliding_window_pattern", 0), "sliding_window_pattern"),
            active_params=_catalog_int(item.get("active_params", 0), "active_params"),
            moe_expert_params=_catalog_int(item.get("moe_expert_params", 0), "moe_expert_params"),
            n_moe_layers=_catalog_int(item.get("n_moe_layers", 0), "n_moe_layers"),
            recurrent_state_bytes=_catalog_int(item.get("recurrent_state_bytes", 0), "recurrent_state_bytes"),
        )
    except (TypeError, ValueError, OverflowError) as error:
        reject(str(error))
        return None
    if (
        spec.params <= 0
        or spec.n_layers <= 0
        or spec.n_heads <= 0
        or spec.n_kv_heads <= 0
        or spec.head_dim <= 0
        or spec.hidden_size <= 0
        or spec.max_context <= 0
        or spec.vocab_size < 0
        or spec.kv_layers < 0
        or spec.sliding_window < 0
        or spec.sliding_window_pattern < 0
        or spec.active_params < 0
        or spec.moe_expert_params < 0
        or spec.n_moe_layers < 0
        or spec.recurrent_state_bytes < 0
    ):
        reject("non-positive or negative dimensions")
        return None
    if spec.kv_layers > spec.n_layers:
        reject(
            "kv_layers must not exceed n_layers "
            f"(kv_layers={spec.kv_layers}, n_layers={spec.n_layers})"
        )
        return None
    if spec.n_moe_layers > spec.n_layers:
        reject(
            "n_moe_layers must not exceed n_layers "
            f"(n_moe_layers={spec.n_moe_layers}, n_layers={spec.n_layers})"
        )
        return None
    if spec.active_params > spec.params:
        reject(
            "active_params must not exceed params "
            f"(active_params={spec.active_params}, params={spec.params})"
        )
        return None
    if spec.moe_expert_params > spec.params:
        reject(
            "moe_expert_params must not exceed params "
            f"(moe_expert_params={spec.moe_expert_params}, params={spec.params})"
        )
        return None
    if spec.n_kv_heads > spec.n_heads:
        reject(
            "n_kv_heads must not exceed n_heads "
            f"(n_kv_heads={spec.n_kv_heads}, n_heads={spec.n_heads})"
        )
        return None
    if _MODEL_ID.fullmatch(spec.id) is None:
        reject("id contains filename-unsafe characters")
        return None
    return spec


def _read_models(path: Path, problems: list[str] | None = None) -> list[ModelSpec]:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except OSError as error:
        if problems is not None:
            problems.append(f"{path}: cannot read: {error}")
        return []
    except UnicodeDecodeError as error:
        if problems is not None:
            problems.append(f"{path}: cannot decode as UTF-8: {error}")
        return []
    except yaml.YAMLError as error:
        if problems is not None:
            problems.append(f"{path}: cannot parse YAML: {error}")
        return []
    if not isinstance(payload, list):
        if problems is not None:
            problems.append(f"{path}: catalog top level is not a list")
        return []
    models: list[ModelSpec] = []
    seen: dict[str, int] = {}
    for index, item in enumerate(payload):
        entry_problems: list[str] = []
        model = _model_from_mapping(item, entry_problems)
        if model is not None:
            if model.id in seen and problems is not None:
                problems.append(
                    f"{path}: entry {index}: duplicate id '{model.id}' "
                    f"shadows entry {seen[model.id]} in the same file"
                )
            seen.setdefault(model.id, index)
            models.append(model)
        elif problems is not None:
            for reason in entry_problems:
                problems.append(f"{path}: entry {index}: {reason}")
    return models


def load_catalog(
    bundled_path: Path | None = None,
    user_path: Path | None = None,
    problems: list[str] | None = None,
) -> list[ModelSpec]:
    bundled = bundled_path or Path(__file__).with_name("models.yaml")
    user = user_path or (nmesh_home() / "models.yaml")
    merged: dict[str, ModelSpec] = {
        model.id: model for model in _read_models(bundled, problems)
    }
    merged.update(
        {model.id: model for model in _read_models(user, problems)}
    )
    return list(merged.values())
