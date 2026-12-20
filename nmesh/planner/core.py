from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

from nmesh import __version__, persist
from nmesh.artifact import gguf_info, service_fingerprint
from nmesh.artifacts import artifact_key
from nmesh.bench.cache import BENCH_HARNESS_VERSION, BenchRecord, benchmark_key
from nmesh.bench.retrieval import RetrievalLimit
from nmesh.catalog import ModelSpec
from nmesh.eval.cache import EvalSummary
from nmesh.eval.generated import EXTENDED_TASKS
from nmesh.eval.stats import (
    fisher_two_sided,
    mcnemar_two_sided,
    min_discordant_for_significance,
    min_discordant_imbalance,
    min_resolvable_difference,
)
from nmesh.i18n import t
from nmesh.orchestrate.measure import RoleIdentity
from nmesh.paths import nmesh_home
from nmesh.probe import GPUInfo, HardwareProfile, Tier, profile_from_dict
from nmesh.spec import (
    KINDS,
    SpecConfig,
    best_for,
    decide,
    engine_identity,
    load_cache,
)

BPW = {
    "f16": 16.0, "q8_0": 8.5, "q6_k": 6.6, "q5_k_m": 5.7,
    "q4_k_m": 4.85, "q4_0": 4.55, "mxfp4": 4.25,
    "q3_k_m": 3.9, "q2_k": 3.35,
}
EMB_BPW_FLOOR = 5.5
# llama.cpp sizes each sliding-window (iSWA) KV cache at
# min(n_ctx_seq, n_swa + n_ubatch) cells per sequence stream; the u-batch
# default is 512 and nmesh never overrides it for generative services.
SWA_UBATCH_TOKENS = 512
QUANT_PENALTY = {
    "f16": 0.0, "q8_0": 0.5, "q6_k": 1.0, "q5_k_m": 2.0,
    "q4_k_m": 3.5, "mxfp4": 3.0, "q4_0": 5.0, "q3_k_m": 9.0, "q2_k": 16.0,
}
SPEED_REFERENCE_TPS = 30.0
# Quants resolvable at acquisition time but never offered to the planner's
# candidate loop: they exist only for select models (e.g. MXFP4 is published
# for gpt-oss only), so planning every model at mxfp4 would silently downgrade
# the artifact actually downloaded.
UNPLANNED_QUANTS = frozenset({"mxfp4"})
GIB = 1024**3
# Retained for API compatibility; load_plan/save_plan resolve nmesh_home()
# lazily so a NMESH_HOME set after import is honored.
PLAN_PATH = nmesh_home() / "plan.json"
INSTALL_HINTS = {
    "ollama": "install.ollama",
    "magnitude": "install.magnitude",
    "llamacpp": "install.llamacpp",
    "vllm": "install.vllm",
    "mlx": "install.mlx",
}


def _effective_prior(model: ModelSpec, quant: str) -> float | None:
    return None if model.quality is None else model.quality - QUANT_PENALTY[quant]


@dataclass(frozen=True)
class MemoryEstimate:
    weight_bytes: float
    per_layer_bytes: float
    kv_bytes_per_tok: float
    kv_cache_bytes: float
    compute_overhead: float
    total_bytes: float
    vram_budget: float
    ram_budget: float
    disk_needed: float
    cpu_bytes: float = 0.0
    gpu_bytes: float = 0.0
    n_gpu_layers: int = 0
    parallel_slots: int = 1
    # MoE expert offload: n_cpu_moe routed-expert layers stay on the CPU
    # (llama.cpp --n-cpu-moe). moe_expert_bytes_per_layer/moe_layers carry
    # the expert-tensor sizing the split and re-solve need.
    n_cpu_moe: int = 0
    moe_expert_bytes_per_layer: float = 0.0
    moe_layers: int = 0
    # Hybrid models: fixed per-slot recurrent state (folded into
    # kv_cache_bytes; zero on pure-attention models).
    recurrent_state_bytes: float = 0.0


@dataclass
class Policy:
    roles: list[str] = field(default_factory=lambda: ["chat", "code", "embed"])
    min_decode_tps: float = 8.0
    max_context: int | None = None
    prefer: str = "balanced"
    allow_download_gb: float = 60.0
    kv_quant: str = "f16"
    budget_source: str = "total"
    parallel_slots: int | None = None
    lang: str = "en"
    languages: tuple[str, ...] = ()
    model_ids: tuple[str, ...] = ()
    eval_evidence: bool = True
    spec: str = "none"
    spec_draft: str = ""
    spec_n_max: int = 3
    ignore_spec_evidence: bool = False
    roles_explicit: bool = False
    sleep_idle_seconds: int = 0
    cache_reuse: int = 0
    context_shift: bool = False

    def __post_init__(self) -> None:
        if self.spec not in KINDS:
            raise ValueError(f"Unknown speculation kind: {self.spec}")
        if self.prefer not in ("quality", "speed", "balanced"):
            raise ValueError(f"Unknown prefer: {self.prefer}")
        if self.kv_quant not in ("f16", "q8_0"):
            raise ValueError(f"Unknown kv_quant: {self.kv_quant}")
        if self.budget_source not in ("total", "free"):
            raise ValueError(f"Unknown budget_source: {self.budget_source}")
        if self.spec == "draft" and not self.spec_draft.strip():
            raise ValueError("spec_draft is required for draft speculation")
        if self.spec_n_max < 1:
            raise ValueError("spec_n_max must be positive")
        if self.sleep_idle_seconds < 0:
            raise ValueError("sleep_idle_seconds must be >= 0")
        if self.cache_reuse < 0:
            raise ValueError("cache_reuse must be >= 0")
        if self.max_context is not None and self.max_context < 1:
            raise ValueError("max_context must be positive")
        if self.parallel_slots is not None and self.parallel_slots < 1:
            raise ValueError("parallel_slots must be positive")
        if not math.isfinite(self.min_decode_tps) or self.min_decode_tps < 0:
            raise ValueError("min_decode_tps must be a finite number >= 0")
        if not math.isfinite(self.allow_download_gb) or self.allow_download_gb < 0:
            raise ValueError("allow_download_gb must be a finite number >= 0")


@dataclass(frozen=True)
class EvidenceTest:
    p_value: float
    compared: int
    paired: bool
    better_only: int
    worse_only: int


def _evidence_p_value(
    better: EvalSummary, worse: EvalSummary,
) -> EvidenceTest:
    shared = set(better.task_results) & set(worse.task_results)
    if better.task_results and worse.task_results and shared:
        b = sum(
            better.task_results[task_id] and not worse.task_results[task_id]
            for task_id in shared
        )
        c = sum(
            worse.task_results[task_id] and not better.task_results[task_id]
            for task_id in shared
        )
        return EvidenceTest(
            mcnemar_two_sided(b, c), len(shared), True, b, c,
        )
    return EvidenceTest(
        fisher_two_sided(
            better.passed,
            better.n_tasks - better.passed,
            worse.passed,
            worse.n_tasks - worse.passed,
        ),
        min(better.n_tasks, worse.n_tasks),
        False,
        0,
        0,
    )


def _comparable_evidence(left: EvalSummary, right: EvalSummary) -> bool:
    return (
        left.suite, left.digest, left.reasoning_allowance, left.cache_prompt,
    ) == (
        right.suite, right.digest, right.reasoning_allowance, right.cache_prompt,
    )


def _evidence_label(
    quant: str, backend: str, summary: EvalSummary,
) -> str:
    cache = (
        "on"
        if summary.cache_prompt
        else "off"
        if summary.cache_prompt is False
        else "unknown"
    )
    return (
        f"{quant}/{backend} (suite={summary.suite or '?'}, "
        f"digest={summary.digest or '?'}, "
        f"allowance={summary.reasoning_allowance}, cache={cache})"
    )


def _incomparable_warning(
    model_id: str,
    left: tuple[str, str, EvalSummary],
    right: tuple[str, str, EvalSummary],
    lang: str,
    *,
    left_model_id: str | None = None,
    right_model_id: str | None = None,
) -> tuple[tuple[str, str], str]:
    left_quant, left_backend, left_summary = left
    right_quant, right_backend, right_summary = right
    left_key = (
        f"{(left_model_id or model_id).casefold()}|"
        f"{left_quant.casefold()}|{left_backend.casefold()}"
    )
    right_key = (
        f"{(right_model_id or model_id).casefold()}|"
        f"{right_quant.casefold()}|{right_backend.casefold()}"
    )
    pair = (left_key, right_key) if left_key <= right_key else (right_key, left_key)
    message = t(
        "warn.eval_incomparable_conditions",
        lang,
        model=model_id,
        left=_evidence_label(left_quant, left_backend, left_summary),
        right=_evidence_label(right_quant, right_backend, right_summary),
    )
    return pair, message


@dataclass(frozen=True)
class LaunchSpec:
    argv: list[str]
    env: dict[str, str]
    health_url: str | None
    shared_daemon: bool = False


@dataclass(frozen=True)
class PlannedService:
    name: str
    roles: list[str]
    model_id: str
    model_ref: str
    download_repo: str | None
    quant: str
    backend: str
    context: int
    port: int
    gpu_indices: list[int]
    n_gpu_layers: int | None
    resident: bool
    memory: MemoryEstimate
    decode_tps: float | None
    estimated: bool
    launch: LaunchSpec
    languages: tuple[str, ...] = ("en",)
    kv_quant: str = "f16"
    spec: str = "none"
    spec_draft: str = ""
    n_cpu_moe: int = 0
    tensor_split: tuple[int, ...] = ()
    sleep_mode: bool = False


def set_flag_value(argv: list[str], flag: str, value: str) -> None:
    """Overwrite ``flag``'s value in place, ignoring a truncated argv.

    plan.json argv is user-editable and adopted-process cmdlines come from
    psutil, so a value-taking flag can appear as the last element; rewriting
    must not IndexError.
    """
    try:
        index = argv.index(flag) + 1
    except ValueError:
        return
    if index < len(argv):
        argv[index] = value


def _is_embed_only(value: ModelSpec | PlannedService) -> bool:
    return value.roles == ["embed"]


def _is_non_generative(value: ModelSpec | PlannedService) -> bool:
    # Services that only embed or rerank never decode tokens, so decode-rate
    # measurements and KV-cache provisioning do not apply. Worker counts as
    # generative: it maps to the chat catalog role.
    return all(
        _catalog_role(role) in {"embed", "rerank"} for role in value.roles
    )


@dataclass(frozen=True)
class RoutingRules:
    mode: str
    role_to_service: dict[str, str]
    aliases: dict[str, str]


# Bump when service launch argv semantics change; stored in plan.json so
# `up` can flag saved plans that predate launch-flag improvements.
LAUNCH_REVISION = 12

# llama-server's built-in read/write timeout when `--timeout` is not given.
_LLAMACPP_DEFAULT_TIMEOUT_SECONDS = 3600

# Process-spawn env vars that change module/library resolution for engines;
# nmesh warns at plan time when they are set because spawned services inherit
# them and may resolve different code than the probe verified.
_RESOLUTION_ENV_VARS = (
    "PYTHONPATH",
    "PYTHONHOME",
    "LD_LIBRARY_PATH",
    "LD_PRELOAD",
    "LD_AUDIT",
    "DYLD_LIBRARY_PATH",
    "DYLD_INSERT_LIBRARIES",
    "DYLD_FALLBACK_LIBRARY_PATH",
)


@dataclass(frozen=True)
class Plan:
    created_at: str
    nmesh_version: str
    profile: HardwareProfile
    tier: Tier
    policy: Policy
    services: list[PlannedService]
    swap_group: list[str]
    routing: RoutingRules
    warnings: list[str]
    install_hints: list[str]
    total_download_bytes: int
    runnable: bool = True
    missing_backends: list[str] = field(default_factory=list)
    launch_revision: int = LAUNCH_REVISION


def _profile_budgets(profile: HardwareProfile | None, source: str = "total") -> tuple[float, float]:
    if source not in {"total", "free"}:
        raise ValueError(f"Unknown budget source: {source}")
    if profile is None:
        return 0.0, 0.0
    total_vram = sum(
        (gpu.free_vram_bytes if source == "free" else gpu.total_vram_bytes)
        for gpu in profile.gpus
    )
    if profile.unified_memory:
        total_vram = int(
            (profile.available_ram_bytes if source == "free" else profile.total_ram_bytes) * 0.70
        )
    display = any(gpu.driving_display for gpu in profile.gpus)
    ram = profile.available_ram_bytes if source == "free" else profile.total_ram_bytes
    return max(total_vram * 0.92 - (0.8 * GIB if display else 0.0), 0.0), ram * 0.70


def free_budgets(profile: HardwareProfile) -> tuple[float, float]:
    return _profile_budgets(profile, "free")


def _gpu_budget(gpu: GPUInfo, source: str = "total") -> float:
    if source not in {"total", "free"}:
        raise ValueError(f"Unknown budget source: {source}")
    vram = gpu.free_vram_bytes if source == "free" else gpu.total_vram_bytes
    return max(vram * 0.92 - (0.8 * GIB if gpu.driving_display else 0.0), 0.0)


def _gpu_pin_env(
    profile: HardwareProfile, assigned: Sequence[int],
) -> dict[str, str]:
    """Visibility env var that pins a service to its assigned GPUs.

    Returns {} when the service spans every GPU (nothing to isolate) or when
    the assigned GPUs have no known vendor variable — an unrecognised value
    is simply ignored by the backend, matching today's spread behaviour.
    """
    if not assigned or len(profile.gpus) <= 1:
        return {}
    all_indices = {gpu.index for gpu in profile.gpus}
    if set(assigned) >= all_indices:
        return {}
    vendors = {
        gpu.vendor for gpu in profile.gpus if gpu.index in set(assigned)
    }
    indices = ",".join(str(index) for index in assigned)
    if vendors == {"nvidia"}:
        # Indices come from NVML/nvidia-smi (PCI order); CUDA's default
        # FASTEST_FIRST ordering differs on heterogeneous cards, so pin the
        # enumeration order alongside the device list (vLLM does the same).
        return {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": indices,
        }
    if vendors == {"amd"}:
        return {"HIP_VISIBLE_DEVICES": indices}
    return {}


def _swa_layer_count(model: ModelSpec, kv_layers: int) -> int:
    """KV layers whose cache llama.cpp bounds by the sliding window."""
    if model.sliding_window <= 0:
        return 0
    pattern = model.sliding_window_pattern
    if pattern <= 1:
        return kv_layers
    # llama.cpp's set_swa_pattern(n, dense_first=False) marks every nth
    # layer (il % n == n - 1) as full attention; the rest are sliding.
    return kv_layers - kv_layers // pattern


def _resolve_gpu_fit(
    memory: MemoryEstimate, model_layers: int,
) -> tuple[int, int, float, float]:
    """Best-effort GPU fit under a tighter VRAM budget.

    MoE services first push more expert layers to the CPU while every
    dense tensor stays GPU-resident; only when the experts alone cannot
    cover the overflow do they fall back to the uniform partial-layer
    solve (which drops --n-cpu-moe). Returns
    (n_gpu_layers, n_cpu_moe, gpu_bytes, cpu_bytes).
    """
    if memory.n_cpu_moe > 0 and memory.moe_layers > 0:
        moe_k = solve_moe_cpu_layers(memory)
        if moe_k is not None:
            adjusted = replace(memory, n_cpu_moe=moe_k)
            gpu_bytes, cpu_bytes = _split_memory(
                adjusted, model_layers, model_layers
            )
            return model_layers, moe_k, gpu_bytes, cpu_bytes
        memory = replace(memory, n_cpu_moe=0)
    layers = solve_gpu_layers(memory, model_layers)
    gpu_bytes, cpu_bytes = _split_memory(memory, model_layers, layers)
    return layers, 0, gpu_bytes, cpu_bytes


def estimate_memory(
    model: ModelSpec, quant: str, context: int, parallel_slots: int = 1,
    profile: HardwareProfile | None = None, kv_quant: str = "f16",
    budget_source: str = "total", weight_bytes: float | None = None,
) -> MemoryEstimate:
    if quant not in BPW:
        raise ValueError(f"Unsupported quantization: {quant}")
    if kv_quant not in {"f16", "q8_0"}:
        raise ValueError(f"Unsupported KV quantization: {kv_quant}")
    if weight_bytes is None:
        weight_bytes = structural_weight_bytes(model, quant)
    per_layer_bytes = weight_bytes / model.n_layers
    kv_elem_bytes = {"f16": 2, "q8_0": 1}[kv_quant]
    # Hybrid (Mamba/SSM+attention) models carry KV on attention layers only.
    kv_layers = model.kv_layers or model.n_layers
    tok_layer_bytes = 2 * model.n_kv_heads * model.head_dim * kv_elem_bytes
    swa_layers = _swa_layer_count(model, kv_layers)
    if swa_layers:
        # Sliding-window layers are capped at min(context, window + ubatch)
        # cells per sequence; kv_bytes_per_tok stays the effective per-token
        # cost at this context so kv_cache = rate * context * slots holds.
        swa_tokens = min(context, model.sliding_window + SWA_UBATCH_TOKENS)
        kv_bytes_per_tok = tok_layer_bytes * (
            (kv_layers - swa_layers)
            + swa_layers * (swa_tokens / context)
        )
    else:
        kv_bytes_per_tok = tok_layer_bytes * kv_layers
    # Recurrent (Mamba/GDN) layers keep a fixed conv+SSM state per slot,
    # independent of context — llama.cpp llama_memory_recurrent sizes it
    # per sequence, so it scales with parallel_slots, not with tokens.
    recurrent = float(model.recurrent_state_bytes)
    kv_cache_bytes = (kv_bytes_per_tok * context + recurrent) * parallel_slots
    compute_overhead = 0.06 * weight_bytes + 320 * 1024**2
    vram_budget, ram_budget = _profile_budgets(profile, budget_source)
    moe_expert_bytes_per_layer = (
        model.moe_expert_params / model.n_moe_layers * weight_bytes / model.params
        if model.n_moe_layers > 0 and model.moe_expert_params > 0
        else 0.0
    )
    return MemoryEstimate(
        weight_bytes, per_layer_bytes, kv_bytes_per_tok, kv_cache_bytes, compute_overhead,
        weight_bytes + kv_cache_bytes + compute_overhead, vram_budget, ram_budget,
        weight_bytes * 1.05, parallel_slots=parallel_slots,
        moe_expert_bytes_per_layer=moe_expert_bytes_per_layer,
        moe_layers=model.n_moe_layers,
        recurrent_state_bytes=recurrent,
    )


def structural_weight_bytes(model: ModelSpec, quant: str) -> float:
    bpw = BPW[quant]
    if model.vocab_size <= 0:
        return model.params * bpw / 8
    emb_one = model.vocab_size * model.hidden_size
    n_emb = 1 if model.head_layout == "shared" else 2
    elems = model.params + (
        emb_one if model.head_layout == "duplicate" else 0
    )
    emb_elems = emb_one * n_emb
    body = max(elems - emb_elems, 0.0)
    return body * bpw / 8 + emb_elems * max(EMB_BPW_FLOOR, bpw) / 8


def solve_gpu_layers(memory: MemoryEstimate, n_layers: int) -> int:
    if memory.per_layer_bytes <= 0:
        return 0
    raw = math.floor(
        (memory.vram_budget - memory.kv_cache_bytes - memory.compute_overhead)
        / memory.per_layer_bytes
    )
    return max(0, min(n_layers, raw))


def solve_moe_cpu_layers(memory: MemoryEstimate) -> int | None:
    """Routed-expert layers that must stay on the CPU for the model to fit.

    With llama.cpp's ``--n-cpu-moe K`` the non-expert tensors of every
    layer stay on the GPU while the expert tensors of the first K MoE
    layers stream from RAM, so the GPU-side weight is
    ``weight_bytes - K * moe_expert_bytes_per_layer``. Returns None when
    even offloading every expert layer cannot fit the VRAM budget (the
    dense remainder plus KV plus overhead alone is too large).
    """
    if memory.moe_layers <= 0 or memory.moe_expert_bytes_per_layer <= 0:
        return None
    overflow = (
        memory.weight_bytes + memory.kv_cache_bytes + memory.compute_overhead
        - memory.vram_budget
    )
    if overflow <= 0:
        return 0
    needed = math.ceil(overflow / memory.moe_expert_bytes_per_layer)
    if needed > memory.moe_layers:
        return None
    return needed


def _split_ratios(budgets: Sequence[float]) -> tuple[int, ...]:
    """Integer ``--tensor-split`` proportions matching usable per-GPU budgets.

    llama.cpp normalizes the list, so emitting budget-proportional ratios
    lets a larger card hold more layers; the uniform ``1,1,...`` split
    forces the smallest card's share onto every GPU.
    """
    floor = min(budgets)
    if floor <= 0:
        return tuple(1 for _ in budgets)
    ints = tuple(max(1, round(10 * value / floor)) for value in budgets)
    divisor = math.gcd(*ints)
    return tuple(value // divisor for value in ints)


def _gpu_bandwidth(gpu: GPUInfo) -> float:
    known = {"4090": 1008.0, "3060": 360.0, "1650": 192.0, "a100": 1555.0, "h100": 2039.0}
    for name, bandwidth in known.items():
        if name in gpu.name.lower():
            return bandwidth
    return {"nvidia": 400.0, "amd": 350.0, "apple": 200.0, "intel": 200.0}.get(gpu.vendor, 200.0)


def _throughput(model: ModelSpec, memory: MemoryEstimate, layers: int,
                profile: HardwareProfile, weight_bytes: float | None = None) -> float:
    """Estimate decode throughput from effective memory bandwidth.

    On this machine, q4_k_m predicted 32.1 versus a 30.1 tok/s median
    (about 7% high), q4_0 predicted 34.3 versus 35.0 (about 2% low), and
    f16 predicted 30.4 versus 40.2 (about 24% pessimistic because f16 needs
    no dequantization). The 40 GB/s CPU value is a memory-bandwidth stand-in
    validated to about 7% for quantized CPU inference here. GPU bandwidth
    table values are unvalidated; these measurements do not promise
    generalization. Two same-model artifacts differing by 272,268,832 bytes
    (21%) decoded at 59.48 versus 59.43 tok/s median-of-5 on this machine,
    within 0.1%; the larger file's separate output.weight duplicates the tied
    embedding and adds no per-token work, so bytes on disk (and weight_bytes
    derived from a params-by-bpw label) can overstate bytes actually read per
    token for an artifact with an untied duplicate head.
    """
    # Throughput uses bytes read per token, not artifact bytes.
    if memory.n_cpu_moe > 0 and memory.moe_layers > 0:
        # --n-cpu-moe K: all dense tensors read from the GPU; activated
        # experts read from the GPU only for the moe_layers - K layers
        # whose experts were not offloaded.
        shared = max(model.params - model.moe_expert_params, 0)
        expert_active = min(
            max((model.active_params or model.params) - shared, 0),
            model.moe_expert_params,
        )
        expert_gpu = (
            max(memory.moe_layers - memory.n_cpu_moe, 0) / memory.moe_layers
        )
        gpu_frac = (
            (shared + expert_active * expert_gpu)
            / (model.active_params or model.params)
        )
    else:
        gpu_frac = layers / model.n_layers
    gpu_frac = max(0.0, min(1.0, gpu_frac))
    if gpu_frac == 0 or not profile.gpus:
        effective = 40.0
    else:
        gpu_bw = sum(_gpu_bandwidth(gpu) for gpu in profile.gpus) / len(profile.gpus)
        effective = 1.0 / (gpu_frac / gpu_bw + (1.0 - gpu_frac) / 40.0)
    basis = memory.weight_bytes if weight_bytes is None else weight_bytes
    if model.active_params > 0 and model.params > 0:
        # MoE decode reads only the activated weights per token — the
        # shared tensors plus the routed experts — so the byte basis
        # scales by the active fraction. For gpt-oss-120b that is 5.1B
        # of 117B params, not the whole artifact.
        basis = basis * min(1.0, model.active_params / model.params)
    return 0.75 * effective * 1e9 / basis


def _backend(profile: HardwareProfile, model: ModelSpec, layers: int) -> tuple[str, bool]:
    nvidia = any(gpu.vendor == "nvidia" for gpu in profile.gpus)
    full_gpu = layers >= model.n_layers
    candidates: list[str] = []
    if profile.os == "linux" and nvidia and full_gpu and "hf" in model.sources:
        candidates.append("vllm")
    if profile.unified_memory and "hf" in model.sources:
        candidates.append("mlx")
    if "hf_gguf" in model.sources:
        candidates.append("llamacpp")
    if "ollama" in model.sources:
        candidates.append("ollama")
    if profile.os == "linux" and "hf" in model.sources:
        candidates.append("vllm")
    if profile.unified_memory and "hf" in model.sources:
        candidates.append("mlx")
    if "magnitude" in model.sources:
        candidates.append("magnitude")
    for name in candidates:
        if profile.available_backends.get(name):
            return name, True
    return (candidates[0], False) if candidates else ("", False)


def _source_for(backend: str, model: ModelSpec, quant: str) -> str:
    if backend == "mlx":
        return model.sources.get("hf_mlx") or model.sources["hf"]
    if backend == "vllm":
        return model.sources["hf"]
    if backend == "llamacpp":
        return str(nmesh_home() / "models" / f"{model.id}-{quant}.gguf")
    if backend == "magnitude":
        return model.sources["magnitude"]
    return model.sources["ollama"]


def _download_repo_for(backend: str, model: ModelSpec) -> str | None:
    if backend == "mlx":
        return model.sources.get("hf_mlx") or model.sources.get("hf")
    if backend == "vllm":
        return model.sources.get("hf")
    if backend == "llamacpp":
        return model.sources.get("hf_gguf") or model.sources.get("hf")
    if backend == "magnitude":
        return model.sources.get("magnitude")
    return model.sources.get("ollama")


def _service_port_base() -> int:
    try:
        value = int(os.environ.get("NMESH_SERVICE_PORT_BASE", "18010"))
    except ValueError:
        return 18010
    if not 1 <= value <= 65535:
        raise ValueError(
            f"NMESH_SERVICE_PORT_BASE {value} is outside the port range 1-65535"
        )
    return value


def service_base_url(service: PlannedService) -> str:
    """Loopback base URL of a planned service's OpenAI-compatible API.

    Ollama and Magnitude are shared daemons on fixed ports; Magnitude serves
    its OpenAI surface under ``/inference``."""
    if service.backend == "magnitude":
        return "http://127.0.0.1:10100/inference"
    return "http://127.0.0.1:11434" if service.backend == "ollama" else (
        f"http://127.0.0.1:{service.port}"
    )


def _has_source(backend: str, model: ModelSpec) -> bool:
    return {
        "vllm": "hf",
        "mlx": "hf",
        "llamacpp": "hf_gguf",
        "ollama": "ollama",
        "magnitude": "magnitude",
    }.get(backend, "") in model.sources


def _ollama_launch(
    binary: str | None,
    kv_quant: str,
    requested_kv_quant: str,
    warnings: list[str] | None,
    language: str,
) -> LaunchSpec:
    """Launch spec for the shared Ollama daemon: env knobs stand in for the
    argv Ollama lacks (parallel slots, quantized KV)."""
    env = {}
    num_parallel = os.environ.get("OLLAMA_NUM_PARALLEL")
    if num_parallel is None:
        # The daemon auto-selects up to 4 parallel slots per model when
        # memory allows, committing num_ctx * parallel KV — well beyond
        # the single-slot context the plan accounts for.
        env["OLLAMA_NUM_PARALLEL"] = "1"
    else:
        try:
            parsed_parallel = int(num_parallel)
        except ValueError:
            parsed_parallel = -1
        if parsed_parallel != 1 and warnings is not None:
            warnings.append(
                t(
                    "warn.ollama_num_parallel_env",
                    language,
                    parallel=num_parallel,
                )
            )
    # Quantized KV on Ollama is a daemon-level env knob — there is no
    # argv equivalent, so without these the daemon always keeps the KV
    # at f16 and the requested precision is silently dropped. Whether
    # the daemon honors them cannot be verified at plan time (env
    # knobs are not probe-able), so accounting stays at f16 and the
    # plan warns instead of claiming the savings.
    kv_request = requested_kv_quant or kv_quant
    if kv_request != "f16":
        if os.environ.get("OLLAMA_KV_CACHE_TYPE") is None:
            env["OLLAMA_KV_CACHE_TYPE"] = kv_request
        if os.environ.get("OLLAMA_FLASH_ATTENTION") is None:
            # A quantized V cache requires flash attention — the same
            # restriction llama.cpp applies; Ollama leaves FA opt-in.
            env["OLLAMA_FLASH_ATTENTION"] = "1"
    return LaunchSpec(
        [binary or "ollama", "serve"],
        env,
        "http://127.0.0.1:11434/api/tags",
        True,
    )


def _launch(
    backend: str,
    model: ModelSpec,
    quant: str,
    context: int,
    port: int,
    layers: int,
    tensor_parallel: int,
    slots: int = 1,
    gpu_fraction: float | None = None,
    backend_flags: frozenset[str] | tuple[str, ...] | None = None,
    kv_quant: str = "f16",
    warnings: list[str] | None = None,
    gpu_devices: tuple[str, ...] | None = None,
    language: str = "en",
    roles: Sequence[str] = (),
    spec: str = "none",
    spec_draft: str = "",
    spec_n_max: int = 3,
    sleep_idle_seconds: int = 0,
    cache_reuse: int = 0,
    context_shift: bool = False,
    n_cpu_moe: int = 0,
    *,
    binary: str | None = None,
    requested_kv_quant: str = "",
) -> LaunchSpec:
    embed_only = list(roles) == ["embed"]
    rerank_only = list(roles) == ["rerank"]
    ref = _source_for(backend, model, quant)
    if backend == "magnitude":
        return LaunchSpec(
            [binary or "magnitude", "serve"],
            {},
            "http://127.0.0.1:10100/health",
            True,
        )
    if backend == "ollama":
        return _ollama_launch(
            binary, kv_quant, requested_kv_quant, warnings, language,
        )
    env = {}
    if backend == "vllm":
        argv = [
            binary or "vllm", "serve", ref, "--host", "127.0.0.1",
            "--port", str(port), "--max-model-len", str(context),
            "--max-num-seqs", str(slots),
        ]
        # vLLM phones home anonymous usage stats by default; the orchestrator's
        # contract is local-only operation, so opt out unless the user already
        # set the variable (including "0").
        if "VLLM_NO_USAGE_STATS" not in os.environ:
            env["VLLM_NO_USAGE_STATS"] = "1"
        if tensor_parallel > 1:
            argv += ["--tensor-parallel-size", str(tensor_parallel)]
        if gpu_fraction is not None:
            argv += ["--gpu-memory-utilization", f"{gpu_fraction:.3f}"]
        if warnings is not None and os.environ.get("VLLM_API_KEY") is not None:
            # VLLM_API_KEY makes vllm serve require bearer auth, which the
            # gateway's unauthenticated loopback upstream cannot satisfy.
            warnings.append(
                t("warn.upstream_env_conflict", language,
                  env="VLLM_API_KEY", service=model.id)
            )
        if embed_only and warnings is not None:
            warnings.append(
                t("warn.embeddings_backend_unverified", language, model=model.id)
            )
        if os.environ.get("VLLM_CACHE_ROOT") is None:
            # vLLM writes compile/triton caches to ~/.cache/vllm by default —
            # outside NMESH_HOME, never reclaimed by `nmesh down`/`models`.
            env["VLLM_CACHE_ROOT"] = str(nmesh_home() / "cache" / "vllm")
    elif backend == "mlx":
        argv = ["python", "-m", "mlx_lm.server", "--model", ref, "--port", str(port)]
        if embed_only and warnings is not None:
            warnings.append(
                t("warn.embeddings_backend_unsupported", language, model=model.id)
            )
    else:
        known = backend_flags is not None
        flags: frozenset[str] | tuple[str, ...] = (
            backend_flags if backend_flags is not None else ()
        )
        parallel = not known or any(
            flag in flags for flag in ("-np", "--parallel")
        )
        gpu_layers = (
            gpu_devices != ()
            and (not known or _supports_gpu_layers(backend_flags))
        )
        tensor_split = not known or "--tensor-split" in flags
        argv = [
            binary or "llama-server", "-m", ref, "-c",
            str(context * slots if parallel else context),
        ]
        if parallel:
            argv += ["--parallel", str(slots)]
        elif warnings is not None:
            warnings.append(
                t("warn.parallel_unsupported", language)
            )
        argv += ["--port", str(port), "--host", "127.0.0.1"]
        # The logical batch size (-b) bounds how large a prompt llama.cpp
        # accepts per call (default 2048); KV headroom does not raise it, so
        # emit the plan's context to keep the full window usable.
        batch_flag = None
        if not known or "-b" in flags:
            batch_flag = "-b"
        elif "--batch-size" in flags:
            batch_flag = "--batch-size"
        if batch_flag is not None:
            argv += [batch_flag, str(context)]
        if backend == "llamacpp" and warnings is not None:
            # These envs only apply to argv-unset options, and the
            # gateway assumes an unauthenticated plain-HTTP loopback
            # upstream — auth, a path prefix, or TLS all break that
            # contract and have no argv negation, so warn instead.
            # (llama.cpp keeps --api-key's env as LLAMA_API_KEY; the
            # LLAMA_ARG_ prefix was never applied to it.)
            for env_var in (
                "LLAMA_API_KEY", "LLAMA_ARG_API_KEY_FILE",
                "LLAMA_ARG_API_PREFIX",
                "LLAMA_ARG_SSL_KEY_FILE", "LLAMA_ARG_SSL_CERT_FILE",
            ):
                value = os.environ.get(env_var)
                if value is not None:
                    warnings.append(
                        t("warn.upstream_env_conflict", language,
                          env=env_var, service=model.id)
                    )
        # llama-server's default read/write timeout (3600s) silently drops
        # requests whose prompt processing or full generation exceeds it;
        # a single slot may legitimately spend up to `context` tokens on
        # either path, so scale the timeout to the slot window.
        if context > _LLAMACPP_DEFAULT_TIMEOUT_SECONDS:
            if not known or any(
                flag in flags for flag in ("-to", "--timeout")
            ):
                argv += ["--timeout", str(context)]
            elif warnings is not None:
                warnings.append(
                    t("warn.server_timeout_unsupported", language, model=model.id)
                )
        if gpu_layers:
            argv += ["-ngl", str(layers)]
        elif warnings is not None and gpu_devices != ():
            warnings.append(
                t("warn.gpu_layers_unsupported", language)
            )
        if tensor_parallel > 1 and tensor_split:
            argv += ["--tensor-split", ",".join(["1"] * tensor_parallel)]
        elif tensor_parallel > 1 and warnings is not None:
            warnings.append(t("warn.tensor_split_unsupported", language))
        if (
            backend == "llamacpp"
            and kv_quant != "f16"
            and _honors_kv_quant(backend, backend_flags)
        ):
            argv += ["--cache-type-k", kv_quant, "--cache-type-v", kv_quant]
            if warnings is not None:
                warnings.append(
                    t(
                        "warn.kv_quant_v_fa",
                        language,
                        model=model.id,
                        kv_quant=kv_quant,
                    )
                )
        if backend == "llamacpp" and n_cpu_moe > 0:
            if not known or "--n-cpu-moe" in flags:
                argv += ["--n-cpu-moe", str(n_cpu_moe)]
            elif warnings is not None:
                warnings.append(
                    t("warn.moe_cpu_unsupported", language, model=model.id)
                )
        if backend == "llamacpp" and spec != "none" and _honors_spec(
            backend, backend_flags, spec
        ):
            if spec == "ngram":
                argv += ["--spec-type", "ngram-simple"]
            elif spec == "draft":
                argv += [
                    "--spec-type", "draft-simple",
                    "--spec-draft-model", spec_draft,
                    "--spec-draft-n-max", str(spec_n_max),
                ]
        elif spec != "none" and warnings is not None:
            warnings.append(
                t("warn.spec_unsupported", language, service=model.id)
            )
        if backend == "llamacpp" and sleep_idle_seconds > 0:
            if not known or "--sleep-idle-seconds" in flags:
                argv += ["--sleep-idle-seconds", str(sleep_idle_seconds)]
            elif warnings is not None:
                warnings.append(
                    t("warn.sleep_idle_unsupported", language, model=model.id)
                )
        if backend == "llamacpp" and cache_reuse > 0:
            if not known or "--cache-reuse" in flags:
                argv += ["--cache-reuse", str(cache_reuse)]
            elif warnings is not None:
                warnings.append(
                    t("warn.cache_reuse_unsupported", language, model=model.id)
                )
        if (
            backend == "llamacpp" and context_shift
            and not embed_only and not rerank_only
        ):
            if not known or "--context-shift" in flags:
                argv.append("--context-shift")
                if warnings is not None:
                    warnings.append(
                        t("warn.context_shift_enabled", language, model=model.id)
                    )
            elif warnings is not None:
                warnings.append(
                    t("warn.context_shift_unsupported", language, model=model.id)
                )
        if backend == "llamacpp" and embed_only:
            if not known or "--embeddings" in flags:
                embedding_flag = "--embeddings"
            elif "--embedding" in flags:
                embedding_flag = "--embedding"
            else:
                embedding_flag = None
            if embedding_flag is not None:
                argv.append(embedding_flag)
            elif warnings is not None:
                warnings.append(
                    t("warn.embeddings_unsupported", language, model=model.id)
                )
            pooling_supported = not known or "--pooling" in flags
            if model.pooling and pooling_supported:
                argv.extend(["--pooling", model.pooling])
            elif warnings is not None:
                warnings.append(
                    t("warn.embeddings_pooling_unknown", language, model=model.id)
                )
            if context > 512:
                physical_batch_supported = not known or any(
                    flag in flags
                    for flag in ("-ub", "--ubatch-size")
                )
                if physical_batch_supported:
                    physical_batch_flag = (
                        "-ub"
                        if not known or "-ub" in flags
                        else "--ubatch-size"
                    )
                    argv += [physical_batch_flag, str(context)]
                elif warnings is not None:
                    warnings.append(
                        t(
                            "warn.embeddings_batch_limit",
                            language,
                            model=model.id,
                            context=context,
                        )
                    )
        if backend == "llamacpp" and rerank_only:
            # llama.cpp serves rerank OR embeddings per instance (single
            # pooling mode); rerank needs a dedicated service.
            if not known or "--reranking" in flags or "--rerank" in flags:
                argv.append("--reranking")
            elif warnings is not None:
                warnings.append(
                    t("warn.rerank_unsupported", language, model=model.id)
                )
    health_path = "/health" if backend == "llamacpp" else "/v1/models"
    return LaunchSpec(argv, env, f"http://127.0.0.1:{port}{health_path}")


@dataclass(frozen=True)
class _Candidate:
    model: ModelSpec
    quant: str
    context: int
    memory: MemoryEstimate
    n_gpu_layers: int
    decode_tps: float
    backend: str
    installed: bool
    kv_quant: str
    requested_kv_quant: str
    score: float
    estimated: bool
    decode_applicable: bool = True
    context_before_embed_cap: int | None = None
    embed_context_cap: int | None = None
    embed_retrieval_limit: RetrievalLimit | None = None
    n_cpu_moe: int = 0


def _bench_value(cache: Mapping[object, float] | None, model: ModelSpec, quant: str,
                 backend: str, gpu_name: str, layers: int,
                 kv_quant: str = "f16", spec: str = "none",
                 n_cpu_moe: int = 0) -> float | None:
    if cache is None:
        return None
    keys: list[object] = [
        benchmark_key(
            model.id, quant, backend, gpu_name, layers, kv_quant, spec,
            n_cpu_moe,
        )
    ]
    if kv_quant == "f16" and spec == "none" and n_cpu_moe == 0:
        keys.extend((
            (model.id, quant, backend, gpu_name, layers),
            f"{model.id}:{quant}:{backend}:{gpu_name}:{layers}",
        ))
    for key in keys:
        if key in cache:
            return float(cache[key])
    return None


def _candidate_score(
    model: ModelSpec,
    quant: str,
    policy: Policy,
    tps: float,
    decode_applicable: bool,
) -> float:
    """Ranking score of one candidate: quality prior weighted by the policy's
    preference, plus a decode-speed term for generative roles, discounted
    when the model does not cover every requested language."""
    wq, ws = {"quality": (1.0, 0.1), "speed": (0.5, 1.0),
              "balanced": (1.0, 0.25)}.get(policy.prefer, (1.0, 0.25))
    prior = _effective_prior(model, quant)
    if not decode_applicable:
        score = 0.0 if prior is None else prior * wq
    else:
        speed_score = min(tps, SPEED_REFERENCE_TPS) / SPEED_REFERENCE_TPS * 100 * ws
        score = (
            speed_score
            if prior is None
            else prior * wq + speed_score
        )
    if policy.languages:
        covers = set(policy.languages).issubset(model.languages)
        score *= 1.0 if covers else 0.7
    return score


def _candidate_for(
    model: ModelSpec, profile: HardwareProfile, policy: Policy,
    cache: Mapping[object, float] | None,
    artifact_cache: Mapping[str, int] | None = None,
    reserved_vram_bytes: float = 0.0,
    reserved_ram_bytes: float = 0.0,
    excluded: list[dict[str, str]] | None = None,
    *,
    allow_unmeasured: bool = False,
    bench_records: Mapping[str, BenchRecord] | None = None,
    unconfirmed: list[dict[str, str]] | None = None,
    embed_input_caps: Mapping[tuple[str, str, str], int] | None = None,
    embed_retrieval_limits: Mapping[
        tuple[str, str, str], RetrievalLimit
    ] | None = None,
) -> list[_Candidate]:
    """Build candidates using the intentionally unchanged score.

    On the bundled simulated profiles, the speed term is saturated for 82 of
    83 candidates on t3-rtx4090-24gb, 67 of 72 on t2-rtx3060-12gb, and 68 of
    89 on t4-rtx6000ada-48gb. On t3 with ``prefer="speed"``, qwen2.5-32b-
    instruct q4_k_m at 38.49 tok/s scored 140.25 above phi-4-14b q5_k_m at
    73.68 tok/s and score 138.00. With ``prefer="quality"`` and speed
    references 30/60/120/240, the choices were 32B q4_k_m at 38.5, phi-4-14b
    q6_k at 63.6, 32B q4_k_m at 38.5, and 32B q5_k_m at 9.0 tok/s,
    respectively. These are the planner's own estimates on bundled simulated
    profiles, not wall-clock measurements. Removing the clip would select the
    0.5B q2_k candidate at 3654.6 tok/s, so a scale-free speed term requires a
    quality floor; the catalog quality prior is unvalidated.
    """
    if model.quality is None and not allow_unmeasured:
        return []
    initial = min(model.max_context, policy.max_context or 8192)
    contexts = list(dict.fromkeys(context for context in (initial, 4096, 2048) if context <= initial))
    candidates: list[_Candidate] = []
    for quant, bpw in BPW.items():
        if quant in UNPLANNED_QUANTS:
            continue
        for context in contexts:
            def estimate_candidate(
                kv_quant: str,
                context_value: int,
                *,
                _quant: str = quant,
            ) -> MemoryEstimate:
                measured_bytes = None
                if artifact_cache is not None:
                    repo_id = model.sources.get("hf_gguf", "")
                    measured_bytes = artifact_cache.get(
                        artifact_key(repo_id, _quant)
                    )
                estimate = estimate_memory(
                    model, _quant, context_value, profile=profile, kv_quant=kv_quant,
                    budget_source=policy.budget_source,
                    weight_bytes=(
                        float(measured_bytes)
                        if measured_bytes is not None else None
                    ),
                )
                if _is_non_generative(model):
                    activation = min(
                        0.02 * estimate.weight_bytes * math.ceil(context_value / 512),
                        512 * 1024**2,
                    )
                    overhead = estimate.compute_overhead + activation
                    estimate = replace(
                        estimate,
                        kv_bytes_per_tok=0.0,
                        kv_cache_bytes=0.0,
                        compute_overhead=overhead,
                        total_bytes=estimate.weight_bytes + overhead,
                    )
                return replace(
                    estimate,
                    vram_budget=max(estimate.vram_budget - reserved_vram_bytes, 0.0),
                    ram_budget=max(estimate.ram_budget - reserved_ram_bytes, 0.0),
                )

            def fit(
                kv_quant: str, context_value: int,
            ) -> tuple[MemoryEstimate, int, str, bool, float, float]:
                base = estimate_candidate(kv_quant, context_value)
                layers = solve_gpu_layers(base, model.n_layers) if profile.gpus else 0
                if profile.tier == Tier.T0_CPU:
                    layers = 0
                backend, installed = _backend(profile, model, layers)
                if backend == "mlx" and 0 < layers < model.n_layers:
                    # mlx_lm.server loads the whole model; there is no partial
                    # -ngl knob to emit, so the split must be all-or-nothing —
                    # budgeting a fraction would commit VRAM the service never
                    # actually leaves free.
                    layers = model.n_layers
                gpu_bytes, cpu_bytes = _split_memory(base, model.n_layers, layers)
                return base, layers, backend, installed, gpu_bytes, cpu_bytes

            accounted_kv_quant = policy.kv_quant
            base, layers, backend, installed, gpu_bytes, cpu_bytes = fit(
                accounted_kv_quant, context,
            )
            context_before_embed_cap = None
            embed_context_cap = None
            embed_retrieval_limit = None
            if _is_embed_only(model) and embed_input_caps is not None:
                embed_context_cap = embed_input_caps.get((
                    model.id.casefold(),
                    quant.casefold(),
                    backend.casefold(),
                ))
                if embed_context_cap is not None and embed_context_cap < context:
                    context_before_embed_cap = context
                    context = embed_context_cap
                    base, layers, backend, installed, gpu_bytes, cpu_bytes = fit(
                        accounted_kv_quant, context,
                    )
            if _is_embed_only(model) and embed_retrieval_limits is not None:
                embed_retrieval_limit = embed_retrieval_limits.get((
                    model.id.casefold(),
                    quant.casefold(),
                    backend.casefold(),
                ))
            if (
                gpu_bytes > base.vram_budget + 1
                or cpu_bytes > base.ram_budget + 1
                or (
                    profile.unified_memory
                    and gpu_bytes + cpu_bytes > base.ram_budget + 1
                )
            ):
                continue
            backend_flags = profile.backend_flags.get(backend)
            if (
                policy.kv_quant != "f16"
                and not _honors_kv_quant(backend, backend_flags)
            ):
                accounted_kv_quant = "f16"
                base = estimate_candidate(accounted_kv_quant, context)
                layers = solve_gpu_layers(base, model.n_layers) if profile.gpus else 0
                if profile.tier == Tier.T0_CPU:
                    layers = 0
                if backend == "mlx" and 0 < layers < model.n_layers:
                    layers = model.n_layers
                gpu_bytes, cpu_bytes = _split_memory(base, model.n_layers, layers)
                if (
                    gpu_bytes > base.vram_budget + 1
                    or cpu_bytes > base.ram_budget + 1
                    or (
                        profile.unified_memory
                        and gpu_bytes + cpu_bytes > base.ram_budget + 1
                    )
                ):
                    continue
            if backend == "llamacpp" and profile.backend_gpu_devices.get("llamacpp") == ():
                layers = 0
                gpu_bytes, cpu_bytes = _split_memory(base, model.n_layers, layers)
                if (
                    gpu_bytes > base.vram_budget + 1
                    or cpu_bytes > base.ram_budget + 1
                ):
                    continue
            if not _has_source(backend, model):
                continue
            gpu_name = profile.gpus[0].name if profile.gpus else "cpu"
            decode_applicable = not _is_non_generative(model)
            bench = (
                _bench_value(
                    cache, model, quant, backend, gpu_name, layers, accounted_kv_quant,
                    policy.spec,
                )
                if decode_applicable
                else None
            )
            bench_record = (
                bench_records.get(
                    benchmark_key(
                        model.id, quant, backend, gpu_name, layers,
                        accounted_kv_quant, policy.spec,
                    )
                )
                if decode_applicable and bench_records is not None else None
            )
            confirmed = (
                not decode_applicable
                or bench is None
                or bench_records is None
                or (
                    bench_record is not None
                    and bench_record.harness == BENCH_HARNESS_VERSION
                    and bench_record.confirmations >= 2
                )
            )
            memory = MemoryEstimate(**{**asdict(base), "cpu_bytes": cpu_bytes,
                                       "gpu_bytes": gpu_bytes, "n_gpu_layers": layers})
            tps = (
                bench if bench is not None else _throughput(
                    model,
                    memory,
                    layers,
                    profile,
                    model.params * bpw / 8,
                )
            ) if decode_applicable else 0.0
            if decode_applicable and tps < policy.min_decode_tps and not confirmed:
                if bench is not None and unconfirmed is not None:
                    unconfirmed.append({
                        "model": model.id,
                        "quant": quant,
                        "tps": f"{bench:.2f}",
                        "threshold": f"{policy.min_decode_tps:.2f}",
                    })
            elif decode_applicable and tps < policy.min_decode_tps:
                if bench is not None and excluded is not None:
                    estimate = _throughput(
                        model,
                        memory,
                        layers,
                        profile,
                        model.params * bpw / 8,
                    )
                    if estimate >= policy.min_decode_tps:
                        excluded.append({
                            "model": model.id,
                            "quant": quant,
                            "tps": f"{bench:.2f}",
                            "threshold": f"{policy.min_decode_tps:.2f}",
                        })
                continue
            score = _candidate_score(model, quant, policy, tps, decode_applicable)
            candidates.append(_Candidate(
                model, quant, context, memory, layers,
                tps if decode_applicable else 0.0,
                backend, installed, accounted_kv_quant, policy.kv_quant, score,
                bench is None, decode_applicable=decode_applicable,
                context_before_embed_cap=context_before_embed_cap,
                embed_context_cap=embed_context_cap,
                embed_retrieval_limit=embed_retrieval_limit,
            ))
            # MoE expert-offload variant: llama.cpp's --n-cpu-moe K keeps
            # every layer's dense tensors on the GPU while the expert
            # tensors of the first K MoE layers stream from RAM, which
            # usually beats the uniform partial -ngl offload for MoE
            # models whose experts dominate the weight bytes. The score
            # decides between this variant and the plain candidate.
            moe_k: int | None = None
            if (
                decode_applicable
                and backend == "llamacpp"
                and base.moe_layers > 0
                and 0 < layers < model.n_layers
                and profile.backend_gpu_devices.get("llamacpp") != ()
                and _supports_gpu_layers(backend_flags)
                and (backend_flags is None or "--n-cpu-moe" in backend_flags)
            ):
                moe_k = solve_moe_cpu_layers(base)
            if moe_k:
                moe_base = replace(base, n_cpu_moe=moe_k)
                moe_gpu, moe_cpu = _split_memory(
                    moe_base, model.n_layers, model.n_layers
                )
                if (
                    moe_gpu <= base.vram_budget + 1
                    and moe_cpu <= base.ram_budget + 1
                ):
                    moe_memory = replace(
                        moe_base,
                        gpu_bytes=moe_gpu,
                        cpu_bytes=moe_cpu,
                        n_gpu_layers=model.n_layers,
                    )
                    moe_bench = _bench_value(
                        cache, model, quant, backend, gpu_name,
                        model.n_layers, accounted_kv_quant, policy.spec,
                        moe_k,
                    )
                    moe_tps = (
                        moe_bench
                        if moe_bench is not None
                        else _throughput(
                            model, moe_memory, model.n_layers, profile,
                            model.params * bpw / 8,
                        )
                    )
                    if moe_tps >= policy.min_decode_tps:
                        moe_score = _candidate_score(
                            model, quant, policy, moe_tps, decode_applicable,
                        )
                        candidates.append(_Candidate(
                            model, quant, context, moe_memory,
                            model.n_layers, moe_tps, backend, installed,
                            accounted_kv_quant, policy.kv_quant, moe_score,
                            moe_bench is None,
                            decode_applicable=decode_applicable,
                            n_cpu_moe=moe_k,
                        ))
            break
    return sorted(candidates, key=lambda item: item.score, reverse=True)


def _catalog_role(role: str) -> str:
    if role == "worker":
        return "chat"
    if role == "rerank":
        return "embed"
    return role


def _serves_role(model: ModelSpec, role: str) -> bool:
    # Dedicated rerankers (roles=["rerank"]) exist alongside dual-use embed
    # models; both can serve the rerank role, and quality ranks them.
    if role == "rerank":
        return "rerank" in model.roles or "embed" in model.roles
    return _catalog_role(role) in model.roles


def split_memory(memory: MemoryEstimate, model_layers: int, layers: int) -> tuple[float, float]:
    if memory.n_cpu_moe > 0 and memory.moe_layers > 0:
        # MoE expert offload: all dense tensors stay on the GPU (layers is
        # model_layers by construction) while the expert tensors of the
        # first n_cpu_moe MoE layers stream from RAM.
        expert_cpu = (
            memory.moe_expert_bytes_per_layer
            * min(memory.n_cpu_moe, memory.moe_layers)
        )
        gpu_bytes = (
            memory.weight_bytes - expert_cpu
            + memory.kv_cache_bytes + memory.compute_overhead
        )
        return gpu_bytes, expert_cpu
    on_gpu = layers > 0
    gpu_bytes = memory.per_layer_bytes * layers + (
        memory.kv_cache_bytes + memory.compute_overhead if on_gpu else 0.0
    )
    cpu_bytes = memory.per_layer_bytes * (model_layers - layers) + (
        0.0 if on_gpu else memory.kv_cache_bytes + memory.compute_overhead
    )
    return gpu_bytes, cpu_bytes


_split_memory = split_memory


GPU_LAYER_FLAGS = ("-ngl", "--gpu-layers", "--n-gpu-layers")
KV_CACHE_TYPE_FLAGS = ("--cache-type-k", "--cache-type-v")
SPEC_TYPE_FLAGS = ("--spec-type",)
SPEC_DRAFT_FLAGS = ("--spec-draft-model", "--spec-draft-n-max")


def _supports_gpu_layers(
    flags: frozenset[str] | tuple[str, ...] | None,
) -> bool:
    return flags is None or any(flag in flags for flag in GPU_LAYER_FLAGS)


def _honors_kv_quant(
    backend: str,
    backend_flags: frozenset[str] | tuple[str, ...] | None,
) -> bool:
    if backend != "llamacpp":
        return False
    return backend_flags is None or all(flag in backend_flags for flag in KV_CACHE_TYPE_FLAGS)


def _honors_spec(
    backend: str,
    backend_flags: frozenset[str] | tuple[str, ...] | None,
    kind: str,
) -> bool:
    if backend != "llamacpp":
        return False
    required = SPEC_TYPE_FLAGS + (
        SPEC_DRAFT_FLAGS if kind == "draft" else ()
    )
    return backend_flags is None or all(flag in backend_flags for flag in required)


def _plan_group(group: list[str], pools: dict[str, list[_Candidate]]) -> _Candidate | None:
    if not group:
        return None
    ids = {candidate.model.id for candidate in pools.get(group[0], [])}
    for role in group[1:]:
        ids &= {candidate.model.id for candidate in pools.get(role, [])}
    return next((candidate for candidate in pools[group[0]] if candidate.model.id in ids), None)


def _speed_saturation_warning(
    role: str,
    chosen: _Candidate,
    pool: list[_Candidate],
    policy: Policy,
) -> str | None:
    if (
        not chosen.decode_applicable
        or policy.prefer != "speed"
        or chosen.decode_tps < SPEED_REFERENCE_TPS
    ):
        return None
    faster = [
        candidate for candidate in pool
        if candidate.decode_applicable
        and candidate.decode_tps > chosen.decode_tps
        and candidate.decode_tps >= SPEED_REFERENCE_TPS
    ]
    if not faster:
        return None
    other = max(faster, key=lambda candidate: candidate.decode_tps)
    return t(
        "warn.speed_saturated",
        policy.lang,
        role=role,
        chosen=chosen.model.id,
        chosen_quant=chosen.quant,
        chosen_tps=f"{chosen.decode_tps:.1f}",
        other=other.model.id,
        other_quant=other.quant,
        other_tps=f"{other.decode_tps:.1f}",
        reference=f"{SPEED_REFERENCE_TPS:.1f}",
    )


def _reserved_memory(
    services: Sequence[PlannedService], swap_group: Sequence[str],
) -> tuple[float, float]:
    swap_names = set(swap_group)
    resident = [service for service in services if service.name not in swap_names]
    swapped = [service for service in services if service.name in swap_names]
    return (
        sum(service.memory.gpu_bytes for service in resident)
        + max((service.memory.gpu_bytes for service in swapped), default=0.0),
        sum(service.memory.cpu_bytes for service in resident)
        + max((service.memory.cpu_bytes for service in swapped), default=0.0),
    )


def _spec_draft_path(value: str) -> Path | None:
    candidate = Path(value).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    models = nmesh_home() / "models"
    if not models.is_dir():
        return None
    wanted = value.casefold()
    return next(
        (
            item.resolve()
            for item in models.glob("*.gguf")
            if item.stem.casefold() == wanted
        ),
        None,
    )


def _draft_kv_per_tok(
    path: Path, kv_quant: str, context: int
) -> float | None:
    """Effective per-token KV rate of a draft model from its GGUF header.

    llama.cpp sizes the draft context at llama_n_ctx(ctx_tgt) — the draft
    allocates one full-size KV stream per slot, so its rate folds into
    kv_bytes_per_tok exactly like the target's. Returns None when the header
    lacks the attention layout needed to size it.
    """
    info = gguf_info(path)
    if info is None or info.block_count <= 0:
        return None
    head_dim = info.key_length or (
        info.embedding_length // info.head_count if info.head_count > 0 else 0
    )
    kv_heads = info.head_count_kv or info.head_count
    if head_dim <= 0 or kv_heads <= 0:
        return None
    elem_bytes = {"f16": 2, "q8_0": 1}[kv_quant]
    tok_layer_bytes = 2 * kv_heads * head_dim * elem_bytes
    swa_layers = (
        min(info.swa_layers, info.block_count)
        if info.sliding_window > 0 else 0
    )
    if swa_layers:
        swa_tokens = min(context, info.sliding_window + SWA_UBATCH_TOKENS)
        return tok_layer_bytes * (
            (info.block_count - swa_layers)
            + swa_layers * (swa_tokens / context)
        )
    return tok_layer_bytes * info.block_count


def _spec_identity(path: Path) -> RoleIdentity:
    return RoleIdentity(
        model_id=path.stem,
        quant="",
        backend="llamacpp",
        artifact=service_fingerprint("llamacpp", str(path)) or "",
    )


def _spec_for_service(
    candidate: _Candidate,
    profile: HardwareProfile,
    policy: Policy,
    memory: MemoryEstimate,
    warnings: list[str],
    language: str,
) -> tuple[str, str, MemoryEstimate]:
    if policy.spec == "none":
        return "none", "", memory
    if candidate.backend != "llamacpp":
        warnings.append(t("warn.spec_unsupported", language, service=candidate.model.id))
        return "none", "", memory
    backend_flags = profile.backend_flags.get(candidate.backend)
    if not _honors_spec(candidate.backend, backend_flags, policy.spec):
        warnings.append(t("warn.spec_unsupported", language, service=candidate.model.id))
        return "none", "", memory
    draft_path: Path | None = None
    draft_kv_per_tok = 0.0
    draft_bytes = 0
    if policy.spec == "draft":
        draft_path = _spec_draft_path(policy.spec_draft)
        if draft_path is None:
            warnings.append(
                t("warn.spec_draft_missing", language, service=candidate.model.id,
                  draft=policy.spec_draft)
            )
            return "none", "", memory
        if candidate.n_gpu_layers > 0:
            warnings.append(
                t("warn.spec_draft_gpu_unmodeled", language,
                  service=candidate.model.id)
            )
            return "none", "", memory
        kv_rate = _draft_kv_per_tok(
            draft_path, candidate.kv_quant, candidate.context
        )
        if kv_rate is None:
            warnings.append(
                t(
                    "warn.spec_draft_kv_unmodeled",
                    language,
                    service=candidate.model.id,
                )
            )
        else:
            draft_kv_per_tok = kv_rate
        try:
            draft_bytes = draft_path.stat().st_size
        except OSError:
            warnings.append(
                t("warn.spec_draft_missing", language, service=candidate.model.id,
                  draft=policy.spec_draft)
            )
            return "none", "", memory
        draft_kv = draft_kv_per_tok * candidate.context * memory.parallel_slots
        if memory.cpu_bytes + draft_bytes + draft_kv > memory.ram_budget + 1:
            warnings.append(
                t(
                    "warn.spec_draft_no_fit",
                    language,
                    service=candidate.model.id,
                    bytes=int(draft_bytes + draft_kv),
                )
            )
            return "none", "", memory
    target = RoleIdentity(
        model_id=candidate.model.id,
        quant=candidate.quant,
        backend=candidate.backend,
        artifact=service_fingerprint(
            candidate.backend,
            _source_for(candidate.backend, candidate.model, candidate.quant),
        ) or "",
    )
    spec_config = SpecConfig(
        kind=policy.spec,
        draft=_spec_identity(draft_path) if draft_path is not None else None,
        n_max=policy.spec_n_max,
    )
    try:
        cache = load_cache()
    except (OSError, TypeError, ValueError):
        cache = {}
    record = best_for(
        cache,
        target,
        spec_config,
        engine_identity(profile),
    )
    decision, reason = decide(record)
    if not policy.ignore_spec_evidence and decision != "allow":
        speeds = "-"
        if record is not None:
            speeds = ", ".join(
                f"{item.name}={item.speedup:.2f}x" for item in record.classes
            ) or "-"
        warnings.append(
            t(
                "warn.spec_refused",
                language,
                service=candidate.model.id,
                reason=reason,
                speeds=speeds,
            )
        )
        return "none", "", memory
    if policy.ignore_spec_evidence:
        warnings.append(t("warn.spec_override", language, service=candidate.model.id))
    if draft_path is not None:
        draft_kv = draft_kv_per_tok * candidate.context * memory.parallel_slots
        memory = replace(
            memory,
            weight_bytes=memory.weight_bytes + draft_bytes,
            # The draft's rate folds into kv_bytes_per_tok so the slot-rescale
            # in _assign_slots budgets one draft KV stream per added slot.
            kv_bytes_per_tok=memory.kv_bytes_per_tok + draft_kv_per_tok,
            kv_cache_bytes=memory.kv_cache_bytes + draft_kv,
            total_bytes=memory.total_bytes + draft_bytes + draft_kv,
            cpu_bytes=memory.cpu_bytes + draft_bytes + draft_kv,
        )
    return policy.spec, str(draft_path or ""), memory


def _add_service(group: list[str], candidate: _Candidate, profile: HardwareProfile,
                 services: list[PlannedService], swap_group: list[str],
                 role_to_service: dict[str, str], hints: list[str],
                 missing_backends: list[str], warnings: list[str],
                 language: str = "en",
                 resident_override: bool | None = None,
                 spec_policy: Policy | None = None) -> None:
    if not candidate.installed:
        if candidate.backend == "llamacpp":
            hints.append(t(
                INSTALL_HINTS["llamacpp"], language,
                tools=t(f"install.llamacpp.tools_{profile.os}", language),
            ))
        else:
            hints.append(t(INSTALL_HINTS[candidate.backend], language))
        if candidate.backend not in missing_backends:
            missing_backends.append(candidate.backend)
    indices: list[int] = []
    tensor_parallel = 1
    name = group[0]
    port = _service_port_base() + len(services)
    if port > 65535:
        raise ValueError(
            f"service port {port} (base + {len(services)}) exceeds 65535"
        )
    layers = candidate.n_gpu_layers
    memory = candidate.memory
    spec_kind, spec_draft, memory = _spec_for_service(
        candidate,
        profile,
        spec_policy or Policy(),
        memory,
        warnings,
        language,
    )
    backend_flags = profile.backend_flags.get(candidate.backend)
    gpu_devices = profile.backend_gpu_devices.get(candidate.backend)
    if (
        candidate.backend == "llamacpp"
        and (not _supports_gpu_layers(backend_flags) or gpu_devices == ())
    ):
        model_layers = max(
            1, round(memory.weight_bytes / memory.per_layer_bytes)
        )
        layers = 0
        gpu_bytes, cpu_bytes = _split_memory(memory, model_layers, layers)
        memory = replace(
            memory, n_gpu_layers=layers, gpu_bytes=gpu_bytes, cpu_bytes=cpu_bytes
        )
    if (
        candidate.context_before_embed_cap is not None
        and candidate.embed_context_cap is not None
    ):
        warnings.append(
            t(
                "warn.embed_context_capped",
                language,
                model=candidate.model.id,
                quant=candidate.quant,
                backend=candidate.backend,
                context=candidate.context_before_embed_cap,
                cap=candidate.embed_context_cap,
            )
        )
    if (
        candidate.embed_retrieval_limit is not None
        and candidate.context > candidate.embed_retrieval_limit.degraded_tokens
    ):
        limit = candidate.embed_retrieval_limit
        if limit.chunk_recovers is True:
            warning_key = (
                "warn.embed_retrieval_pooled"
                if limit.pool_recovers is True
                else "warn.embed_retrieval_client"
                if limit.pool_recovers is False
                else "warn.embed_retrieval_recovered"
            )
            warning_args = {
                "degraded": limit.degraded_tokens,
                "chunk": limit.chunk_tokens,
                "chunk_chars": limit.chunk_tokens,
                "hits": limit.chunk_hits,
                "trials": limit.chunk_trials,
                "pool_hits": limit.pool_hits,
                "pool_trials": limit.pool_trials,
            }
        elif limit.chunk_recovers is False:
            warning_key = "warn.embed_retrieval_unrecovered"
            warning_args = {"degraded": limit.degraded_tokens}
        else:
            warning_key = "warn.embed_retrieval_degraded"
            warning_args = {
                "degraded": limit.degraded_tokens,
                "context": candidate.context,
            }
        warnings.append(
            t(
                warning_key,
                language,
                model=candidate.model.id,
                quant=candidate.quant,
                backend=candidate.backend,
                **warning_args,
            )
        )
    launch = _launch(
        candidate.backend, candidate.model, candidate.quant, candidate.context,
        port, layers or 0, tensor_parallel,
        backend_flags=backend_flags,
        kv_quant=candidate.kv_quant,
        warnings=warnings,
        gpu_devices=gpu_devices,
        language=language,
        roles=group,
        spec=spec_kind,
        spec_draft=spec_draft,
        spec_n_max=(spec_policy.spec_n_max if spec_policy is not None else 3),
        sleep_idle_seconds=(
            spec_policy.sleep_idle_seconds if spec_policy is not None else 0
        ),
        cache_reuse=(spec_policy.cache_reuse if spec_policy is not None else 0),
        context_shift=(
            spec_policy.context_shift if spec_policy is not None else False
        ),
        n_cpu_moe=candidate.n_cpu_moe,
        binary=profile.backend_paths.get(candidate.backend),
        requested_kv_quant=candidate.requested_kv_quant,
    )
    service = PlannedService(
        name, group, candidate.model.id, _source_for(candidate.backend, candidate.model, candidate.quant),
        _download_repo_for(candidate.backend, candidate.model),
        candidate.quant, candidate.backend, candidate.context,
        (
            11434 if candidate.backend == "ollama"
            else 10100 if candidate.backend == "magnitude"
            else port
        ),
        indices,
        None if candidate.backend in {"vllm", "mlx", "ollama", "magnitude"} else layers,
        (
            True
            if candidate.backend == "magnitude"
            else resident_override
            if resident_override is not None
            else profile.tier not in {Tier.T0_CPU, Tier.T1_LOW} or not services
        ),
        memory,
        candidate.decode_tps if candidate.decode_applicable else None,
        candidate.estimated,
        launch,
        candidate.model.languages,
        kv_quant=candidate.kv_quant,
        spec=spec_kind,
        spec_draft=spec_draft,
        n_cpu_moe=candidate.n_cpu_moe,
    )
    if candidate.n_cpu_moe > 0:
        warnings.append(
            t(
                "warn.moe_cpu_offload",
                language,
                service=name,
                layers=candidate.n_cpu_moe,
                model=candidate.model.id,
            )
        )
    if candidate.requested_kv_quant != candidate.kv_quant:
        warnings.append(
            t(
                (
                    "warn.ollama_kv_quant_env"
                    if candidate.backend == "ollama"
                    else "warn.kv_quant_unsupported"
                ),
                language,
                service=name,
                backend=candidate.backend,
                requested=candidate.requested_kv_quant,
            )
        )
    if candidate.kv_quant != "f16":
        warnings.append(
            t(
                "warn.kv_quant_speed_unmodeled",
                language,
                service=name,
                kv_quant=candidate.kv_quant,
            )
        )
    services.append(service)
    for role in group:
        role_to_service[role] = name
    if not service.resident:
        swap_group.append(name)


def _rebuild_launch(service: PlannedService, tensor_parallel: int,
                    layers: int | None,
                    backend_flags: frozenset[str] | tuple[str, ...] | None = None,
                    warnings: list[str] | None = None,
                    gpu_devices: tuple[str, ...] | None = None,
                    language: str = "en") -> LaunchSpec:
    argv = list(service.launch.argv)
    if service.backend == "vllm":
        if tensor_parallel > 1:
            if "--tensor-parallel-size" in argv:
                set_flag_value(argv, "--tensor-parallel-size", str(tensor_parallel))
            else:
                argv.extend(["--tensor-parallel-size", str(tensor_parallel)])
        elif "--tensor-parallel-size" in argv:
            index = argv.index("--tensor-parallel-size")
            del argv[index:index + 2]
    elif service.backend == "llamacpp":
        if tensor_parallel > 1:
            parts = (
                list(service.tensor_split)
                if len(service.tensor_split) == tensor_parallel
                else [1] * tensor_parallel
            )
            value = ",".join(str(part) for part in parts)
            supported = backend_flags is None or "--tensor-split" in backend_flags
            if supported and "--tensor-split" in argv:
                set_flag_value(argv, "--tensor-split", value)
            elif supported:
                argv.extend(["--tensor-split", value])
            else:
                if "--tensor-split" in argv:
                    index = argv.index("--tensor-split")
                    del argv[index:index + 2]
                if warnings is not None:
                    warnings.append(
                        t("warn.tensor_split_unsupported", language)
                    )
        elif "--tensor-split" in argv:
            index = argv.index("--tensor-split")
            del argv[index:index + 2]
        if "--n-cpu-moe" in argv:
            index = argv.index("--n-cpu-moe")
            if service.n_cpu_moe > 0:
                set_flag_value(argv, "--n-cpu-moe", str(service.n_cpu_moe))
            else:
                del argv[index:index + 2]
        elif service.n_cpu_moe > 0 and (
            backend_flags is None or "--n-cpu-moe" in backend_flags
        ):
            argv += ["--n-cpu-moe", str(service.n_cpu_moe)]
        gpu_layer_flags = GPU_LAYER_FLAGS
        gpu_layers_supported = gpu_devices != () and _supports_gpu_layers(backend_flags)
        if layers is not None and gpu_layers_supported:
            for flag in gpu_layer_flags:
                if flag in argv:
                    set_flag_value(argv, flag, str(layers))
                    break
        elif not gpu_layers_supported:
            removed = False
            for flag in gpu_layer_flags:
                if flag in argv:
                    index = argv.index(flag)
                    del argv[index:index + 2]
                    removed = True
            if removed and warnings is not None and gpu_devices != ():
                warnings.append(
                    t("warn.gpu_layers_unsupported", language)
                )
    return replace(service.launch, argv=argv)


def _cpu_llamacpp_service(
    service: PlannedService,
    backend_flags: frozenset[str] | tuple[str, ...] | None,
    warnings: list[str],
    gpu_devices: tuple[str, ...] | None = None,
    language: str = "en",
) -> PlannedService:
    if (
        service.backend != "llamacpp"
        or (_supports_gpu_layers(backend_flags) and gpu_devices != ())
    ):
        return service
    model_layers = max(
        1, round(service.memory.weight_bytes / service.memory.per_layer_bytes)
    )
    memory = replace(service.memory, n_gpu_layers=0, n_cpu_moe=0)
    gpu_bytes, cpu_bytes = _split_memory(memory, model_layers, 0)
    memory = replace(memory, gpu_bytes=gpu_bytes, cpu_bytes=cpu_bytes)
    launch = _rebuild_launch(
        replace(service, n_cpu_moe=0), 1, 0, backend_flags, warnings,
        gpu_devices=gpu_devices, language=language,
    )
    return replace(
        service, n_gpu_layers=0, n_cpu_moe=0, memory=memory,
        launch=launch, tensor_split=(),
    )


def _place_services(
    services: list[PlannedService],
    profile: HardwareProfile,
    policy: Policy,
    swap_group: Sequence[str],
    warnings: list[str],
) -> list[PlannedService]:
    services = [
        _cpu_llamacpp_service(
            service, profile.backend_flags.get(service.backend), warnings,
            profile.backend_gpu_devices.get(service.backend), policy.lang,
        )
        for service in services
    ]
    for service in services:
        if service.backend == "ollama":
            warnings.append(
                t(
                    "warn.ollama_quant_estimate",
                    policy.lang,
                    service=service.name,
                )
            )
        elif service.backend == "magnitude":
            warnings.append(
                t(
                    "warn.magnitude_estimate",
                    policy.lang,
                    service=service.name,
                )
            )

    if not profile.gpus:
        return services
    indices = [gpu.index for gpu in profile.gpus]
    budgets = {
        gpu.index: _gpu_budget(gpu, policy.budget_source) for gpu in profile.gpus
    }
    ram_budget = _profile_budgets(profile, policy.budget_source)[1]
    ram_used = 0.0
    remaining = dict(budgets)
    swap_reserved = {index: 0.0 for index in indices}
    swap_names = set(swap_group)
    ordered = sorted(
        services,
        key=lambda item: (item.name in swap_names, -item.memory.gpu_bytes),
    )
    placed: dict[str, PlannedService] = {}
    cpu_fallback_warned: set[str] = set()

    def warn_cpu_fallback(service: PlannedService) -> None:
        if (
            profile.gpus
            and service.n_gpu_layers is not None
            and service.backend not in {"ollama", "vllm", "mlx", "magnitude"}
            and (service.n_gpu_layers == 0 or not service.gpu_indices)
            and service.name not in cpu_fallback_warned
        ):
            warnings.append(
                t(
                    "warn.gpu_layers_cpu_fallback",
                    policy.lang,
                    service=service.name,
                )
            )
            cpu_fallback_warned.add(service.name)

    for service in ordered:
        original_layers = service.n_gpu_layers
        original_moe = service.n_cpu_moe
        if service.memory.gpu_bytes <= 0:
            warn_cpu_fallback(service)
            placed[service.name] = service
            ram_used += service.memory.cpu_bytes
            continue
        is_swap = service.name in swap_names
        fits = [
            index for index in indices
            if service.memory.gpu_bytes
            <= remaining[index] + (swap_reserved[index] if is_swap else 0.0) + 1
        ]
        placement_budget = 0.0
        if fits:
            target = min(fits, key=lambda index: (remaining[index], index))
            assigned = [target]
            tensor_parallel = 1
            placement_budget = remaining[target] + (
                swap_reserved[target] if is_swap else 0.0
            )
            committed = service.memory.gpu_bytes
            if is_swap:
                committed = max(swap_reserved[target], committed)
                remaining[target] -= committed - swap_reserved[target]
                swap_reserved[target] = committed
            else:
                remaining[target] -= committed
        elif (
            service.backend in {"llamacpp", "vllm"}
            and len(indices) > 1
            and (
                service.backend == "llamacpp"
                or service.memory.gpu_bytes
                <= min(remaining[index] for index in indices)
                * len(indices)
                + 1
            )
        ):
            assigned = indices
            tensor_parallel = len(indices)
            proportional = service.backend == "llamacpp"
            ratios = (
                _split_ratios([remaining[index] for index in indices])
                if proportional
                else tuple(1 for _ in indices)
            )
            placement_budget = (
                sum(remaining[index] for index in indices)
                if proportional
                else min(remaining[index] for index in indices) * tensor_parallel
            )
            reserve_split = True
            if (
                service.backend == "llamacpp"
                and service.n_gpu_layers is not None
                and service.memory.gpu_bytes > placement_budget + 1
            ):
                model_layers = max(
                    1, round(
                        service.memory.weight_bytes / service.memory.per_layer_bytes
                    ),
                )
                adjusted = replace(service.memory, vram_budget=placement_budget)
                layers, moe_k, gpu_bytes, cpu_bytes = _resolve_gpu_fit(
                    adjusted, model_layers
                )
                if cpu_bytes <= adjusted.ram_budget + 1:
                    service = replace(
                        service,
                        n_gpu_layers=layers,
                        n_cpu_moe=moe_k,
                        memory=replace(
                            adjusted,
                            gpu_bytes=gpu_bytes,
                            cpu_bytes=cpu_bytes,
                            n_cpu_moe=moe_k,
                            n_gpu_layers=layers,
                        ),
                    )
                    if layers == 0:
                        assigned = []
                        tensor_parallel = 1
                        reserve_split = False
                    else:
                        reserve_split = True
            if reserve_split:
                service = replace(service, tensor_split=ratios)
                ratio_total = sum(ratios)
                for position, index in enumerate(indices):
                    committed = (
                        service.memory.gpu_bytes * ratios[position] / ratio_total
                    )
                    if is_swap:
                        new_reserved = max(swap_reserved[index], committed)
                        remaining[index] -= new_reserved - swap_reserved[index]
                        swap_reserved[index] = new_reserved
                    else:
                        remaining[index] -= committed
            else:
                service = replace(service, tensor_split=())
            if (
                reserve_split and proportional
                and len(set(ratios)) > 1
            ):
                warnings.append(
                    t(
                        "warn.tensor_split_proportional", policy.lang,
                        service=service.name,
                        split=",".join(str(part) for part in ratios),
                    )
                )
        else:
            ram_resident = service.backend in {"ollama", "vllm", "mlx", "magnitude"}
            if ram_resident:
                total_bytes = service.memory.cpu_bytes + service.memory.gpu_bytes
                if ram_used + total_bytes <= ram_budget + 1:
                    placed[service.name] = replace(
                        service,
                        gpu_indices=[],
                        memory=replace(
                            service.memory,
                            gpu_bytes=0.0,
                            cpu_bytes=total_bytes,
                        ),
                    )
                    ram_used += total_bytes
                    warnings.append(
                        t("warn.backend_placement_estimate", policy.lang,
                          service=service.name, backend=service.backend)
                    )
                    continue
            target = max(indices, key=lambda index: (remaining[index], -index))
            assigned = [target]
            tensor_parallel = 1
            placement_budget = remaining[target] + (
                swap_reserved[target] if is_swap else 0.0
            )
            committed = service.memory.gpu_bytes
            remaining[target] -= committed
            if ram_resident:
                # RAM-resident backends only land on one GPU when RAM is full.
                warnings.append(
                    t("warn.gpu_over_budget", policy.lang, service=service.name,
                      committed=committed, budget=budgets[target])
                )

        current = replace(service, gpu_indices=assigned)
        if (
            current.backend == "llamacpp"
            and current.n_gpu_layers is not None
            and len(assigned) == 1
        ):
            model_layers = max(
                1, round(
                    current.memory.weight_bytes / current.memory.per_layer_bytes
                ),
            )
            target_budget = placement_budget
            card_memory = replace(current.memory, vram_budget=target_budget)
            layers, moe_k, gpu_bytes, cpu_bytes = _resolve_gpu_fit(
                card_memory, model_layers
            )
            if (
                layers < current.n_gpu_layers
                or moe_k != current.n_cpu_moe
            ):
                adjusted = replace(
                    card_memory, n_gpu_layers=layers, n_cpu_moe=moe_k
                )
                if (
                    cpu_bytes <= adjusted.ram_budget + 1
                    and gpu_bytes <= target_budget + 1
                ):
                    old_bytes = current.memory.gpu_bytes
                    current = replace(
                        current,
                        n_gpu_layers=layers,
                        n_cpu_moe=moe_k,
                        memory=replace(
                            adjusted, gpu_bytes=gpu_bytes, cpu_bytes=cpu_bytes
                        ),
                    )
                    if is_swap:
                        committed = max(swap_reserved[assigned[0]], gpu_bytes)
                        remaining[assigned[0]] += (
                            swap_reserved[assigned[0]] - committed
                        )
                        swap_reserved[assigned[0]] = committed
                    else:
                        remaining[assigned[0]] += old_bytes - gpu_bytes
                    if layers == 0:
                        assigned = []
                        current = replace(current, gpu_indices=[])
                else:
                    warnings.append(
                        t("warn.layers_reduced", policy.lang, service=service.name,
                          layers=layers, previous=current.n_gpu_layers)
                    )
                    if service.memory.gpu_bytes > target_budget:
                        warnings.append(
                            t("warn.gpu_over_budget", policy.lang,
                              service=service.name,
                              committed=service.memory.gpu_bytes,
                              budget=budgets[assigned[0]])
                        )
            else:
                current = replace(
                    current, memory=card_memory
                )
        if (
            tensor_parallel != 1
            or current.n_gpu_layers != original_layers
            or current.n_cpu_moe != original_moe
            or (tensor_parallel == 1 and "--tensor-split" in current.launch.argv)
        ):
            current = replace(
                current,
                launch=_rebuild_launch(
                    current, tensor_parallel, current.n_gpu_layers,
                    profile.backend_flags.get(current.backend), warnings,
                    gpu_devices=profile.backend_gpu_devices.get(current.backend),
                    language=policy.lang,
                ),
            )
        pin = (
            {}
            if current.launch.shared_daemon
            else _gpu_pin_env(profile, current.gpu_indices)
        )
        if pin:
            if "HIP_VISIBLE_DEVICES" in pin:
                # ROCR_VISIBLE_DEVICES/GPU_DEVICE_ORDINAL filter ROCr-level
                # agents under a different numbering and apply before the
                # HIP pin — they cannot be neutralized by rewriting indices.
                for leak in ("ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
                    if os.environ.get(leak):
                        warnings.append(
                            t(
                                "warn.gpu_visibility_env",
                                policy.lang,
                                service=current.name,
                                env=leak,
                            )
                        )
            current = replace(
                current,
                launch=replace(
                    current.launch, env={**current.launch.env, **pin}
                ),
            )
            warnings.append(
                t("note.gpu_pinned", policy.lang, service=current.name,
                  indices=",".join(str(index) for index in current.gpu_indices))
            )
        warn_cpu_fallback(current)
        placed[service.name] = current
        ram_used += current.memory.cpu_bytes
    return [placed[service.name] for service in services]


SLOT_CAPS = {
    "llamacpp": 8,
    "vllm": 32,
    "mlx": 1,
    "ollama": 1,
    "magnitude": 1,
}
SLOT_SPARE_FRACTION = 0.5


def _memory_with_slots(
    memory: MemoryEstimate,
    context: int,
    slots: int,
) -> MemoryEstimate:
    kv_cache_bytes = (
        memory.kv_bytes_per_tok * context + memory.recurrent_state_bytes
    ) * slots
    return replace(
        memory,
        kv_cache_bytes=kv_cache_bytes,
        total_bytes=(
            memory.weight_bytes + kv_cache_bytes + memory.compute_overhead
        ),
        parallel_slots=slots,
    )


def _assign_slots(
    services: list[PlannedService],
    profile: HardwareProfile,
    policy: Policy,
    swap_group: Sequence[str] = (),
    warnings: list[str] | None = None,
) -> list[PlannedService]:
    """Assign memory-fitting parallel slots.

    One CPU machine measured 46.2 tok/s alone, 38.69 per request at two
    slots, 36.84 at four, and 23.30 at eight, with aggregate throughput of
    71.04, 125.22, and 147.50 tok/s respectively. This is one model on one
    CPU machine with llama.cpp and does not generalize. Slot counts are still
    derived from free memory; that is not evidence of a throughput benefit.
    """
    vram_budget = {
        gpu.index: _gpu_budget(gpu, policy.budget_source) for gpu in profile.gpus
    }
    ram_budget = _profile_budgets(profile, policy.budget_source)[1]
    swap_names = set(swap_group)

    def domain(service: PlannedService) -> tuple[str, tuple[int, ...]]:
        if service.gpu_indices:
            return "gpu", tuple(service.gpu_indices)
        if profile.gpus and service.n_gpu_layers is not None and service.n_gpu_layers > 0:
            return "gpu", tuple(gpu.index for gpu in profile.gpus)
        return "cpu", ()

    def budget(key: tuple[str, tuple[int, ...]]) -> float:
        kind, indices = key
        if kind == "cpu":
            return ram_budget
        return sum(vram_budget.get(index, 0.0) for index in indices)

    def effective_layers(service: PlannedService, model_layers: int) -> int:
        if service.n_gpu_layers is not None:
            return service.n_gpu_layers
        return model_layers if service.gpu_indices else 0

    grouped: dict[tuple[str, tuple[int, ...]], list[PlannedService]] = {}
    for service in services:
        grouped.setdefault(domain(service), []).append(service)
    usage: dict[tuple[str, tuple[int, ...]], float] = {}
    swap_usage: dict[tuple[str, tuple[int, ...]], dict[str, float]] = {}
    swap_accounted: dict[tuple[str, tuple[int, ...]], float] = {}
    for key, members in grouped.items():
        resident = [item for item in members if item.name not in swap_names]
        swapped = [item for item in members if item.name in swap_names]
        usage[key] = sum(
            item.memory.gpu_bytes if key[0] == "gpu" else item.memory.cpu_bytes
            for item in resident
        )
        if swapped:
            swap_usage[key] = {
                item.name: (
                    item.memory.gpu_bytes
                    if key[0] == "gpu"
                    else item.memory.cpu_bytes
                )
                for item in swapped
            }
            swap_accounted[key] = max(swap_usage[key].values(), default=0.0)
            usage[key] += swap_accounted[key]

    result: list[PlannedService] = []
    for service in services:
        cap = SLOT_CAPS.get(service.backend, 1)
        model_layers = max(
            1, round(service.memory.weight_bytes / service.memory.per_layer_bytes)
        )
        full_gpu = (
            service.n_gpu_layers is None
            or service.n_gpu_layers >= model_layers
        )
        supports_slots = (
            cap > 1
        )
        if service.backend == "llamacpp":
            flags = profile.backend_flags.get("llamacpp")
            if flags is not None and not any(
                flag in flags for flag in ("-np", "--parallel")
            ):
                supports_slots = False
        requested = policy.parallel_slots
        if requested is not None:
            requested = max(1, requested)
        explicit = requested is not None and requested > 1
        if explicit and not supports_slots and warnings is not None:
            warnings.append(
                t("warn.slots_unsupported", policy.lang, service=service.name,
                  backend=service.backend, requested=requested)
            )
        eligible = (
            supports_slots
            and (full_gpu or explicit)
            and service.memory.kv_bytes_per_tok > 0
        )
        slots = 1
        key = domain(service)
        leftover = max(budget(key) - usage[key], 0.0)
        if eligible and requested != 1:
            kv_per_slot = (
                service.memory.kv_bytes_per_tok * service.context
                + service.memory.recurrent_state_bytes
            )
            if kv_per_slot > 0:
                if requested is None:
                    available_extra = math.floor(
                        leftover * SLOT_SPARE_FRACTION / kv_per_slot
                    )
                    slots = min(cap, 1 + max(available_extra, 0))
                else:
                    available = math.floor(leftover / kv_per_slot)
                    slots = min(cap, requested, 1 + max(available, 0))
        slots = max(1, slots)
        if slots > 1:
            rewritten = _memory_with_slots(
                service.memory, service.context, slots,
            )
            layers = effective_layers(service, model_layers)
            gpu_bytes, cpu_bytes = _split_memory(rewritten, model_layers, layers)
            domain_fit = gpu_bytes <= budget(key) + 1 if key[0] == "gpu" else True
            if not domain_fit or cpu_bytes > ram_budget + 1:
                slots = 1
        if explicit and supports_slots and slots != requested and warnings is not None:
            warnings.append(
                t("warn.slots_clamped", policy.lang, service=service.name,
                  requested=requested, slots=slots)
            )
        if slots > 1 and warnings is not None and service.decode_tps is not None:
            warnings.append(
                t("warn.slots_tradeoff", policy.lang, service=service.name,
                  slots=slots, tps=f"{service.decode_tps:.1f}")
            )
        rewritten = _memory_with_slots(
            service.memory, service.context, slots,
        )
        gpu_bytes, cpu_bytes = _split_memory(
            rewritten,
            model_layers,
            effective_layers(service, model_layers),
        )
        rewritten = replace(rewritten, gpu_bytes=gpu_bytes, cpu_bytes=cpu_bytes)
        gpu_fraction = None
        if service.backend == "vllm" and profile.gpus:
            indices = service.gpu_indices or [gpu.index for gpu in profile.gpus]
            total_vram = sum(
                gpu.total_vram_bytes for gpu in profile.gpus if gpu.index in indices
            )
            if total_vram > 0:
                # --gpu-memory-utilization caps vLLM's total use at
                # fraction*card_total; emit exactly the planned share
                # (ceil-rounded so formatting never under-emits it).
                gpu_fraction = min(
                    1.0,
                    math.ceil(rewritten.gpu_bytes / total_vram * 1000) / 1000,
                )
        launch = _rewrite_launch(
            service, slots, gpu_fraction,
            profile.backend_flags.get(service.backend), warnings, policy.lang,
        )
        result.append(replace(service, memory=rewritten, launch=launch))
        old_bytes = (
            service.memory.gpu_bytes if key[0] == "gpu" else service.memory.cpu_bytes
        )
        new_bytes = rewritten.gpu_bytes if key[0] == "gpu" else rewritten.cpu_bytes
        if service.name in swap_names:
            swap_usage.setdefault(key, {})[service.name] = new_bytes
            new_accounted = max(swap_usage[key].values())
            usage[key] += new_accounted - swap_accounted.get(key, 0.0)
            swap_accounted[key] = new_accounted
        else:
            usage[key] += new_bytes - old_bytes
    return result


def _rewrite_launch(
    service: PlannedService, slots: int, gpu_fraction: float | None,
    backend_flags: frozenset[str] | tuple[str, ...] | None = None,
    warnings: list[str] | None = None,
    language: str = "en",
) -> LaunchSpec:
    argv = list(service.launch.argv)
    if service.backend == "llamacpp":
        known = backend_flags is not None
        flags: frozenset[str] | tuple[str, ...] = (
            backend_flags if backend_flags is not None else ()
        )
        parallel = not known or any(
            flag in flags for flag in ("-np", "--parallel")
        )
        if "-c" in argv:
            set_flag_value(
                argv, "-c",
                str(service.context * slots if parallel else service.context)
            )
        else:
            argv.extend([
                "-c", str(service.context * slots if parallel else service.context)
            ])
        if parallel and "--parallel" in argv:
            set_flag_value(argv, "--parallel", str(slots))
        elif parallel:
            argv.extend(["--parallel", str(slots)])
        elif "--parallel" in argv:
            index = argv.index("--parallel")
            del argv[index:index + 2]
        if not parallel and warnings is not None and slots > 1:
            warnings.append(
                t("warn.parallel_clamped", language, requested=slots)
            )
    elif service.backend == "vllm":
        if "--max-num-seqs" in argv:
            set_flag_value(argv, "--max-num-seqs", str(slots))
        else:
            argv.extend(["--max-num-seqs", str(slots)])
        if gpu_fraction is not None:
            formatted = f"{gpu_fraction:.3f}"
            if "--gpu-memory-utilization" in argv:
                set_flag_value(argv, "--gpu-memory-utilization", formatted)
            else:
                argv.extend(["--gpu-memory-utilization", formatted])
    return replace(service.launch, argv=argv)


_VLLM_SLEEP_MIN_VERSION = (0, 9)


def _vllm_supports_sleep(profile: HardwareProfile) -> bool:
    """True when the probed vLLM advertises sleep mode (>= 0.9). The version
    string comes from `vllm --version`; an absent or unparseable value is
    treated as unsupported so a too-old engine never sees the flag."""
    version = profile.available_backends.get("vllm") or ""
    match = re.search(r"(\d+)\.(\d+)", version)
    return match is not None and (
        int(match.group(1)), int(match.group(2))
    ) >= _VLLM_SLEEP_MIN_VERSION


def _enable_vllm_sleep_mode(
    services: list[PlannedService],
    profile: HardwareProfile,
    swap_group: Sequence[str],
    warnings: list[str],
    language: str,
) -> list[PlannedService]:
    """Give non-resident vLLM services `--enable-sleep-mode` so a swap switch
    parks the engine (weights to CPU RAM, VRAM freed) instead of killing and
    cold-reloading it. Only swap-group members qualify — resident services
    gain nothing and the dev-mode endpoints stay off their sockets. Sleep
    support needs vLLM >= 0.9; older builds keep the kill-and-restart path.
    """
    swap_names = set(swap_group)
    supported = _vllm_supports_sleep(profile)
    result: list[PlannedService] = []
    for service in services:
        if service.backend != "vllm" or service.name not in swap_names:
            result.append(service)
            continue
        if not supported:
            warnings.append(t(
                "warn.vllm_sleep_unsupported", language,
                service=service.name,
                version=profile.available_backends.get("vllm") or "?",
            ))
            result.append(service)
            continue
        result.append(replace(
            service,
            sleep_mode=True,
            launch=replace(
                service.launch,
                argv=[*service.launch.argv, "--enable-sleep-mode"],
                env={**service.launch.env, "VLLM_SERVER_DEV_MODE": "1"},
            ),
        ))
    return result


def _eval_evidence_warnings(
    services: Sequence[PlannedService],
    catalog: Sequence[ModelSpec],
    measured: Mapping[tuple[str, ...], float | EvalSummary],
    profile: HardwareProfile,
    selected: Policy,
    bench_cache: Mapping[object, float] | None,
    artifact_cache: Mapping[str, int] | None,
    *,
    bench_records: Mapping[str, BenchRecord] | None,
    bench_unconfirmed: list[dict[str, str]],
    embed_input_caps: Mapping[tuple[str, str, str], int] | None,
    embed_retrieval_limits: Mapping[tuple[str, str, str], RetrievalLimit] | None,
    incomparable_pairs: set[tuple[str, str]],
) -> list[str]:
    """Warnings where eval evidence contradicts or cannot rank candidates."""
    warnings: list[str] = []
    catalog_by_id = {model.id: model for model in catalog}
    contradiction_pairs: set[tuple[str, str, str, str]] = set()
    indistinguishable_pairs: set[tuple[str, str, str, str]] = set()
    eval_mismatch_models: set[str] = set()
    underpowered_emitted = False
    for service in services:
        selected_model = catalog_by_id.get(service.model_id)
        if selected_model is None:
            continue
        selected_evidence = measured.get(
            (
                service.model_id.casefold(),
                service.quant.casefold(),
                service.backend.casefold(),
            )
        )
        if selected_evidence is None:
            if (
                service.model_id not in eval_mismatch_models
                and any(
                    key[0] == service.model_id.casefold()
                    for key in measured
                )
            ):
                eval_mismatch_models.add(service.model_id)
                warnings.append(t(
                    "warn.eval_config_mismatch",
                    selected.lang,
                    model=service.model_id,
                    quant=service.quant,
                    backend=service.backend,
                ))
            continue
        selected_rate = (
            selected_evidence.pass_rate
            if isinstance(selected_evidence, EvalSummary)
            else selected_evidence
        )
        for role in service.roles:
            for other in catalog:
                if _catalog_role(role) not in other.roles:
                    continue
                same_model = other.id == service.model_id
                candidates = _candidate_for(
                    other, profile, selected, bench_cache, artifact_cache,
                    bench_records=bench_records,
                    unconfirmed=bench_unconfirmed,
                    embed_input_caps=embed_input_caps,
                    embed_retrieval_limits=embed_retrieval_limits,
                )
                if same_model:
                    candidates = [
                        candidate for candidate in candidates
                        if candidate.quant.casefold() != service.quant.casefold()
                        and isinstance(
                            measured.get(
                                (
                                    other.id.casefold(),
                                    candidate.quant.casefold(),
                                    candidate.backend.casefold(),
                                )
                            ),
                            EvalSummary,
                        )
                    ]
                else:
                    if not any(
                        key[0] == other.id.casefold() for key in measured
                    ):
                        continue
                    if candidates:
                        candidates = [max(
                            candidates, key=lambda candidate: candidate.score,
                        )]
                for other_candidate in candidates:
                    other_evidence = measured.get(
                        (
                            other.id.casefold(),
                            other_candidate.quant.casefold(),
                            other_candidate.backend.casefold(),
                        )
                    )
                    if not isinstance(selected_evidence, EvalSummary) or not isinstance(
                        other_evidence, EvalSummary
                    ):
                        continue
                    if not _comparable_evidence(
                        other_evidence, selected_evidence,
                    ):
                        pair, message = _incomparable_warning(
                            service.model_id,
                            (
                                other_candidate.quant,
                                other_candidate.backend,
                                other_evidence,
                            ),
                            (
                                service.quant,
                                service.backend,
                                selected_evidence,
                            ),
                            selected.lang,
                            left_model_id=other.id,
                            right_model_id=service.model_id,
                        )
                        if pair not in incomparable_pairs:
                            incomparable_pairs.add(pair)
                            warnings.append(message)
                        continue
                    other_rate = other_evidence.pass_rate
                    other_prior = _effective_prior(
                        other, other_candidate.quant,
                    )
                    selected_prior = _effective_prior(
                        selected_model, service.quant,
                    )
                    evidence_test = _evidence_p_value(
                        other_evidence, selected_evidence,
                    )
                    suite_size = evidence_test.compared
                    same_backend = (
                        other_candidate.backend.casefold()
                        == service.backend.casefold()
                    )
                    other_penalty = QUANT_PENALTY[other_candidate.quant]
                    selected_penalty = QUANT_PENALTY[service.quant]
                    if (
                        same_model
                        and same_backend
                        and other_penalty > selected_penalty
                        and other_rate >= selected_rate
                        and evidence_test.p_value >= 0.05
                    ):
                        quant_pair = (
                            other.id,
                            other_candidate.quant,
                            service.model_id,
                            service.quant,
                        )
                        if quant_pair not in indistinguishable_pairs:
                            indistinguishable_pairs.add(quant_pair)
                            warnings.append(t(
                                "note.quant_indistinguishable",
                                selected.lang,
                                role=role,
                                model=service.model_id,
                                other_quant=other_candidate.quant,
                                other_rate=other_rate,
                                selected_quant=service.quant,
                                selected_rate=selected_rate,
                                compared=suite_size,
                                p_value=evidence_test.p_value,
                                penalty_gap=other_penalty - selected_penalty,
                                selected_penalty=selected_penalty,
                                other_penalty=other_penalty,
                                minimum=min_resolvable_difference(suite_size),
                            ))
                        continue
                    if (
                        other_rate <= selected_rate
                        or other_prior is None
                        or selected_prior is None
                        or other_prior >= selected_prior
                    ):
                        continue
                    if evidence_test.p_value < 0.05:
                        quant_pair = (
                            other.id,
                            other_candidate.quant,
                            service.model_id,
                            service.quant,
                        )
                        if quant_pair in contradiction_pairs:
                            continue
                        contradiction_pairs.add(quant_pair)
                        if same_model:
                            warnings.append(t(
                                "warn.quant_penalty_contradiction",
                                selected.lang,
                                role=role,
                                model=service.model_id,
                                other_quant=other_candidate.quant,
                                other_rate=other_rate,
                                selected_quant=service.quant,
                                selected_rate=selected_rate,
                                other_penalty=QUANT_PENALTY[
                                    other_candidate.quant
                                ],
                                selected_penalty=QUANT_PENALTY[service.quant],
                                p_value=evidence_test.p_value,
                                compared=evidence_test.compared,
                            ))
                        else:
                            warnings.append(t(
                                "warn.quality_contradiction",
                                selected.lang,
                                role=role,
                                other=other.id,
                                other_rate=other_rate,
                                selected=service.model_id,
                                selected_rate=selected_rate,
                                other_prior=other.quality,
                                selected_prior=selected_model.quality,
                                p_value=evidence_test.p_value,
                                compared=evidence_test.compared,
                            ))
                    elif not underpowered_emitted:
                        underpowered_emitted = True
                        if evidence_test.paired:
                            note_key = "note.eval_underpowered_paired"
                            discordant = (
                                evidence_test.better_only
                                + evidence_test.worse_only
                            )
                            imbalance = min_discordant_imbalance(discordant)
                            note_params = {
                                "tasks": suite_size,
                                "discordant": discordant,
                                "better_only": evidence_test.better_only,
                                "worse_only": evidence_test.worse_only,
                                "p_value": evidence_test.p_value,
                                "required": min_discordant_for_significance(),
                                "imbalance": imbalance if imbalance is not None else "-",
                            }
                        else:
                            note_key = (
                                "note.eval_underpowered"
                                if suite_size < len(EXTENDED_TASKS)
                                else "note.eval_underpowered_full"
                            )
                            note_params = {
                                "tasks": suite_size,
                                "other_rate": other_rate,
                                "selected_rate": selected_rate,
                                "p_value": evidence_test.p_value,
                                "minimum": min_resolvable_difference(suite_size),
                            }
                            if suite_size < len(EXTENDED_TASKS):
                                note_params.update({
                                    "upgrade_tasks": len(EXTENDED_TASKS),
                                    "upgrade_minimum": min_resolvable_difference(
                                        len(EXTENDED_TASKS),
                                    ),
                                })
                        warnings.append(t(
                            note_key,
                            selected.lang,
                            **note_params,
                        ))
    return warnings

def _evidence_warnings(
    services: Sequence[PlannedService],
    eval_depth_coverage: Mapping[tuple[str, str, str], int] | None,
    eval_depth_lost: Mapping[tuple[str, str, str], int] | None,
    embed_input_caps: Mapping[tuple[str, str, str], int] | None,
    embed_measured: Collection[tuple[str, str, str]] | None,
    lang: str,
) -> list[str]:
    """Warnings about measured context depth and embed input caps for the
    placed services; order matches the previous inline loops."""
    out: list[str] = []
    if eval_depth_coverage is not None or eval_depth_lost is not None:
        for service in services:
            key = (
                service.model_id.casefold(),
                service.quant.casefold(),
                service.backend.casefold(),
            )
            lost_depth = (
                eval_depth_lost.get(key)
                if eval_depth_lost is not None
                else None
            )
            if lost_depth is not None and service.context >= lost_depth:
                out.append(t(
                    "warn.context_depth_broken",
                    lang,
                    model=service.model_id,
                    quant=service.quant,
                    backend=service.backend,
                    context=service.context,
                    depth=lost_depth,
                ))
                continue
            measured_depth = (
                eval_depth_coverage.get(key)
                if eval_depth_coverage is not None
                else None
            )
            if measured_depth is not None and service.context > measured_depth:
                out.append(t(
                    "warn.context_unmeasured",
                    lang,
                    model=service.model_id,
                    quant=service.quant,
                    backend=service.backend,
                    context=service.context,
                    depth=measured_depth,
                ))
    if embed_input_caps is not None:
        for service in services:
            if not _is_embed_only(service):
                continue
            key = (  # embed caps stay embed-only; rerankers have no embed cap
                service.model_id.casefold(),
                service.quant.casefold(),
                service.backend.casefold(),
            )
            cap = embed_input_caps.get(key)
            if cap is not None:
                continue
            if embed_measured is not None and key in embed_measured:
                out.append(t(
                    "note.embed_context_untruncated",
                    lang,
                    model=service.model_id,
                    quant=service.quant,
                    backend=service.backend,
                    context=service.context,
                ))
            else:
                out.append(t(
                    "warn.embed_context_unverified",
                    lang,
                    model=service.model_id,
                    quant=service.quant,
                    backend=service.backend,
                    command=f"nmesh bench --service {service.name}",
                ))
    return out


def build_plan(profile: HardwareProfile, catalog: Sequence[ModelSpec],
               policy: Policy | None = None,
               bench_cache: Mapping[object, float] | None = None,
               eval_cache: Mapping[
                   tuple[str, str, str], float | EvalSummary
               ] | None = None,
               artifact_cache: Mapping[str, int] | None = None,
               bench_records: Mapping[str, BenchRecord] | None = None,
               *,
               eval_depth_coverage: Mapping[tuple[str, str, str], int] | None = None,
               eval_depth_lost: Mapping[tuple[str, str, str], int] | None = None,
               embed_input_caps: Mapping[tuple[str, str, str], int] | None = None,
               embed_retrieval_limits: Mapping[
                   tuple[str, str, str], RetrievalLimit
               ] | None = None,
               embed_measured: Collection[tuple[str, str, str]] | None = None,
               ) -> Plan:
    selected = policy or Policy()
    roles = list(dict.fromkeys(selected.roles))
    requested_model_ids = {
        model_id.casefold() for model_id in selected.model_ids if model_id.strip()
    }
    catalog_models = [
        model for model in catalog
        if not requested_model_ids or model.id.casefold() in requested_model_ids
    ]
    measured = {
        tuple(item.casefold() for item in key): value
        for key, value in (eval_cache or {}).items()
        if isinstance(key, tuple)
        and len(key) == 3
        and all(isinstance(item, str) for item in key)
        and (
            isinstance(value, EvalSummary)
            or (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and 0.0 <= value <= 1.0
            )
        )
    }
    warning_params = profile.warning_params
    warnings = [
        t(
            warning,
            selected.lang,
            **(warning_params[index] if index < len(warning_params) else {}),
        )
        for index, warning in enumerate(profile.warnings)
    ]
    leaked = [
        name
        for name in _RESOLUTION_ENV_VARS
        if os.environ.get(name)
    ]
    if leaked:
        warnings.append(
            t("warn.resolution_env_leak", selected.lang, vars=", ".join(leaked))
        )
    stale_bench_records = sum(
        record.harness != BENCH_HARNESS_VERSION
        for record in (bench_records or {}).values()
    )
    if stale_bench_records:
        warnings.append(t(
            "warn.bench_harness_mismatch",
            selected.lang,
            count=stale_bench_records,
        ))
    known_model_ids = {model.id.casefold() for model in catalog}
    for model_id in selected.model_ids:
        if model_id.casefold() not in known_model_ids:
            warnings.append(t("warn.model_unknown", selected.lang, model=model_id))
    unmeasured = sorted(
        model.id
        for model in catalog
        if model.quality is None
        and any(_serves_role(model, role) for role in roles)
        and model.id.casefold() not in requested_model_ids
    )
    if unmeasured:
        shown = ", ".join(unmeasured[:5])
        remaining = (
            f"; {len(unmeasured) - 5} more"
            if len(unmeasured) > 5
            else ""
        )
        warnings.append(
            t(
                "warn.quality_unmeasured",
                selected.lang,
                models=shown,
                remaining=remaining,
            )
        )
    if profile.backend_gpu_devices.get("llamacpp") == () and profile.gpus:
        warnings.append(
            t("warn.backend_no_gpu", selected.lang)
        )
    hints: list[str] = []
    missing_backends: list[str] = []
    for model in catalog_models:
        if (
            any(_serves_role(model, role) for role in roles)
            and not any(
                source in model.sources
                for source in ("hf", "hf_gguf", "ollama", "magnitude")
            )
        ):
            warnings.append(
                t("warn.no_source", selected.lang, model=model.id)
            )
    if profile.tier in {Tier.T0_CPU, Tier.T1_LOW, Tier.T2_MID, Tier.T3_HIGH}:
        groups = [[role for role in roles if role in {"chat", "code"}]]
        groups += [[role] for role in roles if role in {"embed", "rerank"}]
    else:
        groups = [[role] for role in roles if role != "worker"]
    if "worker" in roles:
        groups.append(["worker"])
    services: list[PlannedService] = []
    swap_group: list[str] = []
    role_to_service: dict[str, str] = {}
    bench_excluded: list[dict[str, str]] = []
    bench_unconfirmed: list[dict[str, str]] = []
    total_download = 0
    seen_downloads: set[str] = set()
    incomparable_pairs: set[tuple[str, str]] = set()
    for group in [item for item in groups if item]:
        reserved_vram, reserved_ram = _reserved_memory(services, swap_group)
        pools = {role: sorted(
            (candidate for model in catalog_models
             if _serves_role(model, role)
             for candidate in _candidate_for(
                 model, profile, selected, bench_cache, artifact_cache,
                 reserved_vram_bytes=reserved_vram,
                 reserved_ram_bytes=reserved_ram,
                 excluded=bench_excluded,
                 allow_unmeasured=model.id.casefold() in requested_model_ids,
                 bench_records=bench_records,
                 unconfirmed=bench_unconfirmed,
                 embed_input_caps=embed_input_caps,
                 embed_retrieval_limits=embed_retrieval_limits,
             )
             if role != "rerank" or candidate.backend == "llamacpp"),
            key=lambda item: item.score, reverse=True,
        ) for role in group}
        empty_pools = None
        if reserved_vram or reserved_ram:
            empty_pools = {role: sorted(
                (candidate for model in catalog_models
                 if _serves_role(model, role)
                 for candidate in _candidate_for(
                     model,
                     profile,
                     selected,
                     bench_cache,
                     artifact_cache,
                     allow_unmeasured=model.id.casefold() in requested_model_ids,
                     bench_records=bench_records,
                     unconfirmed=bench_unconfirmed,
                     embed_input_caps=embed_input_caps,
                     embed_retrieval_limits=embed_retrieval_limits,
                 )
                 if role != "rerank" or candidate.backend == "llamacpp"),
                key=lambda item: item.score, reverse=True,
            ) for role in group}

        def exclude_used_magnitude(
            candidate_pool_sets: tuple[
                dict[str, list[_Candidate]] | None,
                dict[str, list[_Candidate]] | None,
            ] = (pools, empty_pools),
        ) -> None:
            if not any(service.backend == "magnitude" for service in services):
                return
            for candidate_pools in candidate_pool_sets:
                if candidate_pools is None:
                    continue
                for role, candidates in candidate_pools.items():
                    candidate_pools[role] = [
                        candidate
                        for candidate in candidates
                        if candidate.backend != "magnitude"
                    ]

        exclude_used_magnitude()

        def apply_eval_override(
            current_group: list[str], current: _Candidate,
            source_pools: dict[str, list[_Candidate]] = pools,
        ) -> _Candidate:
            if not selected.eval_evidence:
                return current
            selected_evidence = measured.get(
                (
                    current.model.id.casefold(),
                    current.quant.casefold(),
                    current.backend.casefold(),
                )
            )
            if not isinstance(selected_evidence, EvalSummary):
                return current
            alternatives: list[
                tuple[_Candidate, EvalSummary, EvidenceTest]
            ] = []
            alternative_pairs = sorted({
                (candidate.model.id, candidate.quant)
                for pool in source_pools.values()
                for candidate in pool
                if (
                    candidate.model.id,
                    candidate.quant,
                ) != (current.model.id, current.quant)
            })
            for model_id, quant in alternative_pairs:
                if model_id != current.model.id:
                    model_candidates = {
                        role: [
                            candidate for candidate in pool
                            if candidate.model.id == model_id
                        ]
                        for role, pool in source_pools.items()
                    }
                    planned = _plan_group(current_group, model_candidates)
                    if planned is None or planned.quant != quant:
                        continue
                restricted = {
                    role: [
                        candidate for candidate in pool
                        if (
                            candidate.model.id == model_id
                            and candidate.quant == quant
                        )
                    ]
                    for role, pool in source_pools.items()
                }
                alternative = _plan_group(current_group, restricted)
                if alternative is None:
                    continue
                alternative_evidence = measured.get(
                    (
                        alternative.model.id.casefold(),
                        alternative.quant.casefold(),
                        alternative.backend.casefold(),
                    )
                )
                if not isinstance(alternative_evidence, EvalSummary):
                    continue
                if not _comparable_evidence(
                    alternative_evidence, selected_evidence,
                ):
                    pair, message = _incomparable_warning(
                        current.model.id,
                        (
                            alternative.quant,
                            alternative.backend,
                            alternative_evidence,
                        ),
                        (
                            current.quant,
                            current.backend,
                            selected_evidence,
                        ),
                        selected.lang,
                        left_model_id=alternative.model.id,
                        right_model_id=current.model.id,
                    )
                    if pair not in incomparable_pairs:
                        incomparable_pairs.add(pair)
                        warnings.append(message)
                    continue
                if alternative_evidence.pass_rate <= selected_evidence.pass_rate:
                    continue
                evidence_test = _evidence_p_value(
                    alternative_evidence, selected_evidence,
                )
                if evidence_test.p_value < 0.05:
                    alternatives.append((
                        alternative, alternative_evidence, evidence_test,
                    ))
            if not alternatives:
                return current
            alternative, evidence, evidence_test = alternatives[0]
            for option in alternatives[1:]:
                if (
                    option[1].pass_rate,
                    option[0].score,
                    option[0].model.id,
                ) > (
                    evidence.pass_rate,
                    alternative.score,
                    alternative.model.id,
                ):
                    alternative, evidence, evidence_test = option
            if alternative.model.id == current.model.id:
                warnings.append(t(
                    "warn.eval_evidence_override_quant",
                    selected.lang,
                    role=current_group[0],
                    model=current.model.id,
                    other_quant=alternative.quant,
                    other_rate=evidence.pass_rate,
                    selected_quant=current.quant,
                    selected_rate=selected_evidence.pass_rate,
                    other_penalty=QUANT_PENALTY[alternative.quant],
                    selected_penalty=QUANT_PENALTY[current.quant],
                    p_value=evidence_test.p_value,
                    compared=evidence_test.compared,
                ))
            else:
                warnings.append(t(
                    "warn.eval_evidence_override",
                    selected.lang,
                    role=current_group[0],
                    other=alternative.model.id,
                    other_rate=evidence.pass_rate,
                    selected=current.model.id,
                    selected_rate=selected_evidence.pass_rate,
                    other_prior=alternative.model.quality,
                    selected_prior=current.model.quality,
                    p_value=evidence_test.p_value,
                    compared=evidence_test.compared,
                ))
            return alternative

        def warn_capacity_tradeoff(
            role: str, chosen: _Candidate, empty: _Candidate | None,
            committed_vram: float = reserved_vram,
            committed_ram: float = reserved_ram,
        ) -> None:
            if (
                empty is not None
                and (
                    chosen.model.id != empty.model.id
                    or chosen.quant != empty.quant
                )
            ):
                warnings.append(
                    t(
                        "warn.selection_capacity_tradeoff",
                        selected.lang,
                        role=role,
                        chosen_model=chosen.model.id,
                        chosen_quant=chosen.quant,
                        empty_model=empty.model.id,
                        empty_quant=empty.quant,
                        reserved_vram_gib=committed_vram / GIB,
                        reserved_ram_gib=committed_ram / GIB,
                    )
                )

        if group == ["worker"]:
            lead_name = role_to_service.get("chat", "")
            lead = next(
                (service for service in services if service.name == lead_name),
                None,
            )
            lead_model = next(
                (
                    model for model in catalog
                    if model.id.casefold() == lead.model_id.casefold()
                ),
                None,
            ) if lead is not None else None
            worker_candidates = (
                [
                    item for item in pools["worker"]
                    if lead is not None and lead_model is not None
                    and item.model.id != lead.model_id
                    and item.model.params < lead_model.params
                    and item.memory.weight_bytes <= lead.memory.weight_bytes
                    and item.decode_applicable
                    and lead.decode_tps is not None
                    and item.decode_tps >= lead.decode_tps
                ]
                if lead is not None else []
            )
            if worker_candidates:
                candidate = min(
                    worker_candidates,
                    key=lambda item: (-item.score, item.model.id, item.quant),
                )
                _add_service(
                    group, candidate, profile, services, swap_group,
                    role_to_service, hints, missing_backends, warnings,
                    selected.lang, resident_override=True,
                    spec_policy=selected,
                )
                worker = services[-1]
                resident_vram, resident_ram = _reserved_memory(
                    services, swap_group
                )
                vram_budget, ram_budget = _profile_budgets(
                    profile, selected.budget_source
                )
                if (
                    not worker.resident
                    or worker.name in swap_group
                    or resident_vram > vram_budget + 1
                    or resident_ram > ram_budget + 1
                ):
                    services.pop()
                    role_to_service.pop("worker", None)
                    if worker.name in swap_group:
                        swap_group.remove(worker.name)
                    warnings.append(
                        t("warn.worker_not_coresident", selected.lang)
                    )
                else:
                    download_key = f"{candidate.model.id}|{candidate.quant}"
                    if download_key not in seen_downloads:
                        seen_downloads.add(download_key)
                        total_download += int(candidate.memory.disk_needed)
            else:
                warnings.append(t("warn.worker_not_coresident", selected.lang))
            continue

        group_candidate = _plan_group(group, pools)
        if group_candidate is None and len(group) > 1:
            for role in group:
                role_pool = pools.get(role, [])
                if role_pool:
                    role_candidate = apply_eval_override([role], role_pool[0])
                    saturation_warning = _speed_saturation_warning(
                        role, role_candidate, pools[role], selected,
                    )
                    if saturation_warning is not None:
                        warnings.append(saturation_warning)
                    empty_candidate = (
                        empty_pools.get(role, [None])[0] if empty_pools else None
                    )
                    warn_capacity_tradeoff(role, role_candidate, empty_candidate)
                    _add_service(
                        [role], role_candidate, profile, services, swap_group,
                        role_to_service, hints, missing_backends, warnings,
                        selected.lang, spec_policy=selected,
                    )
                    exclude_used_magnitude()
                    download_key = f"{role_candidate.model.id}|{role_candidate.quant}"
                    if download_key not in seen_downloads:
                        seen_downloads.add(download_key)
                        total_download += int(role_candidate.memory.disk_needed)
                else:
                    warnings.append(t("warn.no_candidate", selected.lang, role=role))
            continue
        if group_candidate is None:
            warnings.append(t("warn.no_candidate", selected.lang, role=group[0]))
            continue
        group_candidate = apply_eval_override(group, group_candidate)
        saturation_warning = _speed_saturation_warning(
            group[0], group_candidate, pools[group[0]], selected,
        )
        if saturation_warning is not None:
            warnings.append(saturation_warning)
        empty_candidate = (
            _plan_group(group, empty_pools) if empty_pools is not None else None
        )
        warn_capacity_tradeoff(group[0], group_candidate, empty_candidate)
        _add_service(
            group, group_candidate, profile, services, swap_group, role_to_service,
            hints, missing_backends, warnings, selected.lang, spec_policy=selected,
        )
        download_key = f"{group_candidate.model.id}|{group_candidate.quant}"
        if download_key not in seen_downloads:
            seen_downloads.add(download_key)
            total_download += int(group_candidate.memory.disk_needed)
    seen_unconfirmed: set[str] = set()
    for measurement in bench_unconfirmed:
        identity = f"{measurement['model']}|{measurement['quant']}"
        if identity in seen_unconfirmed:
            continue
        seen_unconfirmed.add(identity)
        warnings.append(t(
            "warn.bench_unconfirmed",
            selected.lang,
            model=measurement["model"],
            quant=measurement["quant"],
            tps=measurement["tps"],
            threshold=measurement["threshold"],
        ))
    seen_excluded: set[str] = set()
    for exclusion in bench_excluded:
        model_id = exclusion["model"]
        if model_id in seen_excluded:
            continue
        seen_excluded.add(model_id)
        warnings.append(t(
            "warn.bench_excluded",
            selected.lang,
            model=model_id,
            quant=exclusion["quant"],
            tps=exclusion["tps"],
            threshold=exclusion["threshold"],
        ))
    services = _place_services(services, profile, selected, swap_group, warnings)
    services = _assign_slots(services, profile, selected, swap_group, warnings)
    services = _enable_vllm_sleep_mode(
        services, profile, swap_group, warnings, selected.lang
    )
    selected_unmeasured: set[str] = set()
    for service in services:
        if service.model_id.casefold() in requested_model_ids:
            catalog_model = next(
                (
                    item for item in catalog_models
                    if item.id.casefold() == service.model_id.casefold()
                ),
                None,
            )
            if catalog_model is not None and catalog_model.quality is None:
                selected_unmeasured.add(catalog_model.id)
    warnings.extend(_evidence_warnings(
        services, eval_depth_coverage, eval_depth_lost,
        embed_input_caps, embed_measured, selected.lang,
    ))
    decode_services = [
        service for service in services if not _is_non_generative(service)
    ]
    service_rates = {
        service.name: measured.get((
            service.model_id.casefold(),
            service.quant.casefold(),
            service.backend.casefold(),
        ))
        for service in decode_services
    }
    measured_rates = [
        (service, rate) for service, rate in (
            (service, service_rates[service.name])
            for service in decode_services
        )
        if isinstance(rate, EvalSummary)
    ]
    if decode_services and len(measured_rates) == len(decode_services):
        for service, rate in measured_rates:
            warnings.append(t(
                "note.quality_measured_selected",
                selected.lang,
                model=service.model_id,
                quant=service.quant,
                backend=service.backend,
                rate=f"{rate.passed}/{rate.n_tasks}",
                suite=rate.suite,
            ))
    else:
        warnings.append(t("warn.quality_prior", selected.lang))
    for model_id in sorted(selected_unmeasured):
        warnings.append(
            t("warn.quality_unmeasured_selected", selected.lang, model=model_id)
        )
    if eval_cache is not None:
        warnings.extend(
            _eval_evidence_warnings(
                services,
                catalog,
                measured,
                profile,
                selected,
                bench_cache,
                artifact_cache,
                bench_records=bench_records,
                bench_unconfirmed=bench_unconfirmed,
                embed_input_caps=embed_input_caps,
                embed_retrieval_limits=embed_retrieval_limits,
                incomparable_pairs=incomparable_pairs,
            )
        )

    if total_download > selected.allow_download_gb * GIB:
        warnings.append(t(
            "warn.download_budget", selected.lang,
            total_gb=total_download / GIB,
            limit_gb=selected.allow_download_gb,
        ))
    if 0 < profile.free_disk_bytes < total_download:
        warnings.append(t(
            "warn.download_free_disk", selected.lang,
            total_gb=total_download / GIB,
            free_gb=profile.free_disk_bytes / GIB,
        ))
    if selected.languages:
        requested = set(selected.languages)
        for service in services:
            missing = sorted(requested - set(service.languages))
            if missing:
                warnings.append(t(
                    "warn.language_coverage", selected.lang,
                    model=service.model_id, languages=", ".join(missing),
                ))
    covered = set(role_to_service)
    if selected.roles_explicit:
        uncovered = sorted(set(roles) - covered)
        if uncovered:
            warnings.append(t(
                "warn.roles_uncovered", selected.lang,
                roles=", ".join(uncovered),
            ))
    runnable = (
        bool(services)
        and not hints
        and (not selected.roles_explicit or covered >= set(roles))
    )
    return Plan(
        datetime.now(timezone.utc).isoformat(), __version__, profile, profile.tier, selected,
        services, swap_group,
        RoutingRules("rules", role_to_service, {"nmesh-auto": role_to_service.get("chat", "")}),
        list(dict.fromkeys(warnings)), list(dict.fromkeys(hints)),
        total_download, runnable, list(dict.fromkeys(missing_backends)),
    )


def _string_list(value: object) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) for item in value
    ):
        raise TypeError("expected a list of strings")
    return list(value)


def _string_value(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value


def _bool_value(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a boolean")
    return value


def _int_value(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    return value


def _finite_float(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise TypeError(f"{name} must be a finite number")
    return float(value)


def _memory_float_field(
    values: dict[str, object], name: str, default: float | None = None
) -> float:
    if name not in values:
        if default is not None:
            return default
        raise TypeError(f"Missing memory {name}")
    value = _finite_float(values[name], f"memory {name}")
    if value < 0:
        raise ValueError(f"Invalid memory {name}")
    return value


def _string_dict(value: object, name: str) -> dict[str, str]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be an object")
    result: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not isinstance(item, str):
            raise TypeError(f"{name} must map strings to strings")
        result[key] = item
    return result


def _plan_from_dict(data: dict[str, object]) -> Plan:
    pd = data["profile"]
    if not isinstance(pd, dict):
        raise TypeError("Invalid profile")
    profile = profile_from_dict(pd)
    profile_warnings = pd.get("warnings", [])
    profile_params = pd.get("warning_params", [])
    warnings = _string_list(profile_warnings)
    if not isinstance(profile_params, list):
        raise TypeError("Invalid profile warning params")
    params: list[dict[str, str]] = []
    for item in profile_params:
        params.append(_string_dict(item, "profile warning params"))
    profile = replace(profile, warnings=warnings, warning_params=params)

    pol = data["policy"]
    if not isinstance(pol, dict):
        raise TypeError("Invalid policy")
    max_context = pol["max_context"]
    parallel_slots = pol.get("parallel_slots")
    policy = Policy(
        _string_list(pol["roles"]),
        _finite_float(pol["min_decode_tps"], "policy min_decode_tps"),
        None if max_context is None else _int_value(max_context, "policy max_context"),
        _string_value(pol["prefer"], "policy prefer"),
        _finite_float(pol["allow_download_gb"], "policy allow_download_gb"),
        _string_value(pol.get("kv_quant", "f16"), "policy kv_quant"),
        _string_value(pol.get("budget_source", "total"), "policy budget_source"),
        None if parallel_slots is None else _int_value(
            parallel_slots, "policy parallel_slots"
        ),
        _string_value(pol.get("lang", "en"), "policy lang"),
        tuple(_string_list(pol.get("languages", []))),
        tuple(_string_list(pol.get("model_ids", []))),
        _bool_value(pol.get("eval_evidence", True), "policy eval_evidence"),
        _string_value(pol.get("spec", "none"), "policy spec"),
        _string_value(pol.get("spec_draft", ""), "policy spec_draft"),
        _int_value(pol.get("spec_n_max", 3), "policy spec_n_max"),
        _bool_value(
            pol.get("ignore_spec_evidence", False),
            "policy ignore_spec_evidence",
        ),
        _bool_value(pol.get("roles_explicit", False), "policy roles_explicit"),
        _int_value(pol.get("sleep_idle_seconds", 0), "policy sleep_idle_seconds"),
        _int_value(pol.get("cache_reuse", 0), "policy cache_reuse"),
        _bool_value(pol.get("context_shift", False), "policy context_shift"),
    )
    services_raw = data["services"]
    if not isinstance(services_raw, list):
        raise TypeError("Invalid services")
    services: list[PlannedService] = []
    for item in services_raw:
        sd = item
        if not isinstance(sd, dict):
            raise TypeError("Invalid service")
        md, ld = sd["memory"], sd["launch"]
        if not isinstance(md, dict) or not isinstance(ld, dict):
            raise TypeError("Invalid nested data")
        memory_values: dict[str, object] = {}
        for key, value in md.items():
            if not isinstance(key, str):
                raise TypeError("Invalid memory field")
            memory_values[key] = value
        required_byte_fields = {
            "weight_bytes", "per_layer_bytes", "kv_bytes_per_tok",
            "kv_cache_bytes", "compute_overhead", "total_bytes",
            "vram_budget", "ram_budget", "disk_needed",
        }
        optional_byte_fields = {
            "cpu_bytes", "gpu_bytes", "moe_expert_bytes_per_layer",
            "recurrent_state_bytes",
        }
        integer_fields = {
            "n_gpu_layers", "parallel_slots", "n_cpu_moe", "moe_layers",
        }
        unknown_memory_fields = (
            set(memory_values) - required_byte_fields - optional_byte_fields
            - integer_fields
        )
        if unknown_memory_fields:
            raise TypeError("Invalid memory field")

        memory_n_gpu_layers = _int_value(
            memory_values["n_gpu_layers"], "memory n_gpu_layers"
        )
        memory_parallel_slots = _int_value(
            memory_values.get("parallel_slots", 1), "memory parallel_slots"
        )
        memory_n_cpu_moe = _int_value(
            memory_values.get("n_cpu_moe", 0), "memory n_cpu_moe"
        )
        memory_moe_layers = _int_value(
            memory_values.get("moe_layers", 0), "memory moe_layers"
        )
        if (memory_n_gpu_layers < 0 or memory_parallel_slots < 1
                or memory_n_cpu_moe < 0 or memory_moe_layers < 0):
            raise ValueError("Invalid service memory")
        memory = MemoryEstimate(
            weight_bytes=_memory_float_field(memory_values, "weight_bytes"),
            per_layer_bytes=_memory_float_field(
                memory_values, "per_layer_bytes"
            ),
            kv_bytes_per_tok=_memory_float_field(
                memory_values, "kv_bytes_per_tok"
            ),
            kv_cache_bytes=_memory_float_field(
                memory_values, "kv_cache_bytes"
            ),
            compute_overhead=_memory_float_field(
                memory_values, "compute_overhead"
            ),
            total_bytes=_memory_float_field(memory_values, "total_bytes"),
            vram_budget=_memory_float_field(memory_values, "vram_budget"),
            ram_budget=_memory_float_field(memory_values, "ram_budget"),
            disk_needed=_memory_float_field(memory_values, "disk_needed"),
            cpu_bytes=_memory_float_field(memory_values, "cpu_bytes", 0.0),
            gpu_bytes=_memory_float_field(memory_values, "gpu_bytes", 0.0),
            n_gpu_layers=memory_n_gpu_layers,
            parallel_slots=memory_parallel_slots,
            n_cpu_moe=memory_n_cpu_moe,
            moe_expert_bytes_per_layer=_memory_float_field(
                memory_values, "moe_expert_bytes_per_layer", 0.0
            ),
            moe_layers=memory_moe_layers,
            recurrent_state_bytes=_memory_float_field(
                memory_values, "recurrent_state_bytes", 0.0
            ),
        )
        service_spec = _string_value(sd.get("spec", "none"), "service spec")
        service_kv_quant = _string_value(sd.get("kv_quant", "f16"), "service kv_quant")
        if service_spec not in KINDS:
            raise ValueError("Invalid service spec")
        spec_draft = _string_value(sd.get("spec_draft", ""), "service spec_draft")
        if service_spec == "draft" and not spec_draft.strip():
            raise ValueError("spec_draft is required for draft speculation")
        if service_kv_quant not in ("f16", "q8_0"):
            raise ValueError("Invalid service kv_quant")
        argv = _string_list(ld["argv"])
        if not argv:
            raise ValueError("Invalid service launch argv")
        health_url = ld["health_url"]
        if health_url is not None:
            health_url = _string_value(health_url, "service health_url")
            if not health_url:
                raise ValueError("Invalid service health_url")
        launch = LaunchSpec(
            argv,
            _string_dict(ld["env"], "service launch env"),
            health_url,
            _bool_value(ld.get("shared_daemon", False), "service shared_daemon"),
        )
        context = _int_value(sd["context"], "service context")
        port = _int_value(sd["port"], "service port")
        gpu_indices_raw = sd["gpu_indices"]
        if not isinstance(gpu_indices_raw, list):
            raise TypeError("Invalid service gpu_indices")
        gpu_indices = [
            _int_value(value, "service gpu_indices") for value in gpu_indices_raw
        ]
        n_gpu_layers_raw = sd["n_gpu_layers"]
        n_gpu_layers = (
            None if n_gpu_layers_raw is None
            else _int_value(n_gpu_layers_raw, "service n_gpu_layers")
        )
        split_raw = sd.get("tensor_split", [])
        if not isinstance(split_raw, list):
            raise TypeError("Invalid service tensor_split")
        split = tuple(
            _int_value(value, "service tensor_split") for value in split_raw
        )
        decode_raw = sd["decode_tps"]
        decode_tps = (
            None if decode_raw is None
            else _finite_float(decode_raw, "service decode_tps")
        )
        n_cpu_moe = _int_value(sd.get("n_cpu_moe", 0), "service n_cpu_moe")
        if context <= 0:
            raise ValueError("Invalid service context")
        if not 1 <= port <= 65535:
            raise ValueError("Invalid service port")
        if any(index < 0 for index in gpu_indices):
            raise ValueError("Invalid service gpu index")
        if n_gpu_layers is not None and n_gpu_layers < 0:
            raise ValueError("Invalid service n_gpu_layers")
        if n_cpu_moe < 0:
            raise ValueError("Invalid service n_cpu_moe")
        if any(ratio <= 0 for ratio in split):
            raise ValueError("Invalid service tensor_split")
        if decode_tps is not None and decode_tps < 0:
            raise ValueError("Invalid service decode_tps")
        download_repo = sd.get("download_repo")
        if download_repo is not None:
            download_repo = _string_value(download_repo, "service download_repo")
        services.append(PlannedService(
            _string_value(sd["name"], "service name"),
            _string_list(sd["roles"]),
            _string_value(sd["model_id"], "service model_id"),
            _string_value(sd.get("model_ref", sd["model_id"]), "service model_ref"),
            download_repo,
            _string_value(sd["quant"], "service quant"),
            _string_value(sd["backend"], "service backend"),
            context, port, gpu_indices,
            n_gpu_layers, _bool_value(sd["resident"], "service resident"),
            memory,
            decode_tps,
            _bool_value(sd["estimated"], "service estimated"),
            launch,
            tuple(_string_list(sd.get("languages", ["en"]))),
            kv_quant=service_kv_quant,
            spec=service_spec,
            spec_draft=spec_draft,
            n_cpu_moe=n_cpu_moe,
            tensor_split=split,
            sleep_mode=_bool_value(sd.get("sleep_mode", False), "service sleep_mode"),
        ))
    rd = data["routing"]
    if not isinstance(rd, dict):
        raise TypeError("Invalid routing")
    routing = RoutingRules(
        _string_value(rd["mode"], "routing mode"),
        _string_dict(rd["role_to_service"], "routing role_to_service"),
        _string_dict(rd["aliases"], "routing aliases"),
    )
    total_download_value = _int_value(
        data["total_download_bytes"], "total_download_bytes"
    )
    if total_download_value < 0:
        raise ValueError("Invalid total_download_bytes")
    launch_revision = _int_value(data.get("launch_revision", 0), "launch_revision")
    if launch_revision < 0:
        raise ValueError("Invalid launch_revision")
    return Plan(
        _string_value(data["created_at"], "created_at"),
        _string_value(data["nmesh_version"], "nmesh_version"),
        profile,
        Tier(_string_value(data["tier"], "tier")),
        policy,
        services,
        _string_list(data["swap_group"]),
        routing,
        _string_list(data["warnings"]),
        _string_list(data["install_hints"]),
        total_download_value,
        _bool_value(data.get("runnable", True), "runnable"),
        _string_list(data.get("missing_backends", [])),
        launch_revision,
    )


def plan_stamp() -> tuple[float, int] | None:
    """mtime of the plan.json that ``load_plan()`` reads, or None when absent.

    Resolved per call so a NMESH_HOME set after import is honored."""
    try:
        stat = (nmesh_home() / "plan.json").stat()
        return stat.st_mtime, stat.st_mtime_ns
    except OSError:
        return None


def save_plan(plan: Plan, path: Path | None = None) -> Path:
    target = path or (nmesh_home() / "plan.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        payload = asdict(plan)
        policy_payload = payload.get("policy")
        if isinstance(policy_payload, dict):
            for key, default in (
                ("spec", "none"),
                ("spec_draft", ""),
                ("spec_n_max", 3),
                ("ignore_spec_evidence", False),
                ("roles_explicit", False),
            ):
                if policy_payload.get(key) == default:
                    policy_payload.pop(key, None)
        for service_payload in payload.get("services", []):
            if not isinstance(service_payload, dict):
                continue
            if service_payload.get("spec") == "none":
                service_payload.pop("spec", None)
            if service_payload.get("spec_draft") == "":
                service_payload.pop("spec_draft", None)
            if service_payload.get("sleep_mode") is False:
                service_payload.pop("sleep_mode", None)
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(temporary, target)
    except OSError:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise
    return target


def load_plan(path: Path | None = None) -> Plan | None:
    target = path or (nmesh_home() / "plan.json")
    payload = persist.read_json_file(target)
    if payload is None:
        return None
    if not isinstance(payload, dict):
        persist._warn(target)
        return None
    try:
        return _plan_from_dict(payload)
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
        persist._warn(target)
        return None


plan = build_plan
