"""Load, validate, and materialize pinned SM 8.0 vLLM serving recipes."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

RECIPES_DIR = Path(__file__).resolve().parent
CATALOG_PATH = RECIPES_DIR / "catalog.yaml"
QUEUES_DIR = RECIPES_DIR / "queues"

ALLOWED_ARCH_KINDS = frozenset({"dense", "sparse_moe", "looped_moe", "quant_moe"})
ALLOWED_WAVES = frozenset({1, 2})
MOE_ARCH_KINDS = frozenset({"sparse_moe", "looped_moe", "quant_moe"})
MIN_CONTEXT_LEN = 32768
STANDARD_CONTEXT_LEN = 65536
A100_VRAM_GIB = 80.0
HIGH_VRAM_REDUCED_CTX_GIB = 60.0
HEX_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
DISALLOWED_SM80_KV_DTYPES = frozenset({"fp8", "fp8_e4m3", "fp8_e5m2"})


class RecipeValidationError(ValueError):
    """Raised when a recipe or catalog violates SM 8.0 or schema invariants."""


@dataclass(frozen=True)
class SamplingConfig:
    """Creator-recommended decoding defaults for a model profile."""

    temperature: float
    top_p: float
    top_k: int
    enable_thinking: bool
    repetition_penalty: float | None = None
    send_chat_template_kwargs: bool = True

    def to_request_params(self) -> dict[str, Any]:
        """Return OpenAI-compatible sampling fields + optional vLLM chat_template_kwargs."""
        params: dict[str, Any] = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
        }
        if self.send_chat_template_kwargs:
            params["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}
        if self.repetition_penalty is not None:
            params["repetition_penalty"] = self.repetition_penalty
        return params


@dataclass(frozen=True)
class ModelRecipe:
    """One pinned single-A100 80GiB vLLM model profile."""

    profile_id: str
    model_name: str
    lab: str
    arch_kind: str
    total_params_b: float
    effective_active_params_b: float
    hf_repository: str
    hf_revision: str
    license: str
    precision: str
    loaded_vram_gib: float
    max_model_len: int
    reduced_context: bool
    vllm_args: tuple[str, ...]
    sampling: SamplingConfig
    wave: int
    env: dict[str, str] = field(default_factory=dict)
    apc_safe_sm80: bool = True
    pilot: bool = False
    notes: str = ""
    source_path: Path | None = None


@dataclass(frozen=True)
class QueueSpec:
    """Ordered model profile queue for a node or pilot phase."""

    queue_id: str
    description: str
    node_slot: str | None
    profiles: tuple[str, ...]
    node_assignments: dict[str, tuple[str, ...]] = field(default_factory=dict)


def _flag_value(args: tuple[str, ...], flag: str) -> str | None:
    """Extract value for `--flag value` or `--flag=value` from an argv sequence."""
    prefix = f"{flag}="
    for idx, tok in enumerate(args):
        if tok == flag and idx + 1 < len(args):
            return args[idx + 1]
        if tok.startswith(prefix):
            return tok[len(prefix) :]
    return None


def _has_flag(args: tuple[str, ...], flag: str) -> bool:
    prefix = f"{flag}="
    return any(tok == flag or tok.startswith(prefix) for tok in args)


def _require_str(raw: dict[str, Any], key: str, ctx: str) -> str:
    val = raw.get(key)
    if not isinstance(val, str) or not val.strip():
        raise RecipeValidationError(f"{ctx}: missing or invalid string field '{key}'")
    return val.strip()


def _require_number(raw: dict[str, Any], key: str, ctx: str) -> float:
    val = raw.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise RecipeValidationError(f"{ctx}: missing or invalid numeric field '{key}'")
    return float(val)


def _parse_sampling(raw: Any, ctx: str) -> SamplingConfig:
    if not isinstance(raw, dict):
        raise RecipeValidationError(f"{ctx}: 'sampling' must be a mapping")
    temperature = _require_number(raw, "temperature", f"{ctx}.sampling")
    top_p = _require_number(raw, "top_p", f"{ctx}.sampling")
    top_k_raw = raw.get("top_k")
    if isinstance(top_k_raw, bool) or not isinstance(top_k_raw, int):
        raise RecipeValidationError(f"{ctx}.sampling: 'top_k' must be an integer")
    enable_thinking = raw.get("enable_thinking")
    if not isinstance(enable_thinking, bool):
        raise RecipeValidationError(f"{ctx}.sampling: 'enable_thinking' must be a boolean")
    if not (0.0 <= temperature <= 2.0):
        raise RecipeValidationError(f"{ctx}.sampling: temperature out of range [0, 2]: {temperature}")
    if not (0.0 < top_p <= 1.0):
        raise RecipeValidationError(f"{ctx}.sampling: top_p out of range (0, 1]: {top_p}")
    if top_k_raw < -1:
        raise RecipeValidationError(f"{ctx}.sampling: top_k must be >= -1: {top_k_raw}")
    rep = raw.get("repetition_penalty")
    if rep is not None and (isinstance(rep, bool) or not isinstance(rep, (int, float)) or rep <= 0):
        raise RecipeValidationError(f"{ctx}.sampling: repetition_penalty must be positive")
    send_ctk = raw.get("send_chat_template_kwargs", True)
    if not isinstance(send_ctk, bool):
        raise RecipeValidationError(f"{ctx}.sampling: send_chat_template_kwargs must be a boolean")
    return SamplingConfig(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k_raw,
        enable_thinking=enable_thinking,
        repetition_penalty=float(rep) if rep is not None else None,
        send_chat_template_kwargs=send_ctk,
    )


def validate_recipe(recipe: ModelRecipe) -> None:
    """Validate schema, context geometry, and SM 8.0 A100 kernel/cache invariants."""
    ctx = recipe.profile_id or "<unknown>"
    if recipe.arch_kind not in ALLOWED_ARCH_KINDS:
        raise RecipeValidationError(f"{ctx}: invalid arch_kind '{recipe.arch_kind}'")
    if recipe.wave not in ALLOWED_WAVES:
        raise RecipeValidationError(f"{ctx}: wave must be 1 or 2, got {recipe.wave}")
    if not HEX_SHA_RE.match(recipe.hf_revision):
        raise RecipeValidationError(f"{ctx}: hf_revision must be a pinned git SHA, got '{recipe.hf_revision}'")
    if "/" not in recipe.hf_repository:
        raise RecipeValidationError(f"{ctx}: hf_repository must be 'org/model', got '{recipe.hf_repository}'")
    if recipe.total_params_b <= 0 or recipe.effective_active_params_b <= 0:
        raise RecipeValidationError(f"{ctx}: parameter counts must be positive")
    if recipe.effective_active_params_b > recipe.total_params_b + 1e-6:
        raise RecipeValidationError(
            f"{ctx}: effective_active_params_b ({recipe.effective_active_params_b}) "
            f"exceeds total_params_b ({recipe.total_params_b})"
        )
    if not (0.0 < recipe.loaded_vram_gib < A100_VRAM_GIB):
        raise RecipeValidationError(
            f"{ctx}: loaded_vram_gib ({recipe.loaded_vram_gib}) must fit inside single {A100_VRAM_GIB} GiB A100"
        )
    if recipe.max_model_len < MIN_CONTEXT_LEN:
        raise RecipeValidationError(
            f"{ctx}: max_model_len ({recipe.max_model_len}) below minimum {MIN_CONTEXT_LEN}"
        )
    if recipe.max_model_len < STANDARD_CONTEXT_LEN and not recipe.reduced_context:
        raise RecipeValidationError(
            f"{ctx}: max_model_len={recipe.max_model_len} < {STANDARD_CONTEXT_LEN} requires reduced_context: true"
        )
    if recipe.loaded_vram_gib >= HIGH_VRAM_REDUCED_CTX_GIB:
        if recipe.max_model_len > MIN_CONTEXT_LEN or not recipe.reduced_context:
            raise RecipeValidationError(
                f"{ctx}: >= {HIGH_VRAM_REDUCED_CTX_GIB} GiB model must cap max_model_len at {MIN_CONTEXT_LEN} "
                "with reduced_context: true"
            )

    # Primary baseline invariance: prefix caching MUST be disabled in recipe defaults.
    if not _has_flag(recipe.vllm_args, "--no-enable-prefix-caching"):
        raise RecipeValidationError(f"{ctx}: primary baseline requires '--no-enable-prefix-caching' in vllm_args")
    if _has_flag(recipe.vllm_args, "--enable-prefix-caching"):
        raise RecipeValidationError(f"{ctx}: recipe baseline cannot combine '--enable-prefix-caching'")

    # SM 8.0 invariant: never use FP8 KV cache on A100.
    kv_dtype = _flag_value(recipe.vllm_args, "--kv-cache-dtype")
    if kv_dtype is not None and kv_dtype.lower() in DISALLOWED_SM80_KV_DTYPES:
        raise RecipeValidationError(f"{ctx}: SM 8.0 forbids --kv-cache-dtype {kv_dtype}; keep BF16 KV cache")

    # SM 8.0 invariant: FP8 MoEs MUST use Marlin backend and disable DeepGEMM (vllm#54318).
    is_fp8 = recipe.precision.upper().startswith("FP8")
    if is_fp8 and recipe.arch_kind in MOE_ARCH_KINDS:
        moe_backend = _flag_value(recipe.vllm_args, "--moe-backend")
        if moe_backend != "marlin":
            raise RecipeValidationError(
                f"{ctx}: SM 8.0 FP8 MoE requires '--moe-backend marlin' in vllm_args (got {moe_backend!r})"
            )
        if recipe.env.get("VLLM_USE_DEEP_GEMM") != "0":
            raise RecipeValidationError(
                f"{ctx}: SM 8.0 FP8 MoE requires env VLLM_USE_DEEP_GEMM='0'"
            )

    # Multimodal guard: zero out unsupported audio/video channels.
    mm_limit_raw = _flag_value(recipe.vllm_args, "--limit-mm-per-prompt")
    if mm_limit_raw is None:
        raise RecipeValidationError(f"{ctx}: vllm_args must specify --limit-mm-per-prompt")
    try:
        mm_limit = json.loads(mm_limit_raw)
    except json.JSONDecodeError as exc:
        raise RecipeValidationError(f"{ctx}: invalid JSON in --limit-mm-per-prompt: {mm_limit_raw}") from exc
    if not isinstance(mm_limit, dict) or mm_limit.get("audio") != 0 or mm_limit.get("video") != 0:
        raise RecipeValidationError(
            f"{ctx}: --limit-mm-per-prompt must set audio=0 and video=0 (got {mm_limit!r})"
        )
    if not isinstance(mm_limit.get("image"), int) or mm_limit["image"] < 1:
        raise RecipeValidationError(f"{ctx}: --limit-mm-per-prompt must allow image >= 1")

    # Tool-calling pairing invariant: vLLM only activates --tool-call-parser when
    # --enable-auto-tool-choice is also set (and vice versa).
    has_auto_tool = _has_flag(recipe.vllm_args, "--enable-auto-tool-choice")
    has_tool_parser_flag = _has_flag(recipe.vllm_args, "--tool-call-parser")
    tool_parser = _flag_value(recipe.vllm_args, "--tool-call-parser")
    if has_tool_parser_flag and not has_auto_tool:
        raise RecipeValidationError(
            f"{ctx}: '--tool-call-parser' requires '--enable-auto-tool-choice' in vllm_args"
        )
    if has_auto_tool and (not tool_parser or not tool_parser.strip()):
        raise RecipeValidationError(
            f"{ctx}: '--enable-auto-tool-choice' requires a non-empty '--tool-call-parser' value"
        )

    # Guard against fragile container-relative chat template paths (e.g. examples/*.jinja);
    # rely on each model's bundled HF chat_template.jinja unless verified at an absolute path.
    chat_template = _flag_value(recipe.vllm_args, "--chat-template")
    if chat_template is not None:
        stripped_ct = chat_template.strip()
        if stripped_ct.startswith("examples/") or (
            stripped_ct.endswith(".jinja") and not stripped_ct.startswith("/")
        ):
            raise RecipeValidationError(
                f"{ctx}: fragile relative --chat-template path '{chat_template}' is forbidden; "
                "use the model's bundled HF chat_template.jinja or an absolute container path"
            )

    # Validate JSON string flags cleanly if present.
    for json_flag in ("--mm-processor-kwargs", "--hf-overrides"):
        val = _flag_value(recipe.vllm_args, json_flag)
        if val is not None:
            try:
                parsed = json.loads(val)
            except json.JSONDecodeError as exc:
                raise RecipeValidationError(f"{ctx}: invalid JSON in {json_flag}: {val}") from exc
            if not isinstance(parsed, dict):
                raise RecipeValidationError(f"{ctx}: {json_flag} must be a JSON object")


def _recipe_from_dict(raw: dict[str, Any], source_path: Path | None = None) -> ModelRecipe:
    ctx = str(source_path or raw.get("profile_id", "<inline>"))
    profile_id = _require_str(raw, "profile_id", ctx)
    vllm_args_raw = raw.get("vllm_args")
    if not isinstance(vllm_args_raw, list) or not all(isinstance(x, str) for x in vllm_args_raw):
        raise RecipeValidationError(f"{profile_id}: 'vllm_args' must be a list of strings")
    env_raw = raw.get("env", {})
    if not isinstance(env_raw, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in env_raw.items()):
        raise RecipeValidationError(f"{profile_id}: 'env' must be a string-to-string mapping")
    reduced_context = raw.get("reduced_context", False)
    if not isinstance(reduced_context, bool):
        raise RecipeValidationError(f"{profile_id}: 'reduced_context' must be a boolean")
    max_model_len = raw.get("max_model_len")
    if isinstance(max_model_len, bool) or not isinstance(max_model_len, int):
        raise RecipeValidationError(f"{profile_id}: 'max_model_len' must be an integer")
    wave = raw.get("wave")
    if isinstance(wave, bool) or not isinstance(wave, int):
        raise RecipeValidationError(f"{profile_id}: 'wave' must be an integer (1 or 2)")
    apc_safe = raw.get("apc_safe_sm80", True)
    if not isinstance(apc_safe, bool):
        raise RecipeValidationError(f"{profile_id}: 'apc_safe_sm80' must be a boolean")
    pilot = raw.get("pilot", False)
    if not isinstance(pilot, bool):
        raise RecipeValidationError(f"{profile_id}: 'pilot' must be a boolean")

    recipe = ModelRecipe(
        profile_id=profile_id,
        model_name=_require_str(raw, "model_name", profile_id),
        lab=_require_str(raw, "lab", profile_id),
        arch_kind=_require_str(raw, "arch_kind", profile_id),
        total_params_b=_require_number(raw, "total_params_b", profile_id),
        effective_active_params_b=_require_number(raw, "effective_active_params_b", profile_id),
        hf_repository=_require_str(raw, "hf_repository", profile_id),
        hf_revision=_require_str(raw, "hf_revision", profile_id),
        license=_require_str(raw, "license", profile_id),
        precision=_require_str(raw, "precision", profile_id),
        loaded_vram_gib=_require_number(raw, "loaded_vram_gib", profile_id),
        max_model_len=max_model_len,
        reduced_context=reduced_context,
        vllm_args=tuple(vllm_args_raw),
        sampling=_parse_sampling(raw.get("sampling"), profile_id),
        wave=wave,
        env=dict(env_raw),
        apc_safe_sm80=apc_safe,
        pilot=pilot,
        notes=str(raw.get("notes", "")),
        source_path=source_path,
    )
    validate_recipe(recipe)
    return recipe


def load_recipe(path_or_id: str | Path) -> ModelRecipe:
    """Load and validate a single recipe by file path or profile_id."""
    candidate = Path(path_or_id)
    if not candidate.exists():
        candidate = RECIPES_DIR / f"{path_or_id}.yaml"
    if not candidate.is_file():
        raise FileNotFoundError(f"Recipe not found: {path_or_id}")
    raw = yaml.safe_load(candidate.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise RecipeValidationError(f"{candidate}: recipe YAML root must be a mapping")
    return _recipe_from_dict(raw, source_path=candidate)


def load_catalog(catalog_path: Path = CATALOG_PATH) -> dict[str, ModelRecipe]:
    """Load catalog.yaml and validate every referenced per-model recipe file."""
    raw = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("models"), list):
        raise RecipeValidationError(f"{catalog_path}: catalog must contain a 'models' list")
    base_dir = catalog_path.parent
    recipes: dict[str, ModelRecipe] = {}
    for entry in raw["models"]:
        if not isinstance(entry, dict):
            raise RecipeValidationError(f"{catalog_path}: each catalog entry must be a mapping")
        profile_id = _require_str(entry, "profile_id", str(catalog_path))
        rel_recipe = _require_str(entry, "recipe", profile_id)
        recipe_path = base_dir / rel_recipe
        recipe = load_recipe(recipe_path)
        if recipe.profile_id != profile_id:
            raise RecipeValidationError(
                f"Catalog profile_id '{profile_id}' mismatches {recipe_path} ('{recipe.profile_id}')"
            )
        if "hf_revision" in entry and entry["hf_revision"] != recipe.hf_revision:
            raise RecipeValidationError(
                f"Catalog hf_revision for '{profile_id}' mismatches {recipe_path}"
            )
        if "wave" in entry and entry["wave"] != recipe.wave:
            raise RecipeValidationError(f"Catalog wave for '{profile_id}' mismatches {recipe_path}")
        if profile_id in recipes:
            raise RecipeValidationError(f"Duplicate profile_id in catalog: '{profile_id}'")
        recipes[profile_id] = recipe
    return recipes


def load_queue(queue_name_or_path: str | Path, *, catalog: dict[str, ModelRecipe] | None = None) -> QueueSpec:
    """Load and validate an execution queue YAML against the recipe catalog."""
    candidate = Path(queue_name_or_path)
    if not candidate.exists():
        candidate = QUEUES_DIR / f"{queue_name_or_path}.yaml"
    if not candidate.is_file():
        raise FileNotFoundError(f"Queue file not found: {queue_name_or_path}")
    raw = yaml.safe_load(candidate.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise RecipeValidationError(f"{candidate}: queue YAML root must be a mapping")
    queue_id = _require_str(raw, "queue_id", str(candidate))
    description = str(raw.get("description", ""))
    node_slot = raw.get("node_slot")
    known = catalog if catalog is not None else load_catalog()

    profiles_list: list[str] = []
    node_assignments: dict[str, tuple[str, ...]] = {}

    if "nodes" in raw:
        nodes_raw = raw["nodes"]
        if not isinstance(nodes_raw, dict):
            raise RecipeValidationError(f"{candidate}: 'nodes' must be a mapping")
        for node_key, node_profiles in nodes_raw.items():
            if not isinstance(node_profiles, list) or not all(isinstance(p, str) for p in node_profiles):
                raise RecipeValidationError(f"{candidate}: nodes.{node_key} must be a list of profile_ids")
            for pid in node_profiles:
                if pid not in known:
                    raise RecipeValidationError(f"{candidate}: unknown profile_id '{pid}'")
            node_assignments[str(node_key)] = tuple(node_profiles)
            profiles_list.extend(node_profiles)
    elif "profiles" in raw:
        profs_raw = raw["profiles"]
        if not isinstance(profs_raw, list) or not all(isinstance(p, str) for p in profs_raw):
            raise RecipeValidationError(f"{candidate}: 'profiles' must be a list of profile_ids")
        for pid in profs_raw:
            if pid not in known:
                raise RecipeValidationError(f"{candidate}: unknown profile_id '{pid}'")
        profiles_list.extend(profs_raw)
    else:
        raise RecipeValidationError(f"{candidate}: queue must specify 'profiles' or 'nodes'")

    return QueueSpec(
        queue_id=queue_id,
        description=description,
        node_slot=str(node_slot) if node_slot is not None else None,
        profiles=tuple(profiles_list),
        node_assignments=node_assignments,
    )


def build_vllm_command(
    recipe: ModelRecipe,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    enable_prefix_caching: bool = False,
    vllm_bin: str = "vllm",
    extra_args: list[str] | tuple[str, ...] = (),
    base_env: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build exact `vllm serve` argv and environment variables for a recipe."""
    validate_recipe(recipe)
    if enable_prefix_caching and not recipe.apc_safe_sm80:
        raise ValueError(
            f"Recipe '{recipe.profile_id}' is marked apc_safe_sm80=False; "
            "prefix caching cannot be enabled on SM 8.0"
        )

    argv: list[str] = [
        vllm_bin,
        "serve",
        recipe.hf_repository,
        "--revision",
        recipe.hf_revision,
        "--host",
        host,
        "--port",
        str(port),
        "--served-model-name",
        recipe.profile_id,
        "--max-model-len",
        str(recipe.max_model_len),
    ]

    for arg in recipe.vllm_args:
        if enable_prefix_caching and arg == "--no-enable-prefix-caching":
            argv.append("--enable-prefix-caching")
        else:
            argv.append(arg)

    if extra_args:
        argv.extend(extra_args)

    env = dict(os.environ if base_env is None else base_env)
    env.update(recipe.env)
    return argv, env


def _cli() -> None:
    import argparse
    import shlex

    parser = argparse.ArgumentParser(description="Validate aec-open-bench recipes and print vllm serve argv.")
    parser.add_argument("--recipe", help="Profile ID or path to a recipe YAML")
    parser.add_argument("--validate-all", action="store_true", help="Validate catalog and all queue files")
    parser.add_argument("--enable-prefix-caching", action="store_true")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.validate_all:
        catalog = load_catalog()
        queues = sorted(QUEUES_DIR.glob("*.yaml"))
        for qpath in queues:
            load_queue(qpath, catalog=catalog)
        print(f"Validated {len(catalog)} recipes and {len(queues)} queues cleanly.")
        return

    if args.recipe:
        recipe = load_recipe(args.recipe)
        argv, env = build_vllm_command(
            recipe,
            port=args.port,
            enable_prefix_caching=args.enable_prefix_caching,
            base_env={},
        )
        env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(env.items()))
        cmd_str = " ".join(shlex.quote(a) for a in argv)
        print(f"{env_prefix} {cmd_str}".strip())
        return

    parser.print_help()


if __name__ == "__main__":
    _cli()
