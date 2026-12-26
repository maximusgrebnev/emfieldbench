"""OpenCode-compatible provider/model config and persistent chat threads.

Pure-stdlib, headless module: no PySide6 / PyVista / VTK / matplotlib and
no third-party HTTP dependencies.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import sys
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..settings import default_ai_workspace_dir, default_settings_path

__all__ = [
    "DEFAULT_OPENCODE_CONFIG_JSON",
    "ModelEndpoint",
    "ParsedOpenCodeConfig",
    "ChatThread",
    "ThreadStore",
    "expand_env_tokens",
    "parse_opencode_config",
    "default_opencode_config_paths",
    "resolve_ai_workspace_root",
    "resolve_mcp_command",
    "thread_artifacts_dir",
    "build_opencode_mcp_snippet",
    "build_claude_cursor_mcp_snippet",
]

_ENV_TOKEN_RE = re.compile(r"\{env:([A-Za-z_][A-Za-z0-9_]*)\}")

_DEFAULT_CONTEXT_LIMIT = 32768
_DEFAULT_MAX_OUTPUT_TOKENS = 4096

DEFAULT_OPENCODE_CONFIG_JSON: str = json.dumps(
    {
        "$schema": "https://opencode.ai/config.json",
        "model": "local/basalt-ada",
        "provider": {
            "local": {
                "name": "Local (Ollama / Basalt-Ada)",
                "options": {
                    "baseURL": "http://127.0.0.1:8080/v1",
                    "apiKey": "not-needed",
                    "headers": {},
                },
                "models": {
                    "basalt-ada": {
                        "name": "Basalt-Ada",
                        "limit": {"context": 32768, "output": 4096},
                    },
                },
            },
            "openai": {
                "name": "OpenAI",
                "options": {
                    "baseURL": "https://api.openai.com/v1",
                    "apiKey": "{env:OPENAI_API_KEY}",
                    "headers": {},
                },
                "models": {
                    "gpt-4o": {
                        "name": "GPT-4o",
                        "limit": {"context": 128000, "output": 16384},
                    },
                },
            },
        },
    },
    indent=2,
    ensure_ascii=False,
) + "\n"


def _now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _as_int(value: Any, default: int) -> int:
    try:
        if isinstance(value, bool):
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def expand_env_tokens(value: str) -> str:
    """Replace ``{env:VAR_NAME}`` tokens with ``os.environ`` values.

    Missing variables expand to the empty string, matching OpenCode's
    ``{env:...}`` syntax.
    """

    if not isinstance(value, str) or "{env:" not in value:
        return value if isinstance(value, str) else ""
    return _ENV_TOKEN_RE.sub(lambda m: os.environ.get(m.group(1), ""), value)


@dataclass(frozen=True)
class ModelEndpoint:
    """A single provider/model endpoint resolved from an OpenCode config."""

    key: str
    provider_id: str
    provider_name: str
    model_id: str
    model_name: str
    base_url: str
    api_key: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    context_limit: int = _DEFAULT_CONTEXT_LIMIT
    max_output_tokens: int = _DEFAULT_MAX_OUTPUT_TOKENS

    def __post_init__(self) -> None:
        # Normalize base_url without trailing slash (frozen: use object.__setattr__).
        object.__setattr__(self, "base_url", str(self.base_url or "").rstrip("/"))
        object.__setattr__(self, "api_key", expand_env_tokens(str(self.api_key or "")))
        if not isinstance(self.headers, dict):
            object.__setattr__(self, "headers", {})

    @property
    def display_label(self) -> str:
        return f"{self.provider_name} / {self.model_name}"


@dataclass
class ParsedOpenCodeConfig:
    """Result of parsing an OpenCode-style config; never raises."""

    default_model: str = ""
    models: list[ModelEndpoint] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def resolve_model(self, preferred_key: str = "") -> ModelEndpoint | None:
        if preferred_key:
            for model in self.models:
                if model.key == preferred_key:
                    return model
            return None
        if self.default_model:
            for model in self.models:
                if model.key == self.default_model:
                    return model
        return self.models[0] if self.models else None


def _first_str(*values: Any) -> str:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _parse_model_entry(
    provider_id: str,
    provider_name: str,
    model_id: str,
    model_data: Any,
    base_url: str,
    api_key: str,
    headers: dict[str, str],
) -> ModelEndpoint | None:
    if not model_id:
        return None
    name = model_id
    context_limit = _DEFAULT_CONTEXT_LIMIT
    max_output = _DEFAULT_MAX_OUTPUT_TOKENS
    if isinstance(model_data, dict):
        name = _first_str(model_data.get("name"), model_data.get("label"), model_id)
        limit = model_data.get("limit")
        if isinstance(limit, dict):
            context_limit = _as_int(
                limit.get("context", limit.get("input", limit.get("context_limit"))),
                _DEFAULT_CONTEXT_LIMIT,
            )
            max_output = _as_int(
                limit.get("output", limit.get("max_output", limit.get("max_tokens"))),
                _DEFAULT_MAX_OUTPUT_TOKENS,
            )
        context_limit = _as_int(
            model_data.get("context_limit", model_data.get("context")),
            context_limit,
        )
        max_output = _as_int(
            model_data.get("max_output_tokens", model_data.get("max_output")),
            max_output,
        )
    return ModelEndpoint(
        key=f"{provider_id}/{model_id}",
        provider_id=provider_id,
        provider_name=provider_name or provider_id,
        model_id=model_id,
        model_name=name,
        base_url=base_url,
        api_key=api_key,
        headers=dict(headers),
        context_limit=context_limit,
        max_output_tokens=max_output,
    )


def parse_opencode_config(raw_json: str | dict[str, Any]) -> ParsedOpenCodeConfig:
    """Parse an OpenCode config from JSON text or an already-decoded dict.

    Accepts ``provider`` or the flat ``providers`` alias, provider options
    under ``options`` or top-level ``baseURL``/``apiKey`` on the provider,
    and ``models`` as a dict or a list of model ID strings. Never crashes.
    """

    if isinstance(raw_json, str):
        try:
            raw: Any = json.loads(raw_json)
        except (json.JSONDecodeError, ValueError) as exc:
            return ParsedOpenCodeConfig(
                default_model="", models=[], raw={}, error=f"invalid JSON: {exc}"
            )
    else:
        raw = raw_json

    if not isinstance(raw, dict):
        return ParsedOpenCodeConfig(
            default_model="", models=[], raw={}, error="config must be a JSON object"
        )

    default_model = raw.get("model") if isinstance(raw.get("model"), str) else ""
    providers = raw.get("provider")
    if not isinstance(providers, dict):
        providers = raw.get("providers")
    if not isinstance(providers, dict) or not providers:
        return ParsedOpenCodeConfig(
            default_model=default_model,
            models=[],
            raw=dict(raw),
            error="missing providers: expected a non-empty 'provider' object",
        )

    models: list[ModelEndpoint] = []
    for provider_id, provider_data in providers.items():
        try:
            if not isinstance(provider_data, dict):
                continue
            options = provider_data.get("options")
            if not isinstance(options, dict):
                options = {}
            base_url = expand_env_tokens(
                _first_str(
                    options.get("baseURL"),
                    options.get("base_url"),
                    provider_data.get("baseURL"),
                    provider_data.get("base_url"),
                )
            ).rstrip("/")
            api_key = expand_env_tokens(
                _first_str(
                    options.get("apiKey"),
                    options.get("api_key"),
                    provider_data.get("apiKey"),
                    provider_data.get("api_key"),
                )
            )
            raw_headers = options.get("headers") or provider_data.get("headers") or {}
            headers: dict[str, str] = {}
            if isinstance(raw_headers, dict):
                for hk, hv in raw_headers.items():
                    if isinstance(hk, str) and hv is not None:
                        headers[hk] = str(hv)
            provider_name = _first_str(provider_data.get("name"), str(provider_id))
            raw_models = provider_data.get("models")
            if isinstance(raw_models, dict):
                for model_id, model_data in raw_models.items():
                    endpoint = _parse_model_entry(
                        str(provider_id), provider_name, str(model_id),
                        model_data, base_url, api_key, headers,
                    )
                    if endpoint is not None:
                        models.append(endpoint)
            elif isinstance(raw_models, list):
                for item in raw_models:
                    if isinstance(item, str):
                        endpoint = _parse_model_entry(
                            str(provider_id), provider_name, item,
                            None, base_url, api_key, headers,
                        )
                    elif isinstance(item, dict):
                        mid = _first_str(item.get("id"), item.get("model"), item.get("key"))
                        endpoint = _parse_model_entry(
                            str(provider_id), provider_name, mid,
                            item, base_url, api_key, headers,
                        )
                    else:
                        continue
                    if endpoint is not None:
                        models.append(endpoint)
        except Exception:  # noqa: BLE001 - parsing must never crash
            continue

    if not models:
        return ParsedOpenCodeConfig(
            default_model=default_model,
            models=[],
            raw=dict(raw),
            error="no models found in providers",
        )
    return ParsedOpenCodeConfig(
        default_model=default_model, models=models, raw=dict(raw), error=""
    )


def default_opencode_config_paths() -> list[Path]:
    """Standard OpenCode config locations, de-duplicated, in search order."""

    home = Path.home()
    candidates: list[Path] = [
        home / ".config" / "opencode" / "opencode.json",
        home / ".opencode.json",
    ]
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        candidates.append(Path(xdg) / "opencode" / "opencode.json")
    seen: set[Path] = set()
    result: list[Path] = []
    for path in candidates:
        if path not in seen:
            seen.add(path)
            result.append(path)
    return result


def resolve_mcp_command(command: str = "antfieldbench") -> list[str]:
    """Return an executable argv list for launching ``antfieldbench mcp``.

    External harnesses (OpenCode, Cursor, Claude Desktop) often spawn MCP
    servers without activating a project virtualenv. When ``command`` is not
    found on ``PATH``, resolves the sibling CLI executable inside the active
    Python environment (or falls back to ``[sys.executable, "-m", ...]``).
    """
    cmd = str(command or "antfieldbench").strip() or "antfieldbench"
    if Path(cmd).is_file():
        return [cmd, "mcp"]
    found = shutil.which(cmd)
    if found:
        return [found, "mcp"]
    exe_dir = Path(sys.executable).resolve().parent
    names = (f"{cmd}.exe", cmd) if os.name == "nt" else (cmd,)
    for name in names:
        cand = exe_dir / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return [str(cand), "mcp"]
    return [sys.executable, "-m", "antfieldbench", "mcp"]


def build_opencode_mcp_snippet(
    command: str = "antfieldbench",
    *,
    full_opencode_json: bool = False,
    resolve_command: bool = False,
) -> str:
    """Return a formatted JSON snippet for OpenCode's ``mcp`` block."""

    argv = resolve_mcp_command(command) if resolve_command else [command, "mcp"]
    payload: dict[str, Any] = {}
    if full_opencode_json:
        payload["$schema"] = "https://opencode.ai/config.json"
    payload["mcp"] = {
        "antfieldbench": {
            "type": "local",
            "command": argv,
            "enabled": True,
        }
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def build_claude_cursor_mcp_snippet(
    command: str = "antfieldbench",
    *,
    resolve_command: bool = False,
) -> str:
    """Return a formatted ``mcpServers`` snippet for Claude Desktop / Cursor."""

    argv = resolve_mcp_command(command) if resolve_command else [command, "mcp"]
    payload = {
        "mcpServers": {
            "antfieldbench": {"command": argv[0], "args": argv[1:]}
        }
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


@dataclass
class ChatThread:
    """A persistent, JSON-safe chat thread (OpenAI-compatible messages)."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    title: str = "New Chat"
    model_key: str = ""
    pinned: bool = False
    artifacts_dir: str = ""
    last_prompt_tokens: int = 0
    last_total_tokens: int = 0
    compactions: int = 0
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)
    messages: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out = {
            "id": self.id,
            "title": self.title,
            "model_key": self.model_key,
            "pinned": bool(self.pinned),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "messages": [dict(m) if isinstance(m, dict) else m for m in self.messages],
        }
        if self.artifacts_dir:
            out["artifacts_dir"] = self.artifacts_dir
        if self.last_prompt_tokens > 0:
            out["last_prompt_tokens"] = int(self.last_prompt_tokens)
        if self.last_total_tokens > 0:
            out["last_total_tokens"] = int(self.last_total_tokens)
        if self.compactions > 0:
            out["compactions"] = int(self.compactions)
        return out

    @classmethod
    def from_dict(cls, raw: Any) -> ChatThread:
        if not isinstance(raw, dict):
            return cls()
        messages = raw.get("messages")
        if not isinstance(messages, list):
            messages = []
        messages = [m for m in messages if isinstance(m, dict)]
        return cls(
            id=str(raw.get("id") or uuid.uuid4().hex[:12]),
            title=str(raw.get("title") or "New Chat"),
            model_key=str(raw.get("model_key") or ""),
            pinned=bool(raw.get("pinned", False)),
            artifacts_dir=str(raw.get("artifacts_dir") or "").strip(),
            last_prompt_tokens=max(0, _as_int(raw.get("last_prompt_tokens"), 0)),
            last_total_tokens=max(0, _as_int(raw.get("last_total_tokens"), 0)),
            compactions=max(0, _as_int(raw.get("compactions"), 0)),
            created_at=str(raw.get("created_at") or _now_iso()),
            updated_at=str(raw.get("updated_at") or _now_iso()),
            messages=messages,
        )


def _slugify_folder_name(title: str, *, max_len: int = 32) -> str:
    raw = str(title or "").strip().lower()
    out: list[str] = []
    prev_sep = False
    for ch in raw:
        if ch.isalnum():
            out.append(ch)
            prev_sep = False
        elif not prev_sep and out:
            out.append("-")
            prev_sep = True
    slug = "".join(out).strip("-")[:max_len].strip("-")
    if not slug or slug in ("new-chat", "новый-диалог"):
        return "thread"
    return slug


def resolve_ai_workspace_root(configured_dir: str | Path | None = None) -> Path:
    """Return the active AI workspace root directory (expanding ``~``)."""
    raw = str(configured_dir or "").strip()
    if raw:
        return Path(raw).expanduser()
    return default_ai_workspace_dir()


def thread_artifacts_dir(
    thread: ChatThread,
    workspace_root: str | Path | None = None,
    *,
    create: bool = False,
) -> Path:
    """Resolve the persistent per-thread artifact folder inside ``workspace_root``.

    If ``thread.artifacts_dir`` is already recorded, reuses it so saved designs
    stay together across renames; otherwise creates a deterministic
    ``<slug>_<short_id>`` subfolder under ``workspace_root``.
    """
    existing = str(getattr(thread, "artifacts_dir", "") or "").strip()
    if existing:
        dest = Path(existing).expanduser()
    else:
        root = resolve_ai_workspace_root(workspace_root)
        slug = _slugify_folder_name(thread.title)
        short_id = str(thread.id or "00000000")[:8]
        dest = root / f"{slug}_{short_id}"
    if create:
        dest.mkdir(parents=True, exist_ok=True)
    return dest


class ThreadStore:
    """File-backed store of :class:`ChatThread` JSON files."""

    def __init__(self, root_dir: str | Path | None = None) -> None:
        if root_dir is None:
            self.root_dir = default_settings_path().parent / "ai_threads"
        else:
            self.root_dir = Path(root_dir)

    def _path_for(self, thread_id: str) -> Path | None:
        if not thread_id or "/" in thread_id or "\\" in thread_id or ".." in thread_id:
            return None
        return self.root_dir / f"{thread_id}.json"

    def list_threads(self) -> list[ChatThread]:
        if not self.root_dir.is_dir():
            return []
        threads: list[ChatThread] = []
        for path in sorted(self.root_dir.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            threads.append(ChatThread.from_dict(raw))
        threads.sort(key=lambda t: t.updated_at, reverse=True)
        threads.sort(key=lambda t: not t.pinned)
        return threads

    def load_thread(self, thread_id: str) -> ChatThread | None:
        path = self._path_for(thread_id)
        if path is None or not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None
        return ChatThread.from_dict(raw)

    def save_thread(self, thread: ChatThread) -> Path:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        dest = self.root_dir / f"{thread.id}.json"
        payload = json.dumps(thread.to_dict(), indent=2, ensure_ascii=False,
                             allow_nan=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=".afb_thread_", suffix=".tmp",
                                        dir=str(self.root_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, dest)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise
        return dest

    def create_thread(self, title: str = "New Chat", model_key: str = "") -> ChatThread:
        now = _now_iso()
        thread = ChatThread(
            id=uuid.uuid4().hex[:12],
            title=title or "New Chat",
            model_key=model_key,
            created_at=now,
            updated_at=now,
            messages=[],
        )
        self.save_thread(thread)
        return thread

    def rename_thread(self, thread_id: str, new_title: str) -> ChatThread | None:
        thread = self.load_thread(thread_id)
        if thread is None:
            return None
        cleaned = str(new_title or "").strip()
        if not cleaned:
            return thread
        thread.title = cleaned[:80]
        self.save_thread(thread)
        return thread

    def set_pinned(self, thread_id: str, pinned: bool) -> ChatThread | None:
        thread = self.load_thread(thread_id)
        if thread is None:
            return None
        thread.pinned = bool(pinned)
        self.save_thread(thread)
        return thread

    def set_artifacts_dir(
        self, thread_id: str, artifacts_dir: str | Path
    ) -> ChatThread | None:
        thread = self.load_thread(thread_id)
        if thread is None:
            return None
        thread.artifacts_dir = str(artifacts_dir or "").strip()
        self.save_thread(thread)
        return thread

    def delete_thread(self, thread_id: str) -> bool:
        path = self._path_for(thread_id)
        if path is None or not path.is_file():
            return False
        try:
            path.unlink()
        except OSError:
            return False
        return True
