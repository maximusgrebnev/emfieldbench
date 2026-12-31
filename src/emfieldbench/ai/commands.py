"""Slash-command registry, parser, and workflow prompt expansion for AI Copilot.

Pure-stdlib headless module (zero PySide6 / PyVista / VTK / matplotlib imports).
"""

from __future__ import annotations

from dataclasses import dataclass

from .guides import (
    design_subarray,
    design_substrate_patch,
    make_cp,
    scale_band,
    sweep_bw,
    tune_match,
    verify_and_audit,
    wideband_patch,
)

__all__ = [
    "SLASH_COMMANDS",
    "SlashCommandSpec",
    "expand_workflow_command",
    "filter_slash_commands",
    "parse_slash_command",
]


@dataclass(frozen=True)
class SlashCommandSpec:
    """Metadata for one Copilot slash command."""

    name: str  # without leading '/'
    category: str  # "session" | "workflow"
    desc_en: str
    desc_ru: str
    arg_hint_en: str = ""
    arg_hint_ru: str = ""
    sends_to_llm: bool = False

    @property
    def slash_name(self) -> str:
        return f"/{self.name}"

    def description(self, ru: bool = False) -> str:
        return self.desc_ru if ru else self.desc_en

    def arg_hint(self, ru: bool = False) -> str:
        return self.arg_hint_ru if ru else self.arg_hint_en


SLASH_COMMANDS: tuple[SlashCommandSpec, ...] = (
    # ---- Session & workspace commands (OpenCode-style) ----
    SlashCommandSpec(
        name="new",
        category="session",
        desc_en="Start a new chat session",
        desc_ru="Начать новый диалог",
    ),
    SlashCommandSpec(
        name="undo",
        category="session",
        desc_en="Undo the last message exchange",
        desc_ru="Отменить последнее сообщение",
    ),
    SlashCommandSpec(
        name="compact",
        category="session",
        desc_en="Summarize the session to reduce context size",
        desc_ru="Сжать историю диалога для экономии контекста",
        arg_hint_en="[focus note]",
        arg_hint_ru="[на чём сфокусироваться]",
    ),
    SlashCommandSpec(
        name="fork",
        category="session",
        desc_en="Create a new session forked from this conversation",
        desc_ru="Ответвить новый диалог от текущего",
    ),
    SlashCommandSpec(
        name="export",
        category="session",
        desc_en="Export the full session transcript as Markdown (.md) or JSON",
        desc_ru="Экспортировать диалог в Markdown (.md) или JSON",
        arg_hint_en="[dialog.md | path.json]",
        arg_hint_ru="[dialog.md | путь.json]",
    ),
    SlashCommandSpec(
        name="cd",
        category="session",
        desc_en="Move the session artifacts folder to another directory",
        desc_ru="Изменить рабочую папку артефактов диалога",
        arg_hint_en="[folder path]",
        arg_hint_ru="[путь к папке]",
    ),
    SlashCommandSpec(
        name="open",
        category="session",
        desc_en="Attach or open a local antenna project or file",
        desc_ru="Открыть или прикрепить локальный файл/проект",
        arg_hint_en="[file path]",
        arg_hint_ru="[путь к файлу]",
    ),
    SlashCommandSpec(
        name="model",
        category="session",
        desc_en="Select a different AI model",
        desc_ru="Выбрать другую ИИ-модель",
        arg_hint_en="[model name]",
        arg_hint_ru="[имя модели]",
    ),
    SlashCommandSpec(
        name="settings",
        category="session",
        desc_en="Open AI Copilot, permissions & MCP settings",
        desc_ru="Открыть настройки ИИ, разрешений и MCP",
    ),
    SlashCommandSpec(
        name="clear",
        category="session",
        desc_en="Clear messages in the current session",
        desc_ru="Очистить сообщения текущего диалога",
    ),
    # ---- RF Antenna Workflow commands (powered by Layer 1 guides) ----
    SlashCommandSpec(
        name="tune-match",
        category="workflow",
        desc_en="Tune resonance (X_in -> 0) and match (R_in -> Zref)",
        desc_ru="Настроить резонанс (X_in -> 0) и согласование (R_in -> Zref)",
        arg_hint_en="[freq / target SWR]",
        arg_hint_ru="[частота / целевой КСВ]",
        sends_to_llm=True,
    ),
    SlashCommandSpec(
        name="sweep-bw",
        category="workflow",
        desc_en="Sweep operating band (SWR 1.5:1 / 2:1) & 3-point gain flatness",
        desc_ru="Развёртка полосы (КСВ 1.5 / 2.0) и неравномерность усиления",
        arg_hint_en="[f_start..f_stop]",
        arg_hint_ru="[f_нач..f_кон]",
        sends_to_llm=True,
    ),
    SlashCommandSpec(
        name="wideband",
        category="workflow",
        desc_en="Widen patch impedance bandwidth (height / E-shaped / stacked)",
        desc_ru="Расширить полосу патч-антенны (высота / E-patch / stacked)",
        arg_hint_en="[target BW%]",
        arg_hint_ru="[целевая полоса %]",
        sends_to_llm=True,
    ),
    SlashCommandSpec(
        name="make-cp",
        category="workflow",
        desc_en="Design or convert to circular polarization (RHCP/LHCP, AR < 3 dB)",
        desc_ru="Настроить круговую поляризацию (RHCP/LHCP, AR < 3 дБ)",
        arg_hint_en="[RHCP|LHCP]",
        arg_hint_ru="[RHCP|LHCP]",
        sends_to_llm=True,
    ),
    SlashCommandSpec(
        name="scale-band",
        category="workflow",
        desc_en="Scale and re-tune the active antenna to a new frequency band",
        desc_ru="Масштабировать и перенастроить антенну на новый диапазон",
        arg_hint_en="[target freq / band]",
        arg_hint_ru="[целевая частота / диапазон]",
        sends_to_llm=True,
    ),
    SlashCommandSpec(
        name="subarray",
        category="workflow",
        desc_en="Build a subarray and analyze mutual coupling (S21) & gain",
        desc_ru="Создать подрешётку и оценить взаимную связь (S21) и усиление",
        arg_hint_en="[template / freq]",
        arg_hint_ru="[шаблон / частота]",
        sends_to_llm=True,
    ),
    SlashCommandSpec(
        name="substrate",
        category="workflow",
        desc_en="Design a 2.5D dielectric substrate microstrip patch (Rogers / FR-4)",
        desc_ru="Спроектировать патч на диэлектрической подложке 2.5D MoM (Rogers / FR-4)",
        arg_hint_en="[material / freq]",
        arg_hint_ru="[материал / частота]",
        sends_to_llm=True,
    ),
    SlashCommandSpec(
        name="verify",
        category="workflow",
        desc_en="Run AFB-14/15 validation gates (validity audit, ~1.4x mesh convergence, limits)",
        desc_ru="Запустить проверки доверия (аудит физики, сходимость сетки ~1.4×, лимиты)",
        arg_hint_en="[factor | benchmarks]",
        arg_hint_ru="[фактор | эталоны]",
        sends_to_llm=True,
    ),
)

_COMMAND_MAP: dict[str, SlashCommandSpec] = {c.name: c for c in SLASH_COMMANDS}

_COMMAND_ALIASES: dict[str, str] = {
    "make-rhcp": "make-cp",
    "make-lhcp": "make-cp",
    "make-uplink": "scale-band",
    "array-2x2": "subarray",
    "audit": "verify",
    "trust": "verify",
    "patch-25d": "substrate",
    "connect": "settings",
    "mcp": "settings",
    "reset": "clear",
}


def filter_slash_commands(prefix: str = "") -> list[SlashCommandSpec]:
    """Return slash commands matching ``prefix`` (with or without leading ``/``)."""
    q = str(prefix or "").strip().lower().lstrip("/")
    if not q:
        return list(SLASH_COMMANDS)
    starts = [c for c in SLASH_COMMANDS if c.name.startswith(q)]
    contains = [
        c
        for c in SLASH_COMMANDS
        if c not in starts
        and (q in c.name or q in c.desc_en.lower() or q in c.desc_ru.lower())
    ]
    return starts + contains


def parse_slash_command(text: str) -> tuple[SlashCommandSpec | None, str, str]:
    """Parse ``/command [args]`` from raw input text.

    Returns ``(spec, raw_cmd_name, args_text)``. If ``text`` does not start
    with ``/``, returns ``(None, "", "")``.
    """
    stripped = str(text or "").strip()
    if not stripped.startswith("/"):
        return None, "", ""
    first_line, *_rest = stripped.splitlines()
    parts = first_line[1:].strip().split(None, 1)
    if not parts:
        return None, "", ""
    raw_name = parts[0].strip().lower()
    args = parts[1].strip() if len(parts) > 1 else ""
    if _rest:
        extra = "\n".join(_rest).strip()
        args = f"{args}\n{extra}".strip() if args else extra
    canonical = _COMMAND_ALIASES.get(raw_name, raw_name)
    return _COMMAND_MAP.get(canonical), raw_name, args


def expand_workflow_command(
    spec: SlashCommandSpec,
    args: str,
    *,
    active_project_path: str | None = None,
    active_freq_hz: float | None = None,
    raw_name: str = "",
) -> str:
    """Expand an RF workflow slash command into a structured engineering prompt."""
    proj = active_project_path or "<active_project>"
    freq = float(active_freq_hz) if active_freq_hz and active_freq_hz > 0 else 11.7e9
    extra = f"\n\nUser notes / target specs: {args.strip()}" if args.strip() else ""

    if spec.name == "tune-match":
        return tune_match(proj, target_freq_hz=freq, target_swr=1.3) + extra
    if spec.name == "sweep-bw":
        f1 = freq * 0.96
        f2 = freq * 1.04
        step = max(1e5, (f2 - f1) / 16.0)
        return sweep_bw(proj, f_start_hz=f1, f_stop_hz=f2, step_hz=step, swr_limit=1.5) + extra
    if spec.name == "wideband":
        return wideband_patch(proj, target_freq_hz=freq, target_bw_pct=7.0) + extra
    if spec.name == "make-cp":
        sense = (
            "LHCP"
            if ("lhcp" in args.lower() or raw_name == "make-lhcp")
            else "RHCP"
        )
        return make_cp(proj, sense=sense, target_ar_db=3.0) + extra
    if spec.name == "scale-band":
        f_new = 14.25e9 if raw_name == "make-uplink" else freq
        return (
            scale_band(
                proj,
                target_freq_hz=f_new,
                f_min_hz=f_new * 0.98,
                f_max_hz=f_new * 1.02,
            )
            + extra
        )
    if spec.name == "subarray":
        base = design_subarray(
            template="sotm_phased_array", freq_hz=freq, spacing_lambda=0.58
        )
        return base + extra
    if spec.name == "substrate":
        mat = "fr4" if "fr4" in args.lower() or "fr-4" in args.lower() else "rogers_rt5880"
        h_mm = 0.8 if mat == "fr4" else 1.575
        return (
            design_substrate_patch(
                freq_hz=freq, material=mat, thickness_mm=h_mm, target_swr=1.3
            )
            + extra
        )
    if spec.name == "verify":
        run_hw = "bench" in args.lower() or "эталон" in args.lower()
        return (
            verify_and_audit(
                proj, refinement_factor=1.4, run_hardware_benchmarks=run_hw
            )
            + extra
        )
    return f"/{spec.name} {args}".strip()
