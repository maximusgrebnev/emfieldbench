"""M9c GUI localization (EN/RU) — chrome strings only.

Decision (documented, not incidental): the action LOG stays English —
it is a technical transcript mirroring CLI output (GUI/CLI parity
means the logged commands must match what the CLI prints, in every
language). User-facing chrome (tabs, menus, labels, headers, buttons,
status bar) is fully translated.

The leak-scan gate (docs/VERIFICATION.md layer 5) enforces: key sets
equal; every RU string contains Cyrillic unless it is a whitelisted
technical token; EN strings never contain Cyrillic; and the live
offscreen workbench shows no EN leaks under RU (and no Cyrillic under
EN).
"""
from __future__ import annotations

__all__ = ["CATALOG", "LANGUAGE_NAMES", "TECHNICAL_TOKENS", "has_cyrillic"]

#: strings that are legitimately Latin in both languages (unit
#: notation, schema ids) — the leak scan's only exemption
TECHNICAL_TOKENS = frozenset({
    "id", "x1", "y1", "z1", "x2", "y2", "z2", "Zin [Ω]", "jX [Ω]",
    "|Z| [Ω]", "R [Ω]", "AntFieldBench", "—", "λ ↔ f", "k (0.3–0.5)",
    "eps_r", "dx", "dy", "dz",
})

#: by convention the language picker shows native names in BOTH
#: languages — the only chrome exemption from the live scans
LANGUAGE_NAMES = frozenset({"English", "Русский"})

CATALOG: dict[str, dict[str, str]] = {
    "en": {
        "menu_file": "&File",
        "menu_edit": "&Edit",
        "m_undo": "&Undo",
        "m_redo": "&Redo",
        "menu_tools": "&Tools",
        "m_open": "Open project…",
        "m_import_maa": "Import .maa…",
        "m_save": "Save",
        "m_save_as": "Save as…",
        "m_export_maa": "Export .maa…",
        "m_hf": "HF calculators…",
        "m_build": "Build antenna…",
        "m_match": "Match advisor…",
        "m_language": "Language",
        "tab_geometry": "Geometry",
        "tab_elements": "Elements",
        "tab_solve": "Solve / Sweep",
        "tab_pattern": "Pattern",
        "tab_view3d": "3D View",
        "tab_log": "Log",
        "tab_presets": "Presets",
        "panel_left": "MODEL & SOLVE",
        "panel_right": "RESULTS",
        "panel_log": "TRANSCRIPT (English — CLI parity)",
        "pre_note": ("built-ins REBUILD through the guarded builders; "
                     "user presets store the full validated document"),
        "pre_btn_load": "Load preset into project",
        "pre_btn_save": "Save current as preset…",
        "pre_btn_delete": "Delete user preset",
        "pre_save_title": "Save preset",
        "pre_save_label": "preset name:",
        "geometry_note": (
            "geometry (project units) — edit cells, then Apply; the "
            "document guards decide (invalid -> refusal, table reverts). "
            "Undo/Redo, add/delete wire, transform: live (M9d); "
            "modal editors: follow-on"),
        "apply_edits": "Apply edits",
        "btn_add_wire": "Add wire",
        "btn_del_wire": "Delete wire",
        "btn_undo": "Undo",
        "btn_redo": "Redo",
        "btn_transform": "Transform",
        "lbl_dx": "dx", "lbl_dy": "dy", "lbl_dz": "dz", "lbl_rz": "rz [°]",
        "hdr_id": "id", "hdr_x1": "x1", "hdr_y1": "y1", "hdr_z1": "z1",
        "hdr_x2": "x2", "hdr_y2": "y2", "hdr_z2": "z2",
        "hdr_r": "r [mm]", "hdr_seg": "seg",
        "lbl_freq": "freq [MHz]", "lbl_zref": "zref [Ω]",
        "lbl_backend": "backend", "btn_solve": "Solve",
        "grp_results": "result (fresh gated solve, own provenance)",
        "lbl_zin": "Zin [Ω]", "lbl_swr": "SWR",
        "lbl_gain_fb": "max gain / F-B", "lbl_auto": "auto policy",
        "lbl_sw_start": "start [MHz]", "lbl_sw_stop": "stop [MHz]",
        "lbl_sw_points": "points", "btn_sweep": "Sweep",
        "hdr_f": "f [MHz]", "hdr_r_ohm": "R [Ω]", "hdr_jx": "jX [Ω]",
        "hdr_absz": "|Z| [Ω]", "hdr_swr": "SWR",
        "cut_az": "azimuth cut (el = 0°)",
        "cut_el": "elevation cut (az = 0°)",
        "btn_pattern": "Compute pattern",
        "btn_pat3d": "Pattern surface @ design f",
        "btn_currents": "Currents on wires",
        "viewport_unavailable": (
            "3D viewport unavailable (pyvista/pyvistaqt not installed)"
            " — 2D Pattern tab still works"),
        "status_none": "no project",
        "hf_title": "HF calculators (closed-form, public formulas)",
        "hf_wl": "λ ↔ f",
        "hf_el": "electrical length",
        "hf_dp": "λ/2 dipole",
        "hf_lc": "LC resonance",
        "hf_qwt": "λ/4 transformer",
        "hf_coax": "coax Z0",
        "hf_len": "len [m]",
        "hf_velocity": "velocity",
        "hf_k": "k (0.3–0.5)",
        "hf_zin_ohm": "Zin [Ω]",
        "hf_zload": "Z_load [Ω]",
        "hf_l_uh": "L [µH]",
        "hf_c_pf": "C [pF]",
        "hf_d_in": "d inner [mm]",
        "hf_D_out": "D outer [mm]",
        "hf_eps_r": "eps_r",
        "hf_compute": "Compute",
        "hf_result": "result",
        "m_optimizer": "Optimize SWR…",
        "opt_title": "SWR optimizer (every evaluation = full gated solve)",
        "opt_note_params": (
            "params: wire | endpoint | axis | lo | hi (project units); "
            "budget exhausted -> refusal, never a truncated answer"),
        "opt_lbl_evals": "max evaluations",
        "opt_btn_run": "Optimize",
        "opt_btn_apply": "Apply best",
        "opt_status_none": "no result yet (nothing is applied implicitly)",
        "opt_running": "optimizing… each evaluation is a full gated solve",
        "opt_status_best": "best (fresh verification solve): SWR {swr:.4f} "
                           "after {evals} evals; params: {params}",
        "opt_status_failed": "refused: {err}",
        "opt_hdr_wire": "wire", "opt_hdr_endpoint": "endpoint",
        "opt_hdr_axis": "axis", "opt_hdr_lo": "lo", "opt_hdr_hi": "hi",
        "opt_hdr_eval": "eval", "opt_hdr_params": "params",
        "opt_hdr_zin": "Zin [Ω]",
        "btn_edit_wire": "Edit wire…",
        "we_title": "Wire {wire} — modal editor",
        "we_p1x": "x1", "we_p1y": "y1", "we_p1z": "z1",
        "we_p2x": "x2", "we_p2y": "y2", "we_p2z": "z2",
        "we_grid_step": "grid step (0 = off)",
        "we_snap": "snap to grid",
        "we_connect": "Connect to nearest",
        "we_split": "Split into N…",
        "we_split_n": "Number of sub-wires:",
        "we_apply": "Apply",
        "we_cancel": "Cancel",
        "we_committed": "committed — undoable (Edit ▸ Undo)",
        "we_err_fields": "refused: numeric fields incomplete/invalid",
        "we_err_refused": "refused: {reason} — nothing committed",
        "we_err_noother": "refused: no other wire to connect to",
        "we_err_split": "refused: split needs N >= 2",
        "we_already": "already connected (exact-XYZ junction)",
        "el_note": (
            "sources & loads reference wires by ID; pulse = C/B/E + "
            "signed offset; params = JSON; Apply runs the same guards "
            "a solve runs"),
        "el_hdr_wire": "wire", "el_hdr_pulse": "pulse",
        "el_hdr_v": "V", "el_hdr_phase": "phase [°]",
        "el_hdr_kind": "kind", "el_hdr_params": "params (JSON)",
        "el_btn_add_src": "Add source", "el_btn_del_src": "Remove source",
        "el_btn_add_load": "Add load", "el_btn_del_load": "Remove load",
        "el_btn_apply": "Apply elements",
        "smith_btn": "Plot Smith chart",
        "smith_title": "Smith chart — Zin / zref = {zref:g} Ω",
        "smith_none": "no sweep data — run a sweep first",
        "smith_foot": ("{n} points, {f0:.3f}–{f1:.3f} MHz, grid "
                       "clipped at |Γ| = 1"),
        "smith_foot_match": ("  |  match candidate X = {x:+.4g} Ω "
                             "(dashed, gold = design f)"),
        "smith_hint": ("click inside the disc to pick a target Zin "
                       "(one series r + jX element, solver-verified)"),
        "smith_btn_apply_target": "Apply target element",
        "smith_applied_target": "target element applied (undoable)",
        "smith_lbl_target": "target:",
        "smith_lbl_verified": "verified:",
        "smith_lbl_proposed": "proposed:",
        "smith_unverified": ("(live proposal — NOT verified yet; "
                             "release to verify)"),
        "build_title": "Build antenna (parametric, guard-valid)",
        "build_lbl_template": "template",
        "build_lbl_freq": "frequency [Hz]",
        "build_lbl_params": "params (JSON kwargs, e.g. {\"length_m\": 9.9})",
        "build_btn": "Build into project",
        "build_note": (
            "templates: dipole | loop | vertical | yagi | vquad | "
            "triangle | fan | gp | inverted_v | inverted_l (params = "
            "JSON kwargs); defaults use the solver-MEASURED resonance "
            "0.4745λ; gp radials are ELEVATED (on-ground radials are "
            "refused by the ground-formulation guards); refusals "
            "change nothing"),
        "build_done": "built {tpl} into the project (unsaved) — undoable",
        "match_title": "Match advisor (series reactance)",
        "match_note": (
            "one series reactive element on the source pulse; every "
            "number is a fresh solver pass. Shunt (L/pi) networks "
            "need a path to ground the wire model does not have — "
            "deferred with reason, not approximated"),
        "match_btn_run": "Analyze", "match_btn_apply": "Apply matched load",
        "m_ladder": "Series ladder (reactances)…",
        "lad_title": "Series ladder: lossless reactances at pulses",
        "lad_note": ("several series jX at DISTINCT pulses — position "
                     "coupling moves Re(Zin) too; every result is "
                     "verified by a fresh solve before Apply"),
        "lad_lbl_target": "target Zin [ohm] (e.g. 50+0j):",
        "lad_lbl_positions": "positions wire:pulse (e.g. 1:B4,1:B12):",
        "lad_lbl_evals": "solve budget (full match measures ~80):",
        "lad_btn_apply": "Apply ladder loads",
        "lad_applied": "ladder loads applied (undoable)",
        "m_pad": "Lossy pad (match to zref)…",
        "pad_title": "Lossy pad: series r+jX to zref",
        "pad_note": ("one series r+jX lands Zin exactly on zref; a "
                     "series pad can only RAISE Re — the dissipation "
                     "is reported, never hidden"),
        "pad_lbl_zref": "zref [ohm]:",
        "pad_lbl_pad": "pad:",
        "pad_lbl_eff": "efficiency:",
        "pad_lbl_loss": "pad dissipates",
        "pad_btn_apply": "Apply pad load",
        "pad_applied": "pad load applied (undoable)",
        "match_lbl_before": "before:", "match_lbl_after": "after:",
        "match_lbl_element": "element:", "match_lbl_evals": "solver passes:",
        "match_noop": "already resonant — no element",
        "match_applied": "matched load applied (undoable)",
        "pat_none": "no data",
        "pat_foot": "normalized to {gmax:.2f} dBi, floor {floor:.0f} dB",
        "pat_title": "gain dBi — {cut} @ {freq:g} MHz, max {gmax:.3f} dBi",
    },
    "ru": {
        "menu_file": "&Файл",
        "menu_edit": "&Правка",
        "m_undo": "&Отменить",
        "m_redo": "&Повторить",
        "menu_tools": "&Сервис",
        "m_open": "Открыть проект…",
        "m_import_maa": "Импорт .maa…",
        "m_save": "Сохранить",
        "m_save_as": "Сохранить как…",
        "m_export_maa": "Экспорт .maa…",
        "m_hf": "ВЧ-калькуляторы…",
        "m_build": "Построить антенну…",
        "m_match": "Согласующий адаптер…",
        "m_language": "Язык",
        "tab_geometry": "Геометрия",
        "tab_elements": "Элементы",
        "tab_solve": "Расчёт / Развёртка",
        "tab_pattern": "ДН",
        "tab_view3d": "3D-вид",
        "tab_log": "Журнал",
        "tab_presets": "Пресеты",
        "panel_left": "МОДЕЛЬ И РАСЧЁТ",
        "panel_right": "РЕЗУЛЬТАТЫ",
        "panel_log": "ЖУРНАЛ (англ. — как CLI)",
        "pre_note": ("встроенные пресеты СТРОЯТСЯ через защищённые "
                     "билдеры; пользовательские хранят полный "
                     "проверенный документ"),
        "pre_btn_load": "Загрузить пресет в проект",
        "pre_btn_save": "Сохранить текущий как пресет…",
        "pre_btn_delete": "Удалить пользовательский пресет",
        "pre_save_title": "Сохранить пресет",
        "pre_save_label": "имя пресета:",
        "geometry_note": (
            "геометрия (единицы проекта) — правьте ячейки, затем "
            "«Применить»; решение принимают валидаторы документа "
            "(ошибка -> отказ, таблица откатывается). Отмена/Повтор, "
            "добавление/удаление провода, трансформация: работают "
            "(M9d); модальные редакторы: далее"),
        "apply_edits": "Применить правки",
        "btn_add_wire": "Добавить провод",
        "btn_del_wire": "Удалить провод",
        "btn_undo": "Отменить",
        "btn_redo": "Повторить",
        "btn_transform": "Преобразовать",
        "lbl_dx": "dx", "lbl_dy": "dy", "lbl_dz": "dz", "lbl_rz": "rz [град]",
        "hdr_id": "id", "hdr_x1": "x1", "hdr_y1": "y1", "hdr_z1": "z1",
        "hdr_x2": "x2", "hdr_y2": "y2", "hdr_z2": "z2",
        "hdr_r": "r [мм]", "hdr_seg": "сег.",
        "lbl_freq": "частота [МГц]", "lbl_zref": "Zref [Ом]",
        "lbl_backend": "метод", "btn_solve": "Расчёт",
        "grp_results": "результат (свежее контрольное решение, своя "
                       "провенанс-информация)",
        "lbl_zin": "Zin [Ω]", "lbl_swr": "КСВ",
        "lbl_gain_fb": "max усиление / КНД", "lbl_auto": "авто-политика",
        "lbl_sw_start": "старт [МГц]", "lbl_sw_stop": "стоп [МГц]",
        "lbl_sw_points": "точек", "btn_sweep": "Развёртка",
        "hdr_f": "f [МГц]", "hdr_r_ohm": "R [Ω]", "hdr_jx": "jX [Ω]",
        "hdr_absz": "|Z| [Ω]", "hdr_swr": "КСВ",
        "cut_az": "срез азимут (el = 0°)",
        "cut_el": "срез место (az = 0°)",
        "btn_pattern": "Построить ДН",
        "btn_pat3d": "3D-поверхность ДН",
        "btn_currents": "Токи на проводах",
        "viewport_unavailable": (
            "3D-вид недоступен (pyvista/pyvistaqt не установлены) — "
            "вкладка «ДН» в 2D работает"),
        "status_none": "проект не открыт",
        "hf_title": "ВЧ-калькуляторы (замкнутые формы, публичные формулы)",
        "hf_wl": "λ ↔ f",
        "hf_el": "электрическая длина",
        "hf_dp": "λ/2 вибратор",
        "hf_lc": "резонанс LC",
        "hf_qwt": "λ/4 трансформатор",
        "hf_coax": "Z0 коаксиала",
        "hf_len": "длина [м]",
        "hf_velocity": "укорочение",
        "hf_k": "k (0.3–0.5)",
        "hf_zin_ohm": "Zin [Ω]",
        "hf_zload": "Z_нагр [Ω]",
        "hf_l_uh": "L [мкГн]",
        "hf_c_pf": "C [пФ]",
        "hf_d_in": "d внутр. [мм]",
        "hf_D_out": "D внешн. [мм]",
        "hf_eps_r": "eps_r",
        "hf_compute": "Расчёт",
        "hf_result": "результат",
        "m_optimizer": "Оптимизировать КСВ…",
        "opt_title": "Оптимизатор КСВ (каждая оценка = полное "
                     "контрольное решение)",
        "opt_note_params": (
            "параметры: провод | конец | ось | мин | макс (единицы "
            "проекта); бюджет исчерпан -> отказ, никогда «урезанный» "
            "ответ"),
        "opt_lbl_evals": "макс. оценок",
        "opt_btn_run": "Оптимизировать",
        "opt_btn_apply": "Применить лучший",
        "opt_status_none": "результата нет (ничего не применяется молча)",
        "opt_running": "оптимизация… каждая оценка — полное контрольное "
                       "решение",
        "opt_status_best": "лучший (свежее проверочное решение): КСВ "
                           "{swr:.4f} за {evals} оценок; параметры: {params}",
        "opt_status_failed": "отказ: {err}",
        "opt_hdr_wire": "провод", "opt_hdr_endpoint": "конец",
        "opt_hdr_axis": "ось", "opt_hdr_lo": "мин", "opt_hdr_hi": "макс",
        "opt_hdr_eval": "оценка", "opt_hdr_params": "параметры",
        "opt_hdr_zin": "Zin [Ω]",
        "btn_edit_wire": "Править провод…",
        "we_title": "Провод {wire} — модальный редактор",
        "we_p1x": "x1", "we_p1y": "y1", "we_p1z": "z1",
        "we_p2x": "x2", "we_p2y": "y2", "we_p2z": "z2",
        "we_grid_step": "шаг сетки (0 = выкл)",
        "we_snap": "привязка к сетке",
        "we_connect": "Присоединить к ближайшему",
        "we_split": "Разделить на N…",
        "we_split_n": "Число подобменов:",
        "we_apply": "Применить",
        "we_cancel": "Отмена",
        "we_committed": "применено — отменяемо (Правка ▸ Отменить)",
        "we_err_fields": "отказ: числовые поля не заполнены/некорректны",
        "we_err_refused": "отказ: {reason} — ничего не применено",
        "we_err_noother": "отказ: нет другого провода для соединения",
        "we_err_split": "отказ: нужно N >= 2",
        "we_already": "уже соединено (точное совпадение XYZ)",
        "el_note": (
            "источники и нагрузки ссылаются на провода по ID; импульс "
            "= C/B/E + знаковое смещение; параметры = JSON; «Применить» "
            "выполняет те же валидаторы, что и расчёт"),
        "el_hdr_wire": "провод", "el_hdr_pulse": "импульс",
        "el_hdr_v": "В", "el_hdr_phase": "фаза [°]",
        "el_hdr_kind": "тип", "el_hdr_params": "параметры (JSON)",
        "el_btn_add_src": "Добавить источник",
        "el_btn_del_src": "Удалить источник",
        "el_btn_add_load": "Добавить нагрузку",
        "el_btn_del_load": "Удалить нагрузку",
        "el_btn_apply": "Применить элементы",
        "smith_btn": "Диаграмма Смита…",
        "smith_title": "Диаграмма Смита — Zin / zref = {zref:g} Ом",
        "smith_none": "нет данных развёртки — выполните развёртку",
        "smith_foot": ("{n} точек, {f0:.3f}–{f1:.3f} МГц, сетка "
                       "ограничена |Γ| = 1"),
        "smith_foot_match": ("  |  кандидат X = {x:+.4g} Ом "
                             "(пунктир, золото = расчётная f)"),
        "smith_hint": ("кликните в круге, чтобы задать целевой Zin "
                       "(один последовательный элемент r + jX, "
                       "проверено решателем)"),
        "smith_btn_apply_target": "Применить элемент цели",
        "smith_applied_target": ("элемент цели применён (отменяемо)"),
        "smith_lbl_target": "цель:",
        "smith_lbl_verified": "проверено:",
        "smith_lbl_proposed": "предлагается:",
        "smith_unverified": ("(живое предложение — ЕЩЁ не проверено; "
                             "отпустите для проверки)"),
        "build_title": "Построить антенну (параметрически, валидно)",
        "build_lbl_template": "шаблон",
        "build_lbl_freq": "частота [Гц]",
        "build_lbl_params": (
            "параметры (JSON kwargs, напр. {\"length_m\": 9.9})"),
        "build_btn": "Построить в проект",
        "build_note": (
            "шаблоны: dipole | loop | vertical | yagi (нужны "
            "\"elements\": [{\"x\":м,\"length\":м}]); значения по "
            "умолчанию используют ИЗМЕРЕННЫЙ резонанс 0.4745λ; "
            "отказы ничего не меняют"),
        "build_done": "{tpl} построен в проект (не сохранён) — "
                      "отменяемо",
        "match_title": "Согласующий адаптер (последовательная "
                       "реактивность)",
        "match_note": (
            "один последовательный реактивный элемент на импульсе "
            "питания; каждое число — свежий проход решателя. "
            "Г- и П-образные схемы нуждаются в пути к земле, которого "
            "нет у проволочной модели — отложено с причиной, не "
            "аппроксимируется"),
        "match_btn_run": "Рассчитать",
        "match_btn_apply": "Применить согласованную нагрузку",
        "m_ladder": "Лестница последовательных реактивностей…",
        "lad_title": "Лестница: реактивности без потерь в импульсах",
        "lad_note": ("несколько последовательных jX в РАЗНЫХ импульсах — "
                     "связь по положению меняет и Re(Zin); результат "
                     "проверяется свежим решением до применения"),
        "lad_lbl_target": "целевой Zin [Ом] (напр. 50+0j):",
        "lad_lbl_positions": "позиции провод:импульс (напр. 1:B4,1:B12):",
        "lad_lbl_evals": "бюджет решателя (полная ~80 проходов):",
        "lad_btn_apply": "Применить элементы лестницы",
        "lad_applied": "элементы лестницы применены (отменяемо)",
        "m_pad": "Резистивный делитель (согласование к zref)…",
        "pad_title": "Резистивный делитель: последовательные r+jX к zref",
        "pad_note": ("одна последовательная r+jX приводит Zin точно к "
                     "zref; последовательный делитель только ПОВЫШАЕТ "
                     "Re — рассеяние сообщается, не скрывается"),
        "pad_lbl_zref": "zref [Ом]:",
        "pad_lbl_pad": "делитель:",
        "pad_lbl_eff": "КПД:",
        "pad_lbl_loss": "делитель рассеивает",
        "pad_btn_apply": "Применить делитель",
        "pad_applied": "делитель применён (отменяемо)",
        "match_lbl_before": "до:", "match_lbl_after": "после:",
        "match_lbl_element": "элемент:",
        "match_lbl_evals": "проходов решателя:",
        "match_noop": "уже в резонансе — элемент не нужен",
        "match_applied": "согласованная нагрузка применена (отменяемо)",
        "pat_none": "нет данных",
        "pat_foot": "нормировано к {gmax:.2f} дБи, пол {floor:.0f} дБ",
        "pat_title": "усиление дБи — {cut} @ {freq:g} МГц, max {gmax:.3f} дБи",
    },
}


def has_cyrillic(s: str) -> bool:
    return any("Ѐ" <= ch <= "ӿ" for ch in s)
