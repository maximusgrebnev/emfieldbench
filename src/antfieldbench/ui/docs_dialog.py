"""Integrated bilingual (EN/RU) multi-tab Documentation & Examples dialog.

Satisfies AGENTS.md §1.7: every shipped capability, physics boundary,
solver backend, matching tool, preset, and CLI command is documented in
both English and Russian inside the running desktop app, with one-click
preset loading directly into the workbench.

Layout & HTML-shell pattern adapted from FilterBench ``ui/docs_dialog.py``
(Apache-2.0).
"""
from __future__ import annotations

import html
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..presets import BUILTIN_PRESETS
from .theme import DARK_PALETTE, build_qss


def _html_shell(pal: dict[str, Any], body_html: str) -> str:
    return f"""
    <html><head><style>
      body {{
        background-color: {pal['card_bg']};
        color: {pal['text']};
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI",
                     Inter, sans-serif;
        font-size: 13px;
        line-height: 1.55;
        margin: 12px 16px;
      }}
      h2 {{
        color: {pal['accent']};
        font-size: 15.5px;
        margin-top: 14px;
        margin-bottom: 6px;
        border-bottom: 1px solid {pal['border']};
        padding-bottom: 4px;
      }}
      h3 {{
        color: {pal['text']};
        font-size: 13.5px;
        margin-top: 10px;
        margin-bottom: 4px;
      }}
      p {{ margin: 6px 0 8px 0; }}
      ul {{ margin: 4px 0 10px 18px; padding: 0; }}
      li {{ margin-bottom: 4px; }}
      code {{
        background-color: {pal.get('pill_bg', pal['panel_bg'])};
        color: {pal['text']};
        border: 1px solid {pal.get('hairline', pal['border'])};
        font-family: "SF Mono", ui-monospace, Menlo, Consolas, monospace;
        font-size: 11.5px;
        padding: 1px 5px;
        border-radius: 4px;
      }}
      pre {{
        background-color: {pal['input_bg']};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 6px;
        padding: 10px 12px;
        font-family: "SF Mono", ui-monospace, Menlo, Consolas, monospace;
        font-size: 11.5px;
        white-space: pre-wrap;
      }}
      table {{
        border-collapse: collapse;
        width: 100%;
        margin: 8px 0 12px 0;
        font-size: 12px;
      }}
      th {{
        background-color: {pal['panel_bg']};
        color: {pal['accent']};
        text-align: left;
        padding: 6px 8px;
        border: 1px solid {pal['border']};
      }}
      td {{
        padding: 6px 8px;
        border: 1px solid {pal['border']};
        vertical-align: top;
      }}
      .callout {{
        background-color: {pal['panel_bg']};
        border-left: 3px solid {pal['accent']};
        padding: 8px 12px;
        margin: 10px 0;
        border-radius: 4px;
      }}
    </style></head><body>{body_html}</body></html>
    """


_CONTENT: dict[str, dict[str, Any]] = {
    "en": {
        "win_title": f"AntFieldBench {__version__} — Documentation",
        "btn_close": "Close",
        "btn_load": "Load Preset",
        "tabs": {
            "overview": "Overview",
            "physics": "EM Physics",
            "solvers": "Solvers",
            "matching": "Matching && Opt",
            "presets": "Presets",
            "cli": "CLI && Exports",
        },
        "overview": """
        <h2>Welcome to AntFieldBench</h2>
        <p><b>AntFieldBench</b> is an open-source, verification-first
        Method-of-Moments (MoM) wire-antenna modeling workbench with a
        100% headless core and full CLI/GUI parity. Every solve, sweep,
        pattern, match, and optimization carries its own formulation and
        model-hash provenance — invalid geometry or unsupported physics
        is refused explicitly rather than silently approximated.</p>

        <h2>Workbench Layout &amp; Controls</h2>
        <ul>
          <li><b>Top Header Bar</b>: Quick <b>▶ Solve</b>
              (<code>Ctrl/Cmd+Return</code>, computes all charts at once),
              project New/Open/Save, Undo/Redo, grouped <b>Preset</b>
              selector with <b>+ / −</b> user-preset actions, live
              impedance/SWR status pill, <b>Split / Stack</b> panel
              layout switch, <b>Docs</b> (<code>F1</code>), and
              <b>Settings</b> (<code>Ctrl/Cmd+,</code>).</li>
          <li><b>Sync &amp; Heavy-Model Banner</b>: Green when solve,
              2D/3D patterns, Smith chart, and sweep match the model;
              amber when edits are pending or when a heavy model
              (&ge;180 segments, or &ge;90 segments over real ground) ran
              a fast preview first — with a 1-click button to compute the
              full sweep and fine 5&deg; 3D surface; red on guard refusal.</li>
          <li><b>Left Pane (Model &amp; Solve)</b>: Edit wire geometry with
              live real-world dimensions (<code>L [m]</code>,
              <code>Ø [mm]</code>, physical envelope), launch the
              <b>Hybrid 2D/3D Wire Editor</b>, add real-world straight,
              attached, or auto-connected <b>Stepped / Telescoping Tube</b>
              elements, auto-connect nearby endpoints, edit ground/sources/loads,
              or browse 21 built-in and user presets.</li>
          <li><b>Right Pane (Results)</b>: All charts support smooth continuous
              wheel zoom and double-click reset, and auto-compute on tab or
              mode switches for non-heavy models: 2D polar <b>Pattern</b>,
              segmented <b>3D View</b> (<code>Pattern 3D | Currents | Wires</code>
              with 3D drag axis-lock + magnetic auto-snap, Solid/Net/Triangulated/Wireframe
              meshes, colormaps, axes/dBi rings, peak callouts, antenna overlay,
              and live metrics HUD), interactive on-chart <b>Smith</b>
              (click/drag target, 1-click Resonate, Pad, Ladder, Apply Match),
              and <b>Sweep</b> R / jX / SWR plots.</li>
          <li><b>Bottom Transcript</b>: Records the exact English
              <code>antfieldbench</code> CLI equivalent of every GUI
              action so workflows remain reproducible and scriptable.</li>
        </ul>

        <h2>Keyboard Shortcuts</h2>
        <table>
          <tr><th>Shortcut</th><th>Action</th></tr>
          <tr>
            <td><code>Ctrl / Cmd + Return</code></td>
            <td>Solve at current frequency</td>
          </tr>
          <tr>
            <td><code>Ctrl / Cmd + N / O / S</code></td>
            <td>New / Open / Save project</td>
          </tr>
          <tr>
            <td><code>Ctrl / Cmd + Shift + S</code></td>
            <td>Save project as…</td>
          </tr>
          <tr>
            <td><code>Ctrl / Cmd + Z / Shift + Z</code></td>
            <td>Undo / Redo model edits</td>
          </tr>
          <tr>
            <td><code>Ctrl / Cmd + ,</code></td>
            <td>Open Settings (Themes &amp; Language)</td>
          </tr>
          <tr>
            <td><code>F1</code></td>
            <td>Open Documentation</td>
          </tr>
        </table>
        """,
        "physics": """
        <h2>Frozen Formulation: <code>AFB-EFIE-PULSE-1.0</code></h2>
        <p>AntFieldBench solves the thin-wire Electric Field Integral
        Equation (EFIE) with piecewise-constant pulse basis functions,
        point-matching collocation, and thin-wire reduced kernel
        <code>R = √(|r − r'|² + a²)</code> (with optional finite-wire
        conductivity and lumped impedance loads on segment pulses).</p>

        <h2>Junctions, Pulses &amp; Ground Models</h2>
        <ul>
          <li><b>Exact-XYZ Junctions</b>: Wire endpoints sharing exact
              coordinates (within metric tolerance) are coupled by KCL
              constraints <code>Σ I_k = 0</code>. Use <b>Edit wire… →
              Connect to nearest</b> to snap endpoints cleanly.</li>
          <li><b>Pulse Addressing</b>: Feed and load locations use
              <code>C0</code> (wire center, requires odd segment count),
              <code>B±k</code> (from p1), or <code>E±k</code> (from p2).</li>
          <li><b>Ground Formulations</b>:
              <ul>
                <li><code>free</code> — full-space Green's function.</li>
                <li><code>perfect</code> — exact PEC image theory at
                    <code>z = ground_z</code>.</li>
                <li><code>real</code> — Fresnel reflection-coefficient
                    image approximation (<code>eps_r</code>,
                    <code>sigma_s_per_m</code>). Wires at or below the
                    ground plane (and on-ground radials) are refused by
                    name because Norton/Sommerfeld surface waves are not
                    modeled.</li>
              </ul></li>
          <li><b>Fields &amp; Gain</b>: Far-field gain is evaluated from
              the exact segment radiation integral normalized to accepted
              port power <code>P_acc = ½ Re(V · I*)</code>; near-field
              <code>E</code> and <code>H</code> use the exact dual
              reflection dyads over ground.</li>
        </ul>
        """,
        "solvers": """
        <h2>Solver Backends &amp; Auto Policy</h2>
        <table>
          <tr><th>Backend</th><th>Method</th><th>Best For</th></tr>
          <tr>
            <td><code>auto</code></td>
            <td>Deterministic selector</td>
            <td>Picks <code>reference_dense</code> below size/memory limits,
                else iterative/H-matrix; logs reason verbatim.</td>
          </tr>
          <tr>
            <td><code>reference_dense</code></td>
            <td>Exact FP64 LU dense solve</td>
            <td>Gold-standard verification reference (small–medium models).</td>
          </tr>
          <tr>
            <td><code>mixed_dense</code></td>
            <td>Reduced-precision factor + FP64 IR</td>
            <td>Fast dense experiments with explicit FP64 residual refinement.</td>
          </tr>
          <tr>
            <td><code>matrix_free</code></td>
            <td>Restarted GMRES + band precond</td>
            <td>Large models without storing full dense <code>Z</code>.</td>
          </tr>
          <tr>
            <td><code>hmat</code></td>
            <td>ACA hierarchical low-rank + GMRES</td>
            <td>Large multi-element arrays with <code>O(N log N)</code> matvec.</td>
          </tr>
          <tr>
            <td><code>nec2c</code></td>
            <td>External <code>nec2c</code> adapter</td>
            <td>Independent cross-code verification when <code>nec2c</code>
                is installed.</td>
          </tr>
        </table>
        <div class="callout"><b>Honesty Contract:</b> Every solver reports
        relative residual and provenance. Non-finite results, zero port
        current, or unconverged iterative budgets raise an explicit
        refusal instead of returning garbage.</div>
        """,
        "matching": """
        <h2>Matching Tools &amp; SWR Optimizer</h2>
        <ul>
          <li><b>Match Advisor (Series Reactance)</b>: Cancels port
              reactance with a single lossless series <code>L</code> or
              <code>C</code> on the source pulse and verifies the result
              with a fresh solve. Shunt (L/π) networks are not faked
              because a wire port lacks a ground return path.</li>
          <li><b>Interactive Smith Chart (Click / Drag Scrub)</b>:
              Open <b>Plot Smith chart</b> after a sweep. Dragging inside
              the <code>|Γ| ≤ 1</code> disc previews an unverified series
              <code>r + jX</code> proposal; releasing runs a fresh solver
              verification before arming Apply. Non-passive targets
              (<code>r &lt; 0</code>) are refused.</li>
          <li><b>Series Ladder (Multiple Pulses)</b>: Solves for lossless
              series reactances at distinct pulses along the wire to shift
              both <code>Re(Zin)</code> and <code>Im(Zin)</code> via
              current-distribution coupling, verified before Apply.</li>
          <li><b>Lossy Pad</b>: Matches <code>Re(Zin) &lt; Zref</code>
              exactly to <code>Zref</code> using one series
              <code>r + jX</code> element while explicitly reporting
              radiation efficiency and dissipated fraction.</li>
          <li><b>SWR Coordinate Optimizer</b>: Bounds-constrained
              Powell/coordinate search over wire endpoints where
              <b>every evaluation is a full gated solve</b>. Exhausting
              the budget is a refusal, never a silently truncated guess.</li>
        </ul>
        """,
        "cli": """
        <h2>CLI Commands &amp; Export Formats</h2>
<pre># Validate project guards &amp; discretization
antfieldbench check model.afb.json

# Single-frequency solve (human or JSON)
antfieldbench solve model.afb.json --freq 14.05e6 --backend auto --json

# Frequency sweep &amp; CSV export
antfieldbench sweep model.afb.json --range 13.8e6 14.3e6 11 --csv sweep.csv

# Far-field pattern &amp; printable PDF report
antfieldbench farfield model.afb.json --freq 14.05e6 --csv ff.csv
antfieldbench report model.afb.json --out report.pdf --lang en

# Export Touchstone .s1p (Hz Z RI R 1) or currents/farfield CSV
antfieldbench export model.afb.json --format s1p --range 13.8e6 14.3e6 11 --out ant.s1p
antfieldbench convert model.maa model.afb.json

# Parametric builders &amp; presets
antfieldbench build dipole dipole.afb.json --freq 14.05e6
antfieldbench presets list
antfieldbench presets build yagi_3el_20m --out yagi.afb.json</pre>
        <p>All core operations run completely headlessly without
        <code>PySide6</code> or <code>pyvista</code>. See
        <code>docs/CLI_REFERENCE.md</code> and
        <code>docs/FILE_FORMATS.md</code> for complete specifications.</p>
        """,
    },
    "ru": {
        "win_title": f"AntFieldBench {__version__} — Документация",
        "btn_close": "Закрыть",
        "btn_load": "Загрузить пресет",
        "tabs": {
            "overview": "Обзор",
            "physics": "Физика ЭМ",
            "solvers": "Решатели",
            "matching": "Согласование",
            "presets": "Пресеты",
            "cli": "CLI и экспорт",
        },
        "overview": """
        <h2>Добро пожаловать в AntFieldBench</h2>
        <p><b>AntFieldBench</b> — открытая среда моделирования
        проволочных антенн методом моментов (MoM) с полностью автономным
        вычислительным ядром и полным паритетом CLI и GUI. Каждый расчёт,
        развёртка, ДН, согласование и оптимизация имеют провенанс модели и
        формулировки — некорректная геометрия или неподдерживаемая физика
        явно отклоняются без скрытых приближений.</p>

        <h2>Компоновка интерфейса</h2>
        <ul>
          <li><b>Верхняя панель</b>: быстрый запуск <b>▶ Расчёт</b>
              (<code>Ctrl/Cmd+Return</code>, пересчитывает все графики
              одним нажатием), Новый/Открыть/Сохранить, Отменить/Повторить,
              выбор <b>пресета</b> с кнопками <b>+ / −</b>, индикатор
              импеданса/КСВ, переключение компоновки <b>Рядом / Стопка</b>,
              <b>Справка</b> (<code>F1</code>) и <b>Настройки</b>
              (<code>Ctrl/Cmd+,</code>).</li>
          <li><b>Строка состояния и уведомление о тяжёлых моделях</b>:
              зелёная — все графики актуальны; жёлтая — модель изменена
              или для тяжёлой модели (&ge;180 сегментов или &ge;90 над
              реальной землёй) построено быстрое превью с кнопкой запуска
              полной развёртки и 3D 5&deg;; красная — отказ валидатора.</li>
          <li><b>Левая панель (Модель и расчёт)</b>: таблица проводов с
              реальными размерами (<code>L [м]</code>, <code>Ø [мм]</code>,
              габариты антенны), <b>Гибридный 2D/3D-редактор</b>, добавление
              прямых, присоединённых и автостыкуемых <b>ступенчатых
              элементов</b>, автостык близких концов, земля, источники/нагрузки
              и 21 встроенный + пользовательский пресет.</li>
          <li><b>Правая панель (Результаты)</b>: плавный непрерывный зум
              колесом и сброс двойным кликом на всех графиках, авторасчёт
              при переключении вкладок/режимов (для нетяжёлых моделей):
              2D <b>ДН</b>, <b>3D-вид</b> (переключатель <code>3D-ДН | Токи |
              Провода</code>, 3D-перетаскивание с блокировкой оси и магнитной
              привязкой, сетка/триангуляция, оси и кольца дБи, пики, наложение
              антенны, HUD-метрики), интерактивный <b>Смит прямо на графике</b>
              (клик/перетаскивание цели, Резонанс, Делитель, Лестница,
              Применить) и графики <b>КСВ</b>.</li>
          <li><b>Нижний журнал</b>: фиксирует точный эквивалент каждого
              действия в CLI (на английском для воспроизводимости).</li>
        </ul>

        <h2>Горячие клавиши</h2>
        <table>
          <tr><th>Клавиши</th><th>Действие</th></tr>
          <tr>
            <td><code>Ctrl / Cmd + Return</code></td>
            <td>Выполнить расчёт на текущей частоте</td>
          </tr>
          <tr>
            <td><code>Ctrl / Cmd + N / O / S</code></td>
            <td>Новый / Открыть / Сохранить проект</td>
          </tr>
          <tr>
            <td><code>Ctrl / Cmd + Shift + S</code></td>
            <td>Сохранить проект как…</td>
          </tr>
          <tr>
            <td><code>Ctrl / Cmd + Z / Shift + Z</code></td>
            <td>Отменить / Повторить правки</td>
          </tr>
          <tr>
            <td><code>Ctrl / Cmd + ,</code></td>
            <td>Открыть настройки (темы и язык)</td>
          </tr>
          <tr>
            <td><code>F1</code></td>
            <td>Открыть документацию</td>
          </tr>
        </table>
        """,
        "physics": """
        <h2>Замороженная формулировка: <code>AFB-EFIE-PULSE-1.0</code></h2>
        <p>AntFieldBench решает тонкопроволочное интегральное уравнение
        электрического поля (EFIE) с кусочно-постоянными (импульсными)
        базисными функциями, коллокацией в центрах сегментов и
        редуцированным ядром <code>R = √(|r − r'|² + a²)</code> (с учётом
        проводимости металла и сосредоточенных нагрузок в импульсах).</p>

        <h2>Узлы, импульсы и модели земли</h2>
        <ul>
          <li><b>Точные XYZ-узлы</b>: концы проводов с совпадающими
              координатами автоматически связываются условием Кирхгофа
              <code>Σ I_k = 0</code>. Используйте <b>Править провод… →
              Присоединить к ближайшему</b> для точного стыка.</li>
          <li><b>Адресация импульсов</b>: источники и нагрузки задаются
              как <code>C0</code> (центр провода, требуется нечётное
              число сегментов), <code>B±k</code> (от p1) или
              <code>E±k</code> (от p2).</li>
          <li><b>Модели земли</b>:
              <ul>
                <li><code>free</code> — свободное пространство.</li>
                <li><code>perfect</code> — идеальная проводящая земля
                    (метод зеркальных изображений на
                    <code>z = ground_z</code>).</li>
                <li><code>real</code> — приближение зеркальных отражений
                    Френеля (<code>eps_r</code>,
                    <code>sigma_s_per_m</code>). Провода на уровне земли
                    или ниже (включая противовесы на земле) явно
                    отклоняются, так как поверхностные волны Зоммерфельда
                    не моделируются.</li>
              </ul></li>
          <li><b>Поля и усиление</b>: ДН в дальней зоне нормируется на
              подводимую мощность порта
              <code>P_acc = ½ Re(V · I*)</code>; ближнее поле
              <code>E</code> и <code>H</code> использует точные
              дуальные диады отражения над землёй.</li>
        </ul>
        """,
        "solvers": """
        <h2>Решатели и политика автовыбора</h2>
        <table>
          <tr><th>Метод</th><th>Алгоритм</th><th>Назначение</th></tr>
          <tr>
            <td><code>auto</code></td>
            <td>Детерминированный выбор</td>
            <td>Выбирает <code>reference_dense</code> для малых/средних
                моделей, иначе итерационный/H-матрицу; логирует причину.</td>
          </tr>
          <tr>
            <td><code>reference_dense</code></td>
            <td>Точное плотное LU (FP64)</td>
            <td>Эталонный решатель для верификации.</td>
          </tr>
          <tr>
            <td><code>mixed_dense</code></td>
            <td>Смешанная точность + FP64 IR</td>
            <td>Ускоренное плотное решение с итерационным уточнением FP64.</td>
          </tr>
          <tr>
            <td><code>matrix_free</code></td>
            <td>GMRES с ленточным предобусл.</td>
            <td>Крупные задачи без хранения полной матрицы <code>Z</code>.</td>
          </tr>
          <tr>
            <td><code>hmat</code></td>
            <td>ACA H-матрица + GMRES</td>
            <td>Многоэлементные решётки с <code>O(N log N)</code>.</td>
          </tr>
          <tr>
            <td><code>nec2c</code></td>
            <td>Адаптер внешнего <code>nec2c</code></td>
            <td>Независимая кросс-проверка при наличии <code>nec2c</code>.</td>
          </tr>
        </table>
        <div class="callout"><b>Принцип честности:</b> каждый решатель
        возвращает относительную невязку и провенанс. Неконечные значения,
        нулевой ток порта или исчерпание бюджета итераций приводят к
        явному отказу.</div>
        """,
        "matching": """
        <h2>Инструменты согласования и оптимизатор КСВ</h2>
        <ul>
          <li><b>Согласующий адаптер (последовательная реактивность)</b>:
              компенсирует реактивную часть импеданса одним элементом
              <code>L</code> или <code>C</code> на импульсе питания с
              последующей проверочной пересимуляцией.</li>
          <li><b>Интерактивная диаграмма Смита (клик / перетаскивание)</b>:
              откройте <b>Диаграмма Смита…</b> после развёртки.
              Перетаскивание внутри круга <code>|Γ| ≤ 1</code> показывает
              предварительное предложение <code>r + jX</code>; отпускание
              запускает проверочный расчёт решателем. Непассивные цели
              (<code>r &lt; 0</code>) отклоняются.</li>
          <li><b>Лестница реактивностей</b>: подбирает набор реактивностей
              без потерь в разных импульсах провода, меняя и
              <code>Re(Zin)</code> за счёт перераспределения тока.</li>
          <li><b>Резистивный делитель (пад)</b>: точно доводит
              <code>Re(Zin) &lt; Zref</code> до <code>Zref</code>, явно
              показывая КПД и долю рассеиваемой мощности.</li>
          <li><b>Оптимизатор КСВ</b>: поиск координат концов проводов в
              заданных границах, где <b>каждая оценка — полный
              контрольный расчёт</b>. Превышение бюджета вызывает отказ.</li>
        </ul>
        """,
        "cli": """
        <h2>Команды CLI и форматы экспорта</h2>
<pre># Проверка модели и дискретизации
antfieldbench check model.afb.json

# Точечный расчёт (текст или JSON)
antfieldbench solve model.afb.json --freq 14.05e6 --backend auto --json

# Частотная развёртка и экспорт CSV
antfieldbench sweep model.afb.json --range 13.8e6 14.3e6 11 --csv sweep.csv

# ДН в дальней зоне и PDF-отчёт (EN или RU)
antfieldbench farfield model.afb.json --freq 14.05e6 --csv ff.csv
antfieldbench report model.afb.json --out report.pdf --lang ru

# Экспорт Touchstone .s1p (Hz Z RI R 1) и конвертация .maa
antfieldbench export model.afb.json --format s1p --range 13.8e6 14.3e6 11 --out ant.s1p
antfieldbench convert model.maa model.afb.json

# Параметрические билдеры и пресеты
antfieldbench build dipole dipole.afb.json --freq 14.05e6
antfieldbench presets list
antfieldbench presets build yagi_3el_20m --out yagi.afb.json</pre>
        <p>Все вычисления работают без <code>PySide6</code> и
        <code>pyvista</code>. Подробности: <code>docs/CLI_REFERENCE.md</code>
        и <code>docs/FILE_FORMATS.md</code>.</p>
        """,
    },
}


class DocsDialog(QDialog):
    """Bilingual (EN/RU) multi-tab Documentation & Interactive Presets."""

    preset_requested = Signal(str)

    def __init__(
        self,
        palette: dict[str, Any] | None = None,
        parent: QWidget | None = None,
        *,
        lang: str = "en",
    ) -> None:
        super().__init__(parent)
        self._pal = palette or DARK_PALETTE
        self._lang = lang if lang in _CONTENT else "en"
        self._browsers: dict[str, QTextBrowser] = {}
        self._preset_btns: list[QPushButton] = []

        self.resize(780, 620)
        self.setMinimumSize(640, 500)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 14, 14, 12)
        outer.setSpacing(10)

        self.tabs = QTabWidget(self)
        outer.addWidget(self.tabs, 1)

        for key in ("overview", "physics", "solvers", "matching"):
            br = QTextBrowser(self)
            br.setOpenExternalLinks(False)
            self._browsers[key] = br
            self.tabs.addTab(br, "")

        # Interactive Presets tab
        self._presets_page = self._build_presets_tab()
        self.tabs.addTab(self._presets_page, "")

        br_cli = QTextBrowser(self)
        br_cli.setOpenExternalLinks(False)
        self._browsers["cli"] = br_cli
        self.tabs.addTab(br_cli, "")

        foot = QHBoxLayout()
        foot.addStretch(1)
        self.btn_close = QPushButton("", self)
        self.btn_close.setObjectName("PrimaryButton")
        self.btn_close.clicked.connect(self.accept)
        foot.addWidget(self.btn_close)
        outer.addLayout(foot)

        self.apply_palette(self._pal)
        self.retranslate_ui(self._lang)

    def _build_presets_tab(self) -> QWidget:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        inner = QWidget(scroll)
        inner.setObjectName("SidebarInner")
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(6, 6, 10, 6)
        lay.setSpacing(10)

        by_group: dict[str, list[dict[str, Any]]] = {}
        for entry in BUILTIN_PRESETS:
            by_group.setdefault(entry["group"], []).append(entry)
        for group, items in by_group.items():
            g_lbl = QLabel(group, inner)
            g_lbl.setObjectName("SettingsSectionTitle")
            lay.addWidget(g_lbl)
            for entry in items:
                card = QFrame(inner)
                card.setObjectName("PresetCard")
                clay = QHBoxLayout(card)
                clay.setContentsMargins(12, 10, 12, 10)
                clay.setSpacing(12)

                col = QVBoxLayout()
                col.setSpacing(3)
                t_lbl = QLabel(
                    f"<b>{html.escape(entry['title'])}</b> "
                    f"<span style='opacity:0.7'>[{html.escape(entry['badge'])}]</span>",
                    card,
                )
                col.addWidget(t_lbl)
                if entry.get("summary"):
                    s_lbl = QLabel(entry["summary"], card)
                    s_lbl.setObjectName("SettingsDesc")
                    s_lbl.setWordWrap(True)
                    col.addWidget(s_lbl)
                if entry.get("cli"):
                    c_lbl = QLabel(f"$ {entry['cli']}", card)
                    c_lbl.setObjectName("MutedLabel")
                    c_lbl.setWordWrap(True)
                    col.addWidget(c_lbl)
                clay.addLayout(col, 1)

                btn = QPushButton("", card)
                btn.setObjectName("ToolButton")
                key = entry["key"]
                btn.clicked.connect(lambda _=False, k=key: self._load_preset(k))
                self._preset_btns.append(btn)
                clay.addWidget(btn, 0)
                lay.addWidget(card)

        lay.addStretch(1)
        scroll.setWidget(inner)
        return scroll

    def _load_preset(self, key: str) -> None:
        self.preset_requested.emit(key)
        self.accept()

    def apply_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self.setStyleSheet(build_qss(palette))
        self._render_html()

    def retranslate_ui(self, lang: str) -> None:
        self._lang = lang if lang in _CONTENT else "en"
        c = _CONTENT[self._lang]
        self.setWindowTitle(c["win_title"])
        self.btn_close.setText(c["btn_close"])
        tab_keys = ("overview", "physics", "solvers", "matching",
                    "presets", "cli")
        for idx, tk in enumerate(tab_keys):
            self.tabs.setTabText(idx, c["tabs"][tk])
        for btn in self._preset_btns:
            btn.setText(c["btn_load"])
        self._render_html()

    def _render_html(self) -> None:
        c = _CONTENT[self._lang]
        for key, br in self._browsers.items():
            br.setHtml(_html_shell(self._pal, c[key]))


__all__ = ["BUILTIN_PRESETS", "DocsDialog"]
