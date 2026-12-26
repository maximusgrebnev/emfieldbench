# SPDX-License-Identifier: Apache-2.0
"""Bilingual (EN/RU) context help catalog for the AntFieldBench sidebar.

The right-side Context Help panel follows the FilterBench UI pattern:
a dockable sidebar with per-topic help pages, quick-jump topic chips,
and a compact keyboard-shortcut tips card. This module is pure Python
with zero Qt imports so it can be unit-tested and reused headlessly.

Adapted from the FilterBench context-help UI pattern (Apache-2.0).
"""

from __future__ import annotations

HELP: dict[str, str] = {
    "geometry": (
        "<p><b>Geometry</b> defines the wire structure the solver radiates.</p>"
        "<ul>"
        "<li>Pick a template or draw wires segment by segment.</li>"
        "<li>Coordinates are in <b>meters</b>; the origin is the phase center.</li>"
        "<li>Use <code>Ctrl+Z</code> / <code>Ctrl+Shift+Z</code> to undo or redo edits.</li>"
        "<li>Symmetry tools mirror segments about the selected plane.</li>"
        "</ul>"
        "<p>Tip: keep wire radius small relative to segment length for accuracy.</p>"
    ),
    "wire_editor": (
        "<p><b>2D/3D Editor</b> lets you place and edit wire segments.</p>"
        "<ul>"
        "<li>Click to drop points; segments connect consecutive points.</li>"
        "<li>Drag endpoints to reshape; scroll wheel zooms the canvas.</li>"
        "<li>Double-click a segment to split it at the click point.</li>"
        "<li>Toggle the 2D/3D view to edit in a projected plane.</li>"
        "</ul>"
        "<p>Press <code>Shift+F1</code> anywhere for contextual help.</p>"
    ),
    "elements": (
        "<p><b>Feeds &amp; Loads</b> attach excitations and terminations to wires.</p>"
        "<ul>"
        "<li><b>Feed</b>: voltage gap source with internal impedance.</li>"
        "<li><b>Load</b>: passive impedance terminating a wire pair.</li>"
        "<li>Set amplitude and phase per element for array feeding.</li>"
        "<li>Elements appear in the element table with live editing.</li>"
        "<li><b>Vector Phasing / Beam Alignment:</b> steer multi-source "
        "arrays by coax delay or phase from cached per-port fields — "
        "zero solver calls while dragging. <b>Apply Weights to Sources</b> "
        "converts coax delay to an equivalent phase at the design "
        "frequency only.</li>"
        "</ul>"
        "<p>A structure without at least one feed cannot be solved.</p>"
    ),
    "ground": (
        "<p><b>Ground / Soil</b> models the half-space below the antenna.</p>"
        "<ul>"
        "<li>Choose <b>perfect conductor</b> or a lossy soil model.</li>"
        "<li>Lossy soil uses relative permittivity and conductivity.</li>"
        "<li>Ground type affects low-elevation gain and take-off angle.</li>"
        "<li>Changes apply on the next solve.</li>"
        "</ul>"
        "<p>Typical soil: permittivity 5-13, conductivity 0.001-0.03 S/m.</p>"
    ),
    "transform": (
        "<p><b>3D Move / Rotate</b> repositions the whole structure.</p>"
        "<ul>"
        "<li>Enter translation in X/Y/Z and rotation about each axis.</li>"
        "<li>Angles are in <b>degrees</b>; rotation is about the origin.</li>"
        "<li>Useful for tilted dipoles or slanted links.</li>"
        "<li>Reset returns the structure to its original pose.</li>"
        "</ul>"
        "<p>Repositioning affects the pattern, not the electrical geometry.</p>"
    ),
    "solvers": (
        "<p><b>Solvers</b> — pick by geometry &amp; segment count <code>N</code>:</p>"
        "<ul>"
        "<li><b><code>[CPU] galerkin_pws</code></b> (default): "
        "multi-core <code>O(N²)+O(N³)</code> FP64 exact-kernel wire MoM. "
        "Best for <code>N ≤ 300</code> (fastest, zero GPU overhead).</li>"
        "<li><b><code>[GPU] gpu_dense</code></b> (CUDA FP64, Win/Linux) &amp; "
        "<b><code>[GPU] gpu_metal</code></b> (Apple Silicon, macOS): "
        "full-GPU 3D RWG Wilton/assembly, PWS, and 3D far-field acceleration "
        "(best for <code>N ≥ 200–300</code> and all 3D surface arrays).</li>"
        "<li><b><code>[CPU] rwg_surface</code></b>: multi-core "
        "<code>O(T²)+O(E³)</code> FP64 3D solid metallic surface RWG MoM.</li>"
        "<li><b><code>[CPU] galerkin_dense</code></b>: faster linear-basis "
        "<code>O(N²)+O(N³)</code> wire solver for quick sweeps.</li>"
        "<li><b><code>[CPU] hmat</code></b> (<code>~O(N log N)</code>) &amp; "
        "<b><code>matrix_free</code></b> (<code>O(N)</code> RAM): experimental "
        "solvers for very large wire arrays (<code>N &gt; 2000</code>).</li>"
        "<li><b><code>[CPU] nec2c</code></b>: external NEC-2 cross-check.</li>"
        "</ul>"
        "<p>Adjust CPU core count in <b>Settings ▸ CPU Parallel Threads</b>; "
        "run with <code>Ctrl+Return</code> or click <b>Open Full Docs</b> "
        "for detailed complexity &amp; benchmark guidance.</p>"
    ),
    "compare": (
        "<p><b>Compare</b> overlays results from multiple runs.</p>"
        "<ul>"
        "<li>Solve a variant, then add it to the comparison set.</li>"
        "<li>Overlays show gain, VSWR and pattern curves together.</li>"
        "<li>Legend entries can be toggled or removed.</li>"
        "<li>Export the comparison as CSV or an image.</li>"
        "</ul>"
        "<p>Great for A/B testing element lengths or feed points.</p>"
    ),
    "sweep": (
        "<p><b>Sweep, TDR &amp; Parameter Scrub</b> scan frequency or geometry.</p>"
        "<ul>"
        "<li><b>Impedance / SWR:</b> frequency sweep with reference-plane "
        "balun/coax transform and Pass/Fail limit masks.</li>"
        "<li><b>TDR Profile:</b> converts wideband <code>Γ(f)</code> to "
        "<code>Z(x)</code>/<code>ρ(x)</code> from the feed plane "
        "(<code>t = 0</code>); sub-<code>f_0</code> DC extrapolation is "
        "warned and resolution is <code>Δx = c·vf / (2·BW)</code>.</li>"
        "<li><b>Dynamic Parameter Scrub:</b> precompute a guarded 1D grid "
        "(<i>Tools ▸ Dynamic Parameter Scrub…</i> or right-click a row) and "
        "scrub with wheel/slider at zero re-solve cost.</li>"
        "<li><b>NanoVNA .s1p Live Overlay:</b> import a measured "
        "<code>.s1p</code> file and overlay it on the simulated sweep; "
        "the opt-in <b>Live VNA Watch</b> toggle re-reads the file on "
        "change and keeps the last good curve if a rewrite is malformed. "
        "Trace Math compares traces (<code>A−B</code>, XPD, "
        "<code>|Z_A−Z_B|</code>).</li>"
        "</ul>"
        "<p>Use wideband sweeps for sharp TDR localisation and odd step "
        "counts for scrub grids.</p>"
    ),
    "pattern_2d": (
        "<p><b>2D Pattern</b> shows cut-plane radiation patterns.</p>"
        "<ul>"
        "<li>Select the E-plane, H-plane or an arbitrary cut.</li>"
        "<li>Display linear (dB) or polar scale.</li>"
        "<li>Markers read out angle, gain and directivity.</li>"
        "<li>Beamwidth and front-to-back are computed automatically.</li>"
        "</ul>"
        "<p>Patterns update after every successful solve.</p>"
    ),
    "view_3d": (
        "<p><b>3D Pattern</b> renders the full radiation sphere.</p>"
        "<ul>"
        "<li>Drag to orbit, wheel to zoom, double-click to reset.</li>"
        "<li>Adjust the dB dynamic range for sidelobe visibility.</li>"
        "<li>Cut through the 3D view gives interactive slices.</li>"
        "<li>Color scale follows the selected field quantity.</li>"
        "</ul>"
        "<p>Rotate slowly to inspect sidelobe structure.</p>"
    ),
    "smith": (
        "<p><b>Smith / Match</b> analyzes input impedance and matching.</p>"
        "<ul>"
        "<li>The Smith chart shows Z across frequency or geometry.</li>"
        "<li>Read R, X, Q and VSWR directly from the chart.</li>"
        "<li>Matching tools suggest L-network components.</li>"
        "<li>Band edges are marked where VSWR crosses the limit.</li>"
        "<li><b>NanoVNA .s1p Live Overlay:</b> overlay a measured "
        "<code>.s1p</code> trace on the simulated Smith chart; the delta "
        "readout shows <code>Δf₀</code>, <code>ΔSWR_min</code> and "
        "<code>ΔZ_in</code> at the design frequency. Trace Math "
        "(<code>A−B</code>, XPD, <code>|Z_A−Z_B|</code>) compares "
        "simulated and measured traces.</li>"
        "</ul>"
        "<p>Aim for the chart center: that is a 50 ohm match.</p>"
    ),
    "presets": (
        "<p><b>Presets</b> provide 96 ready-made antenna designs.</p>"
        "<ul>"
        "<li>Grouped strictly by antenna type: Dipoles, Monopoles &amp; "
        "Verticals, Loops, Yagi-Uda &amp; Parasitic, Reflector &amp; Aperture, "
        "Microstrip &amp; Patch, Helical &amp; Spiral, Broadband &amp; "
        "Traveling-Wave, Driven Arrays, and Phased Arrays.</li>"
        "<li>Each preset carries geometry, feeds and solver settings.</li>"
        "<li>Loading a preset replaces the current structure.</li>"
        "<li>Modify freely, then save your own variants.</li>"
        "</ul>"
        "<p>Presets are the fastest way to start a realistic design.</p>"
    ),
    "arrays": (
        "<p><b>Phased Arrays</b> combine elements with controlled excitation.</p>"
        "<ul>"
        "<li>Define element spacing, count and lattice type.</li>"
        "<li>Set per-element amplitude and phase tapers.</li>"
        "<li>Beam steering follows the progressive phase shift.</li>"
        "<li>Grating-lobe warnings appear for coarse spacing.</li>"
        "</ul>"
        "<p>Keep spacing below one wavelength to avoid grating lobes.</p>"
    ),
    "surfaces_3d": (
        "<p><b>3D Surfaces</b> model conductive sheets and dielectric bodies.</p>"
        "<ul>"
        "<li>Surfaces complement wires for plates and reflectors.</li>"
        "<li>Mesh density controls surface current resolution.</li>"
        "<li>Assign PEC or dielectric properties per surface.</li>"
        "<li>Combine with wires for hybrid structures.</li>"
        "</ul>"
        "<p>Finer meshes improve accuracy but increase solve time.</p>"
    ),
    "materials": (
        "<p><b>Materials</b> set the physical properties used by the solver.</p>"
        "<ul>"
        "<li>Wire material: copper, aluminum or custom conductivity.</li>"
        "<li>Soil: permittivity and conductivity of the half-space.</li>"
        "<li>Dielectrics use relative permittivity and loss tangent.</li>"
        "<li>Defaults follow standard engineering values.</li>"
        "</ul>"
        "<p>Conductivity strongly affects loss and Q factor.</p>"
    ),
    "optimizer": (
        "<p><b>Optimizer</b> tunes design parameters automatically.</p>"
        "<ul>"
        "<li>Choose wire-endpoint parameters and bounds; the objective is SWR.</li>"
        "<li>Uses bounded Nelder-Mead optimization.</li>"
        "<li>Every evaluation is a full gated solve and is logged.</li>"
        "</ul>"
        "<p>Start with wide bounds, then tighten around the optimum.</p>"
    ),
    "layout": (
        "<p><b>Multi-Monitor Layout</b> arranges panels across screens.</p>"
        "<ul>"
        "<li>Drag any dock to a second monitor or edge.</li>"
        "<li>Save and restore workspace layouts from the View menu.</li>"
        "<li>Full screen with <code>F11</code> for presentations.</li>"
        "<li>Panels can be floated for side-by-side comparison.</li>"
        "</ul>"
        "<p>Layouts persist between sessions automatically.</p>"
    ),
    "history": (
        "<p><b>History &amp; Revisions</b> tracks in-file Git-like design snapshots.</p>"
        "<ul>"
        "<li>Commit milestones with messages and branch off experiments.</li>"
        "<li>Click any revision to inspect timestamp, metrics, and geometry diff.</li>"
        "<li>Double-click or right-click to check out an older revision.</li>"
        "<li>Pin a revision to overlay its curves directly on the live charts.</li>"
        "</ul>"
        "<p>Shortcut: <code>Ctrl+Shift+H</code> jumps straight to this tab.</p>"
    ),
    "logs": (
        "<p><b>Logs</b> record solver activity and diagnostics.</p>"
        "<ul>"
        "<li>Each solve logs segments, runtime and memory usage.</li>"
        "<li>Warnings flag thin wires or bad segmentation.</li>"
        "<li>Errors explain failed solves with suggested fixes.</li>"
        "<li>Right-click to copy or export the full log.</li>"
        "</ul>"
        "<p>Check the log first when a result looks suspicious.</p>"
    ),
}

HELP_RU: dict[str, str] = {
    "geometry": (
        "<p><b>Геометрия</b> задаёт проволочную структуру, излучаемую решателем.</p>"
        "<ul>"
        "<li>Выберите шаблон или начертите сегменты вручную.</li>"
        "<li>Координаты — в <b>метрах</b>; начало координат — центр фазы.</li>"
        "<li><code>Ctrl+Z</code> / <code>Ctrl+Shift+Z</code> — отмена и повтор правок.</li>"
        "<li>Инструменты симметрии зеркалят сегменты относительно плоскости.</li>"
        "</ul>"
        "<p>Совет: радиус провода должен быть много меньше длины сегмента.</p>"
    ),
    "wire_editor": (
        "<p><b>2D/3D редактор</b> позволяет расставлять и править сегменты провода.</p>"
        "<ul>"
        "<li>Клик ставит точку; соседние точки соединяются сегментами.</li>"
        "<li>Перетаскивайте концы для изменения формы; колесо — масштаб.</li>"
        "<li>Двойной клик по сегменту разрезает его в точке щелчка.</li>"
        "<li>Переключатель 2D/3D правит структуру в проекции плоскости.</li>"
        "</ul>"
        "<p><code>Shift+F1</code> открывает контекстную справку в любом месте.</p>"
    ),
    "elements": (
        "<p><b>Питание и нагрузки</b> привязывают возбуждения и терминаторы к проводам.</p>"
        "<ul>"
        "<li><b>Питание</b>: источник напряжения в зазоре с внутренним импедансом.</li>"
        "<li><b>Нагрузка</b>: пассивный импеданс на конце провода.</li>"
        "<li>Амплитуда и фаза каждого элемента настраиваются для решёток.</li>"
        "<li>Элементы отображаются в таблице с живым редактированием.</li>"
        "<li><b>Векторное фазирование / выравнивание луча:</b> направляйте "
        "многоисточниковые решётки задержкой кабеля или фазой по "
        "кэшированным полям портов — без повторных запусков решателя "
        "при перетаскивании. <b>Apply Weights to Sources</b> переводит "
        "задержку кабеля в эквивалентную фазу только на рабочей "
        "частоте.</li>"
        "</ul>"
        "<p>Без хотя бы одного источника питания расчёт невозможен.</p>"
    ),
    "ground": (
        "<p><b>Земля / Почва</b> описывает полупространство под антенной.</p>"
        "<ul>"
        "<li>Выберите идеальный проводник или потери в почве.</li>"
        "<li>Потери задаются относительной проницаемостью и проводимостью.</li>"
        "<li>Тип земли влияет на усиление у горизонта и угол места.</li>"
        "<li>Изменения вступают в силу со следующим расчётом.</li>"
        "</ul>"
        "<p>Типичная почва: проницаемость 5–13, проводимость 0,001–0,03 См/м.</p>"
    ),
    "transform": (
        "<p><b>3D-сдвиг/поворот</b> перемещает всю структуру в пространстве.</p>"
        "<ul>"
        "<li>Задайте смещение по X/Y/Z и повороты вокруг осей.</li>"
        "<li>Углы — в <b>градусах</b>; поворот выполняется вокруг начала координат.</li>"
        "<li>Удобно для наклонных диполей и трасс с наклоном.</li>"
        "<li>Сброс возвращает структуру в исходное положение.</li>"
        "</ul>"
        "<p>Преобразование меняет диаграмму, но не электрическую геометрию.</p>"
    ),
    "solvers": (
        "<p><b>Решатели</b> — выбор по геометрии и числу сегментов <code>N</code>:</p>"
        "<ul>"
        "<li><b><code>[CPU] galerkin_pws</code></b> (по умолчанию): "
        "многоядерный <code>O(N²)+O(N³)</code> точный FP64 проволочный MoM. "
        "Лучше всего при <code>N ≤ 300</code> (без накладных расходов GPU).</li>"
        "<li><b><code>[GPU] gpu_dense</code></b> (CUDA FP64, Win/Linux) и "
        "<b><code>[GPU] gpu_metal</code></b> (Apple Silicon, macOS): "
        "полная сборка 3D RWG (Уилтон <code>1/R</code>), PWS и 3D ДН на GPU; "
        "выгоднее при <code>N ≥ 200–300</code> и для всех 3D-решёток.</li>"
        "<li><b><code>[CPU] rwg_surface</code></b>: многоядерный "
        "<code>O(T²)+O(E³)</code> FP64 RWG MoM для сплошных 3D-поверхностей.</li>"
        "<li><b><code>[CPU] galerkin_dense</code></b>: более быстрый линейный "
        "<code>O(N²)+O(N³)</code> для прикидочных развёрток.</li>"
        "<li><b><code>[CPU] hmat</code></b> (<code>~O(N log N)</code>) и "
        "<b><code>matrix_free</code></b> (<code>O(N)</code> RAM): "
        "экспериментальные для крупных решёток (<code>N &gt; 2000</code>).</li>"
        "<li><b><code>[CPU] nec2c</code></b>: внешняя сверка NEC-2.</li>"
        "</ul>"
        "<p>Число потоков CPU задаётся в <b>Настройки ▸ Потоки CPU</b>; "
        "запуск — <code>Ctrl+Return</code>, подробнее о сложности и замерах "
        "— в полной документации.</p>"
    ),
    "compare": (
        "<p><b>Сравнение</b> накладывает результаты нескольких расчётов.</p>"
        "<ul>"
        "<li>Выполните вариант и добавьте его в набор сравнения.</li>"
        "<li>Кривые усиления, КСВ и диаграммы рисуются вместе.</li>"
        "<li>Записи легенды можно скрывать и удалять.</li>"
        "<li>Экспортируйте сравнение в CSV или изображение.</li>"
        "</ul>"
        "<p>Идеально для A/B-проверки длин элементов и точек питания.</p>"
    ),
    "sweep": (
        "<p><b>Развёртка, TDR и Скраб параметров</b> исследуют отклик "
        "по частоте и геометрии.</p>"
        "<ul>"
        "<li><b>Импеданс / КСВ:</b> частотная развёртка с плоскостью "
        "отсчёта (фидер/балун) и масками допусков.</li>"
        "<li><b>Профиль TDR:</b> преобразует широкополосную "
        "<code>Γ(f)</code> в <code>Z(x)</code>/<code>ρ(x)</code> от "
        "плоскости питания (<code>t = 0</code>); экстраполяция ниже "
        "<code>f_0</code> до DC помечается предупреждением, разрешение "
        "<code>Δx = c·vf / (2·BW)</code>.</li>"
        "<li><b>Динамический скраб:</b> предрасчёт сетки "
        "(<i>Сервис ▸ Динамический скраб…</i> или ПКМ по строке) и "
        "мгновенный просмотр колесом/ползунком без повторных запусков "
        "решателя.</li>"
        "<li><b>Живой оверлей NanoVNA .s1p:</b> импортируйте измеренный "
        "файл <code>.s1p</code> и наложите его на расчётную развёртку; "
        "опциональный переключатель <b>Live VNA Watch</b> перечитывает "
        "файл при изменении и сохраняет последнюю хорошую кривую, если "
        "перезапись оказалась некорректной. Trace Math сравнивает "
        "кривые (<code>A−B</code>, XPD, <code>|Z_A−Z_B|</code>).</li>"
        "</ul>"
        "<p>Для высокого пространственного разрешения TDR требуется "
        "широкая полоса частот.</p>"
    ),
    "pattern_2d": (
        "<p><b>2D-диаграмма</b> показывает сечения диаграммы направленности.</p>"
        "<ul>"
        "<li>Выберите сечение E-плоскости, H-плоскости или произвольное.</li>"
        "<li>Масштаб: линейный (дБ) или полярный.</li>"
        "<li>Маркеры показывают угол, усиление и направленность.</li>"
        "<li>Ширина луча и Front-to-Back считаются автоматически.</li>"
        "</ul>"
        "<p>Диаграмма обновляется после каждого успешного расчёта.</p>"
    ),
    "view_3d": (
        "<p><b>3D-вид ДН</b> визуализирует полную сферу излучения.</p>"
        "<ul>"
        "<li>Перетаскивание — вращение, колесо — масштаб, двойной клик — сброс.</li>"
        "<li>Настройте динамический диапазон дБ для боковых лепестков.</li>"
        "<li>Сечение через 3D-вид даёт интерактивные срезы.</li>"
        "<li>Цветовая шкала соответствует выбранной величине поля.</li>"
        "</ul>"
        "<p>Медленно вращайте сферу, чтобы рассмотреть боковые лепестки.</p>"
    ),
    "smith": (
        "<p><b>Смит / Согласование</b> анализирует входной импеданс и согласование.</p>"
        "<ul>"
        "<li>Диаграмма Смита показывает Z по частоте или геометрии.</li>"
        "<li>R, X, Q и КСВ снимаются прямо с диаграммы.</li>"
        "<li>Инструменты согласования предлагают элементы L-контура.</li>"
        "<li>Границы полосы отмечаются пересечением порога КСВ.</li>"
        "<li><b>Живой оверлей NanoVNA .s1p:</b> наложите измеренную "
        "кривую <code>.s1p</code> на расчётную диаграмму Смита; панель "
        "отклонений показывает <code>Δf₀</code>, <code>ΔSWR_min</code> "
        "и <code>ΔZ_in</code> на рабочей частоте. Trace Math "
        "(<code>A−B</code>, XPD, <code>|Z_A−Z_B|</code>) сравнивает "
        "расчётные и измеренные кривые.</li>"
        "</ul>"
        "<p>Цель — центр диаграммы: это согласование на 50 Ом.</p>"
    ),
    "presets": (
        "<p><b>Пресеты</b> — 96 готовых конструкций антенн.</p>"
        "<ul>"
        "<li>Разбиты строго по инженерным типам: диполи, монополи и "
        "вертикалы, рамки, Яги-Уда и паразитные, зеркальные и апертурные, "
        "микрополосковые патчи, спиральные, широкополосные и бегущей волны, "
        "активные и фазированные решётки.</li>"
        "<li>Каждый пресет несёт геометрию, питания и настройки решателя.</li>"
        "<li>Загрузка пресета заменяет текущую структуру.</li>"
        "<li>Правьте свободно и сохраняйте свои варианты.</li>"
        "</ul>"
        "<p>Пресеты — самый быстрый старт для реалистичного проекта.</p>"
    ),
    "arrays": (
        "<p><b>ФАР / Решётки</b> объединяют элементы с управляемым возбуждением.</p>"
        "<ul>"
        "<li>Задайте шаг, число элементов и тип решётки.</li>"
        "<li>Амплитудно-фазные веса задаются для каждого элемента отдельно.</li>"
        "<li>Наведение луча обеспечивается прогрессивным сдвигом фазы.</li>"
        "<li>При крупном шаге появляются предупреждения о дифракционных лепестках.</li>"
        "</ul>"
        "<p>Держите шаг меньше длины волны, иначе возникнут дифракционные лепестки.</p>"
    ),
    "surfaces_3d": (
        "<p><b>3D-поверхности</b> моделируют проводящие листы и диэлектрики.</p>"
        "<ul>"
        "<li>Поверхности дополняют провода: пластины и отражатели.</li>"
        "<li>Плотность сетки задаёт разрешение токов на поверхности.</li>"
        "<li>Назначайте PEC или диэлектрические свойства каждой поверхности.</li>"
        "<li>Комбинируйте с проводами для гибридных структур.</li>"
        "</ul>"
        "<p>Дробная сетка точнее, но заметно замедляет расчёт.</p>"
    ),
    "materials": (
        "<p><b>Материалы</b> задают физические свойства для решателя.</p>"
        "<ul>"
        "<li>Провод: медь, алюминий или своя проводимость.</li>"
        "<li>Почва: проницаемость и проводимость полупространства.</li>"
        "<li>Диэлектрики: относительная проницаемость и тангенс потерь.</li>"
        "<li>Значения по умолчанию — стандартные инженерные.</li>"
        "</ul>"
        "<p>Проводимость сильно влияет на потери и добротность.</p>"
    ),
    "optimizer": (
        "<p><b>Оптимизатор</b> автоматически подбирает параметры конструкции.</p>"
        "<ul>"
        "<li>Выберите параметры и границы концов проводов; цель — КСВ.</li>"
        "<li>Используется ограниченный метод Нелдера–Мида.</li>"
        "<li>Каждая оценка — полный контрольный расчёт с журналированием.</li>"
        "</ul>"
        "<p>Начните с широких границ, затем сузьте их вокруг оптимума.</p>"
    ),
    "layout": (
        "<p><b>Окна / Экран</b> — раскладка панелей по мониторам.</p>"
        "<ul>"
        "<li>Перетаскивайте любую панель на второй монитор или к краю.</li>"
        "<li>Сохраняйте и восстанавливайте раскладки из меню «Вид».</li>"
        "<li><code>F11</code> — полный экран для презентаций.</li>"
        "<li>Панели можно откреплять для сравнения бок о бок.</li>"
        "</ul>"
        "<p>Раскладка автоматически сохраняется между сеансами.</p>"
    ),
    "history": (
        "<p><b>История и ревизии</b> хранит встроенные снимки проекта в стиле Git.</p>"
        "<ul>"
        "<li>Фиксируйте этапы коммитами и создавайте ветки для экспериментов.</li>"
        "<li>Выберите ревизию, чтобы увидеть время, метрики и отличия геометрии.</li>"
        "<li>Двойной клик или правая кнопка — переключение на выбранную ревизию.</li>"
        "<li>Закрепите ревизию для наложения её кривых поверх текущих графиков.</li>"
        "</ul>"
        "<p>Горячая клавиша: <code>Ctrl+Shift+H</code> сразу открывает эту вкладку.</p>"
    ),
    "logs": (
        "<p><b>Журнал</b> фиксирует ход расчётов и диагностику.</p>"
        "<ul>"
        "<li>Каждый расчёт пишет число сегментов, время и память.</li>"
        "<li>Предупреждения указывают тонкие провода и плохую разбивку.</li>"
        "<li>Ошибки объясняют сбой расчёта и предлагают исправления.</li>"
        "<li>Правый клик — копировать или экспортировать журнал.</li>"
        "</ul>"
        "<p>При подозрительном результате сначала проверяйте журнал.</p>"
    ),
}

HELP_TITLES: dict[str, str] = {
    "geometry": "Geometry",
    "wire_editor": "2D/3D Editor",
    "elements": "Feeds & Loads",
    "ground": "Ground / Soil",
    "transform": "3D Move / Rotate",
    "solvers": "Solvers",
    "compare": "Compare Runs",
    "sweep": "Parameter Sweep",
    "pattern_2d": "2D Radiation Pattern",
    "view_3d": "3D Radiation Pattern",
    "smith": "Smith Chart & Matching",
    "presets": "Antenna Presets",
    "arrays": "Phased Arrays",
    "surfaces_3d": "3D Surfaces",
    "materials": "Materials",
    "optimizer": "Optimizer",
    "layout": "Multi-Monitor Layout",
    "history": "History & Revisions",
    "logs": "Logs & Diagnostics",
}

HELP_TITLES_RU: dict[str, str] = {
    "geometry": "Геометрия",
    "wire_editor": "2D/3D редактор",
    "elements": "Питание и нагрузки",
    "ground": "Земля / Почва",
    "transform": "3D-сдвиг / поворот",
    "solvers": "Решатели",
    "compare": "Сравнение расчётов",
    "sweep": "Развёртка параметра",
    "pattern_2d": "2D-диаграмма направленности",
    "view_3d": "3D-диаграмма направленности",
    "smith": "Диаграмма Смита и согласование",
    "presets": "Пресеты антенн",
    "arrays": "Фазированные решётки",
    "surfaces_3d": "3D-поверхности",
    "materials": "Материалы",
    "optimizer": "Оптимизатор",
    "layout": "Окна и мониторы",
    "history": "История и ревизии",
    "logs": "Журнал и диагностика",
}

HELP_DOCS_TAB: dict[str, str] = {
    "geometry": "overview",
    "wire_editor": "overview",
    "elements": "physics",
    "ground": "physics",
    "transform": "overview",
    "solvers": "solvers",
    "compare": "solvers",
    "sweep": "solvers",
    "pattern_2d": "physics",
    "view_3d": "physics",
    "smith": "matching",
    "presets": "presets",
    "arrays": "physics",
    "surfaces_3d": "physics",
    "materials": "physics",
    "optimizer": "solvers",
    "layout": "cli",
    "history": "cli",
    "logs": "cli",
}

QUICK_TOPICS: tuple[tuple[str, str, str], ...] = (
    ("geometry", "Geometry", "Геометрия"),
    ("wire_editor", "2D/3D Editor", "2D/3D редакт."),
    ("elements", "Feeds & Loads", "Питание/Нагр."),
    ("ground", "Ground / Soil", "Земля / Почва"),
    ("transform", "3D Move / Rot", "3D-сдвиг/пов."),
    ("solvers", "Solvers", "Решатели"),
    ("arrays", "Phased Arrays", "ФАР / Решётки"),
    ("surfaces_3d", "3D Surfaces", "3D-поверхн."),
    ("view_3d", "3D Pattern", "3D-вид ДН"),
    ("smith", "Smith / Match", "Смит / Согл."),
    ("presets", "96 Presets", "96 пресетов"),
    ("layout", "Multi-Monitor", "Окна / Экран"),
)

TIPS_HTML_EN = (
    "<p><b>Shortcuts</b></p>"
    "<ul>"
    "<li><code>Ctrl+Return</code> — Solve</li>"
    "<li><code>F1</code> — Documentation</li>"
    "<li><code>Shift+F1</code> — Context Help</li>"
    "<li><code>F11</code> — Full Screen</li>"
    "<li><code>Ctrl+Z</code> / <code>Ctrl+Shift+Z</code> — Undo / Redo</li>"
    "<li>Wheel / Drag — Zoom</li>"
    "<li>Double-click — Reset view</li>"
    "</ul>"
)

TIPS_HTML_RU = (
    "<p><b>Горячие клавиши</b></p>"
    "<ul>"
    "<li><code>Ctrl+Return</code> — расчёт</li>"
    "<li><code>F1</code> — документация</li>"
    "<li><code>Shift+F1</code> — контекстная справка</li>"
    "<li><code>F11</code> — полный экран</li>"
    "<li><code>Ctrl+Z</code> / <code>Ctrl+Shift+Z</code> — отмена / повтор</li>"
    "<li>Колесо / перетаскивание — масштаб</li>"
    "<li>Двойной клик — сброс вида</li>"
    "</ul>"
)

# End of context_help.py


