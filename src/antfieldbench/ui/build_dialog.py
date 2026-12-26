"""Parametric Build Antenna wizard with typed dependent fields (zero JSON).

Replaces the legacy raw JSON kwargs dialog with adaptive native Qt controls
(spinboxes, dropdowns, checkboxes, and interactive element/arm tables) covering
all 32 validated wire/array parametric builders in :mod:`antfieldbench.model.builders`.

``AntennaBuilderWidget`` is shared by BOTH:
- ``Tools ▸ Build antenna…`` (:class:`BuildAntennaDialog`), and
- ``+`` Add Element wizard (:class:`~antfieldbench.ui.element_dialog.AddElementDialog`),
  launched from the Geometry panel and the Hybrid 2D/3D Wire Editor.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QLocale, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..model import builders
from ..model.builders import C_M_PER_S
from .controls import CleanComboBox, disable_wheel_scroll, polish_data_table


@dataclass(frozen=True)
class FieldSpec:
    """Declarative typed field descriptor for a parametric builder kwarg."""

    name: str
    # "float" | "opt_float" | "int" | "odd_int" | "choice" | "bool"
    # | "yagi_table" | "fan_table"
    kind: str
    en: str
    ru: str
    default: Any = 0.0
    lo: float = 0.0
    hi: float = 1e6
    step: float = 0.1
    decimals: int = 3
    choices: tuple[tuple[str, str, str], ...] = ()
    depends_on: tuple[str, tuple[Any, ...]] | None = None
    lam_factor: float | None = None  # when set, default = round(lam_factor * lam, 4)


@dataclass(frozen=True)
class TemplateSpec:
    """Metadata and typed parameter schema for one ``build_<key>`` template."""

    key: str
    en_name: str
    ru_name: str
    en_desc: str
    ru_desc: str
    fields: tuple[FieldSpec, ...]
    default_radius_mm: float = 1.0
    default_seg: int = 15
    default_zref_ohm: float = 50.0


_GND_CHOICES = (
    ("free", "Free space", "Свободное пространство"),
    ("perfect", "Perfect (PEC)", "Идеальная (PEC)"),
    ("real", "Real (Fresnel)", "Реальная (Френель)"),
)
_PLANE_CHOICES = (
    ("YZ", "YZ (vertical)", "YZ (вертикальная)"),
    ("XY", "XY (horizontal)", "XY (горизонтальная)"),
    ("XZ", "XZ (vertical)", "XZ (вертикальная)"),
)

TEMPLATE_SPECS: tuple[TemplateSpec, ...] = (
    # -- Dipoles & wire antennas ----------------------------------------
    TemplateSpec(
        "dipole",
        "Dipole (λ/2)", "Диполь (λ/2)",
        "Center-fed half-wave dipole in free space (0 = auto resonant 0.4745 λ).",
        "Полуволновый диполь в свободном пространстве (0 = авторезонанс 0.4745 λ).",
        (
            FieldSpec("length_m", "opt_float", "Length [m]", "Длина [м]",
                      0.0, 0.0, 5000.0, 0.1, 4),
        ),
        default_radius_mm=1.0, default_seg=21, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "inverted_v",
        "Inverted-V Dipole", "Инвертированный V",
        "Apex-fed sloping dipole with configurable included apex angle.",
        "Диполь с наклонными лучами и настраиваемым углом раскрыва.",
        (
            FieldSpec("leg_length_m", "opt_float", "Leg length [m]", "Длина луча [м]",
                      0.0, 0.0, 5000.0, 0.1, 4),
            FieldSpec("included_angle_deg", "float", "Included angle [°]", "Угол раскрыва [°]",
                      90.0, 30.0, 175.0, 5.0, 1),
        ),
        default_radius_mm=1.0, default_seg=21, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "folded_dipole",
        "Folded Dipole (300 Ω)", "Петлевой вибратор (300 Ом)",
        "Full-wave closed twin-conductor folded dipole (~300 Ω feedpoint).",
        "Замкнутый петлевой вибратор (~300 Ом входное сопротивление).",
        (
            FieldSpec("length_lambda", "float", "Length [λ]", "Длина [λ]",
                      0.46, 0.25, 1.5, 0.01, 3),
            FieldSpec("spacing_lambda", "float", "Conductor spacing [λ]", "Разнос проводников [λ]",
                      0.018, 0.005, 0.12, 0.002, 4),
        ),
        default_radius_mm=2.0, default_seg=15, default_zref_ohm=300.0,
    ),
    TemplateSpec(
        "ocfd",
        "Off-Center Fed Dipole (OCFD / Windom)", "Несимметричный диполь (OCFD / Windom)",
        "Multi-band dipole fed off-center (typically 20–33%) over ground.",
        "Многодиапазонный диполь со смещённым питанием над землёй.",
        (
            FieldSpec("length_lambda", "float", "Length [λ]", "Длина [λ]",
                      0.483, 0.3, 2.0, 0.01, 3),
            FieldSpec("feed_fraction", "float", "Feed fraction", "Точка питания (доля)",
                      0.22, 0.08, 0.48, 0.02, 3),
            FieldSpec("ground_mode", "choice", "Ground", "Земля",
                      "real", choices=_GND_CHOICES),
            FieldSpec("height_m", "float", "Height [m]", "Высота [м]",
                      10.0, 0.05, 500.0, 0.5, 3,
                      depends_on=("ground_mode", ("perfect", "real"))),
        ),
        default_radius_mm=1.0, default_seg=25, default_zref_ohm=200.0,
    ),
    TemplateSpec(
        "fan",
        "Multi-Band Fan Dipole", "Многодиапазонный Fan-диполь",
        "Parallel-fed multi-arm fan dipole sharing a matched center bridge.",
        "Многодиапазонный веерный диполь с параллельным питанием.",
        (
            FieldSpec("arms", "fan_table", "Fan arms", "Лучи (плечи)"),
        ),
        default_radius_mm=1.0, default_seg=21, default_zref_ohm=50.0,
    ),
    # -- Verticals & ground-plane ---------------------------------------
    TemplateSpec(
        "vertical",
        "λ/4 Vertical (PEC Ground)", "Четвертьволновой штырь (PEC)",
        "Base-fed quarter-wave monopole over perfect conducting ground.",
        "Четвертьволновой вертикал над идеальной проводящей землёй.",
        (
            FieldSpec("height_m", "opt_float", "Height [m]", "Высота [м]",
                      0.0, 0.0, 2000.0, 0.1, 4),
        ),
        default_radius_mm=1.0, default_seg=15, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "gp",
        "Elevated Ground Plane (GP)", "Штырь с противовесами (GP)",
        "Elevated vertical monopole with drooping/horizontal radials over real soil.",
        "Приподнятый вертикал с радиальными противовесами над реальной землёй.",
        (
            FieldSpec("n_radials", "int", "Radials", "Число противовесов",
                      4, 2, 32, 1, 0),
            FieldSpec("height_m", "opt_float", "Radiator height [m]", "Высота штыря [м]",
                      0.0, 0.0, 2000.0, 0.1, 4),
            FieldSpec("radial_length_m", "opt_float", "Radial length [m]", "Длина противовеса [м]",
                      0.0, 0.0, 2000.0, 0.1, 4),
            FieldSpec("feed_height_m", "opt_float", "Feed height [m]", "Высота точки питания [м]",
                      0.0, 0.0, 2000.0, 0.1, 4),
            FieldSpec("radial_tilt_deg", "float", "Radial droop [°]", "Наклон противовесов [°]",
                      0.0, 0.0, 60.0, 5.0, 1),
            FieldSpec("eps", "float", "Soil εr", "Почва εr",
                      10.0, 1.0, 100.0, 1.0, 2),
            FieldSpec("sigma_ms_per_m", "float", "Soil σ [mS/m]", "Почва σ [мСм/м]",
                      2.0, 0.0, 50000.0, 1.0, 2),
        ),
        default_radius_mm=1.0, default_seg=15, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "inverted_l",
        "Inverted-L (PEC Ground)", "Антенна Inverted-L (PEC)",
        "Vertical riser + horizontal top wire over PEC ground (auto-scaled to λ).",
        "Вертикальный подъём + горизонтальное полотно над PEC-землёй.",
        (
            FieldSpec("height_m", "float", "Vertical height [m]", "Высота подъёма [м]",
                      2.5, 0.01, 2000.0, 0.1, 4, lam_factor=0.12),
            FieldSpec("top_m", "float", "Top wire [m]", "Горизонтальная часть [м]",
                      2.8, 0.01, 2000.0, 0.1, 4, lam_factor=0.13),
        ),
        default_radius_mm=1.0, default_seg=15, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "jpole",
        "J-Pole / Slim Jim", "J-антенна / Slim Jim",
        "End-fed half-wave radiator with λ/4 open or folded matching stub.",
        "Полуволновой излучатель с четвертьволновым согласующим шлейфом.",
        (
            FieldSpec("kind", "choice", "Variant", "Вариант", "jpole", choices=(
                ("jpole", "J-Pole (open stub)", "J-Pole (открытый шлейф)"),
                ("slim_jim", "Slim Jim (folded)", "Slim Jim (замкнутый)"),
            )),
            FieldSpec("stub_spacing_lambda", "float", "Stub spacing [λ]", "Ширина шлейфа [λ]",
                      0.035, 0.01, 0.12, 0.005, 4),
            FieldSpec("tap_height_lambda", "float", "Feed tap height [λ]", "Высота запитки [λ]",
                      0.088, 0.01, 0.22, 0.005, 4),
            FieldSpec("stub_height_lambda", "float", "Stub height [λ]", "Высота шлейфа [λ]",
                      0.275, 0.15, 0.40, 0.005, 4),
            FieldSpec("radiator_height_lambda", "float", "Total height [λ]", "Полная высота [λ]",
                      0.735, 0.55, 0.95, 0.01, 4),
        ),
        default_radius_mm=2.0, default_seg=7, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "collinear",
        "Franklin Stacked Collinear", "Коллинеарная антенна Франклина",
        "Stacked half-wave vertical bays joined by λ/4 phasing hairpin stubs.",
        "Синфазная вертикальная решётка полуволновых секций с фазосдвигающими шлейфами.",
        (
            FieldSpec("n_bays", "int", "Stacked bays", "Число этажей",
                      3, 2, 9, 1, 0),
            FieldSpec("stub_lambda", "float", "Phasing stub [λ]", "Фазовый шлейф [λ]",
                      0.24, 0.15, 0.35, 0.01, 3),
        ),
        default_radius_mm=1.0, default_seg=11, default_zref_ohm=50.0,
    ),
    # -- Loops ----------------------------------------------------------
    TemplateSpec(
        "loop",
        "Horizontal Small Square Loop", "Горизонтальная малая рамка",
        "Closed 4-wire horizontal magnetic loop (validated envelope ≤ 0.3 λ).",
        "Замкнутая 4-проводная магнитная рамка (валидированный диапазон ≤ 0.3 λ).",
        (
            FieldSpec("perimeter_lambda", "float", "Perimeter [λ]", "Периметр [λ]",
                      0.10, 0.02, 0.30, 0.02, 3),
        ),
        default_radius_mm=1.0, default_seg=3, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "vquad",
        "Vertical Small Quad Loop", "Вертикальная малая рамка (V-Quad)",
        "Vertical square magnetic loop in YZ plane (validated envelope ≤ 0.3 λ).",
        "Вертикальная квадратная магнитная рамка в YZ (диапазон ≤ 0.3 λ).",
        (
            FieldSpec("perimeter_lambda", "float", "Perimeter [λ]", "Периметр [λ]",
                      0.10, 0.02, 0.30, 0.02, 3),
        ),
        default_radius_mm=1.0, default_seg=3, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "triangle",
        "Equilateral Small Delta Loop", "Треугольная малая рамка (Delta)",
        "Equilateral 3-wire magnetic delta loop (validated envelope ≤ 0.3 λ).",
        "Равносторонняя треугольная магнитная рамка (диапазон ≤ 0.3 λ).",
        (
            FieldSpec("perimeter_lambda", "float", "Perimeter [λ]", "Периметр [λ]",
                      0.10, 0.02, 0.30, 0.02, 3),
        ),
        default_radius_mm=1.0, default_seg=3, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "circle",
        "Circular Wire Loop", "Круглая проволочная рамка",
        "N-gon circular wire loop in YZ, XY, or XZ plane.",
        "Круглая проволочная рамка в плоскости YZ, XY или XZ.",
        (
            FieldSpec("radius_lambda", "float", "Radius [λ]", "Радиус [λ]",
                      0.192, 0.02, 2.0, 0.01, 4),
            FieldSpec("sides", "int", "Polygon sides", "Число сторон",
                      16, 6, 96, 2, 0),
            FieldSpec("plane", "choice", "Plane", "Плоскость",
                      "YZ", choices=_PLANE_CHOICES),
        ),
        default_radius_mm=1.0, default_seg=3, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "ellipse",
        "Elliptical Wire Loop", "Эллиптическая рамка",
        "Closed elliptical loop with independent Rx and Ry semi-axes.",
        "Замкнутая эллиптическая рамка с полуосями Rx и Ry.",
        (
            FieldSpec("rx_lambda", "float", "Semi-axis Rx [λ]", "Полуось Rx [λ]",
                      0.245, 0.02, 2.0, 0.01, 4),
            FieldSpec("ry_lambda", "float", "Semi-axis Ry [λ]", "Полуось Ry [λ]",
                      0.135, 0.02, 2.0, 0.01, 4),
            FieldSpec("sides", "int", "Polygon sides", "Число сторон",
                      16, 6, 96, 2, 0),
            FieldSpec("plane", "choice", "Plane", "Плоскость",
                      "YZ", choices=_PLANE_CHOICES),
        ),
        default_radius_mm=1.0, default_seg=3, default_zref_ohm=50.0,
    ),
    # -- Directional beams & arrays -------------------------------------
    TemplateSpec(
        "yagi",
        "Yagi-Uda Beam", "Направленная антенна Яги",
        "Multi-element collinear Yagi-Uda array with optional elevation over ground.",
        "Многоэлементная антенна Яги-Уда с опциональной высотой над землёй.",
        (
            FieldSpec("elements", "yagi_table", "Elements", "Элементы"),
            FieldSpec("source_index", "int", "Driven element index", "Индекс активного эл.",
                      1, 0, 32, 1, 0),
            FieldSpec("ground_mode", "choice", "Ground", "Земля",
                      "free", choices=_GND_CHOICES),
            FieldSpec("height_m", "float", "Height [m]", "Высота [м]",
                      0.0, 0.0, 500.0, 0.5, 3,
                      depends_on=("ground_mode", ("perfect", "real"))),
            FieldSpec("eps", "float", "Soil εr", "Почва εr",
                      13.0, 1.0, 100.0, 1.0, 2,
                      depends_on=("ground_mode", ("real",))),
            FieldSpec("sigma_ms_per_m", "float", "Soil σ [mS/m]", "Почва σ [мСм/м]",
                      5.0, 0.0, 50000.0, 1.0, 2,
                      depends_on=("ground_mode", ("real",))),
        ),
        default_radius_mm=1.0, default_seg=21, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "moxon",
        "Moxon Rectangle", "Прямоугольник Моксона",
        "Compact 2-element folded-tip beam with high front-to-back ratio (0 = auto).",
        "Компактная 2-элементная направленная антенна Моксона (0 = авто).",
        (
            FieldSpec("width_m", "opt_float", "Width [m]", "Ширина [м]",
                      0.0, 0.0, 2000.0, 0.1, 4),
            FieldSpec("driven_tail_m", "opt_float", "Driven tail [m]", "Загиб вибратора [м]",
                      0.0, 0.0, 500.0, 0.05, 4),
            FieldSpec("reflector_tail_m", "opt_float", "Reflector tail [m]", "Загиб рефлектора [м]",
                      0.0, 0.0, 500.0, 0.05, 4),
            FieldSpec("gap_m", "opt_float", "Tip gap [m]", "Зазор концов [м]",
                      0.0, 0.0, 200.0, 0.01, 4),
        ),
        default_radius_mm=1.0, default_seg=15, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "quad",
        "2-Element Cubical Quad", "2-элементный двойной квадрат",
        "Driven full-wave quad loop + parasitic reflector loop.",
        "Активная полноволновая квадратная рамка + пассивный рефлектор.",
        (
            FieldSpec("spacing_lambda", "float", "Boom spacing [λ]", "Расстояние [λ]",
                      0.16, 0.06, 0.45, 0.01, 3),
            FieldSpec("driven_perim_lambda", "float", "Driven perim [λ]", "Периметр вибратора [λ]",
                      1.045, 0.7, 1.5, 0.01, 3),
            FieldSpec(
                "reflector_perim_lambda", "float",
                "Reflector perim [λ]", "Периметр рефлектора [λ]",
                1.095, 0.7, 1.6, 0.01, 3,
            ),
        ),
        default_radius_mm=1.0, default_seg=11, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "biquad",
        "BiQuad + Wire Reflector", "Биквадрат с проволочным рефлектором",
        "Double-square figure-8 BiQuad driven in front of a wire reflector screen.",
        "Двойной квадрат (восьмёрка) перед сетчатым рефлектором.",
        (
            FieldSpec("side_lambda", "float", "Square side [λ]", "Сторона квадрата [λ]",
                      0.25, 0.15, 0.45, 0.01, 3),
            FieldSpec(
                "reflector_dist_lambda", "float",
                "Reflector dist [λ]", "Дистанция экрана [λ]",
                0.13, 0.05, 0.35, 0.01, 3,
            ),
            FieldSpec("n_ref_wires", "odd_int", "Reflector wires", "Проводов рефлектора",
                      7, 3, 31, 2, 0),
            FieldSpec("n_cross_wires", "int", "Cross wires (2D grid)", "Поперечных проводов",
                      0, 0, 15, 1, 0),
        ),
        default_radius_mm=0.4, default_seg=7, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "corner_reflector",
        "Corner Reflector", "Уголковый отражатель",
        "Driven dipole inside a 2-wing wire V-reflector screen.",
        "Активный диполь внутри V-образного проволочного уголкового рефлектора.",
        (
            FieldSpec("wing_angle_deg", "float", "Apex angle [°]", "Угол раскрыва [°]",
                      90.0, 45.0, 150.0, 5.0, 1),
            FieldSpec("dipole_offset_lambda", "float", "Dipole offset [λ]", "Смещение диполя [λ]",
                      0.5, 0.15, 1.2, 0.05, 3),
            FieldSpec("n_wires_per_wing", "int", "Wires per wing", "Проводов на крыло",
                      6, 2, 24, 1, 0),
            FieldSpec("n_cross_wires", "int", "Cross wires (2D grid)", "Поперечных проводов",
                      0, 0, 12, 1, 0),
            FieldSpec("wing_length_lambda", "float", "Wing length [λ]", "Длина крыла [λ]",
                      1.0, 0.4, 2.5, 0.1, 3),
            FieldSpec("wire_height_lambda", "float", "Screen height [λ]", "Высота экрана [λ]",
                      0.6, 0.3, 1.5, 0.05, 3),
        ),
        default_radius_mm=1.0, default_seg=15, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "lpda",
        "Log-Periodic Dipole Array (LPDA)", "Логопериодическая антенна (ЛПА)",
        "Carrel wideband LPDA with phase-reversed twin-boom cross-connections.",
        "Широкополосная ЛПА Карреля с перекрёстной запиткой диполей.",
        (
            FieldSpec("n_elements", "int", "Dipole elements", "Число диполей",
                      6, 3, 16, 1, 0),
            FieldSpec("tau", "float", "Scale factor τ", "Коэффициент τ",
                      0.87, 0.70, 0.96, 0.01, 3),
            FieldSpec("sigma", "float", "Spacing factor σ", "Интервал σ",
                      0.145, 0.05, 0.25, 0.005, 4),
            FieldSpec("boom_spacing_lambda", "float", "Boom spacing [λ]", "Зазор траверсы [λ]",
                      0.02, 0.006, 0.08, 0.002, 4),
            FieldSpec("lead_lambda", "float", "Feed lead [λ]", "Вывод питания [λ]",
                      0.053, 0.01, 0.15, 0.005, 4),
        ),
        default_radius_mm=0.7, default_seg=7, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "vbeam",
        "Long-Wire V-Beam", "V-образная длиннопроводная",
        "Two-leg traveling/standing-wave long-wire V-Beam with optional ground.",
        "Двухлучевая V-антенна с опциональным отражением от земли.",
        (
            FieldSpec("leg_lambda", "float", "Leg length [λ]", "Длина луча [λ]",
                      2.0, 0.5, 8.0, 0.25, 2),
            FieldSpec("apex_angle_deg", "float", "Apex angle [°]", "Угол при вершине [°]",
                      60.0, 20.0, 150.0, 5.0, 1),
            FieldSpec("ground_mode", "choice", "Ground", "Земля",
                      "free", choices=_GND_CHOICES),
            FieldSpec("height_lambda", "float", "Height [λ]", "Высота [λ]",
                      0.5, 0.05, 5.0, 0.1, 3,
                      depends_on=("ground_mode", ("perfect", "real"))),
            FieldSpec("eps", "float", "Soil εr", "Почва εr",
                      13.0, 1.0, 100.0, 1.0, 2,
                      depends_on=("ground_mode", ("real",))),
            FieldSpec("sigma_ms_per_m", "float", "Soil σ [mS/m]", "Почва σ [мСм/м]",
                      5.0, 0.0, 50000.0, 1.0, 2,
                      depends_on=("ground_mode", ("real",))),
        ),
        default_radius_mm=1.0, default_seg=35, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "rhombic",
        "Terminated Rhombic", "Ромбическая антенна с нагрузкой",
        "4-wire diamond traveling-wave beam terminated in a lumped resistor.",
        "4-проводная ромбическая антенна бегущей волны с нагрузочным резистором.",
        (
            FieldSpec("leg_lambda", "float", "Leg length [λ]", "Длина стороны [λ]",
                      2.0, 0.8, 8.0, 0.25, 2),
            FieldSpec("tilt_deg", "float", "Tilt half-angle [°]", "Половинный угол [°]",
                      65.0, 30.0, 82.0, 2.0, 1),
            FieldSpec("load_ohm", "float", "Termination R [Ω]", "Нагрузка R [Ом]",
                      600.0, 50.0, 2000.0, 50.0, 1),
            FieldSpec("ground_mode", "choice", "Ground", "Земля",
                      "real", choices=_GND_CHOICES),
            FieldSpec("height_lambda", "float", "Height [λ]", "Высота [λ]",
                      0.5, 0.05, 5.0, 0.1, 3,
                      depends_on=("ground_mode", ("perfect", "real"))),
            FieldSpec("eps", "float", "Soil εr", "Почва εr",
                      13.0, 1.0, 100.0, 1.0, 2,
                      depends_on=("ground_mode", ("real",))),
            FieldSpec("sigma_ms_per_m", "float", "Soil σ [mS/m]", "Почва σ [мСм/м]",
                      5.0, 0.0, 50000.0, 1.0, 2,
                      depends_on=("ground_mode", ("real",))),
        ),
        default_radius_mm=1.0, default_seg=25, default_zref_ohm=600.0,
    ),
    # -- Circular polarization & 3D shapes ------------------------------
    TemplateSpec(
        "qfh",
        "Quadrifilar Helix (QFH)", "Четырёхзаходная спираль (QFH)",
        "Self-phased dual-loop circularly polarized satellite helix (NOAA / GPS).",
        "Двухпетлевая 4-заходная спираль круговой поляризации (NOAA / спутники).",
        (
            FieldSpec("turns", "float", "Helix turns", "Число витков",
                      0.5, 0.25, 2.0, 0.25, 2),
            FieldSpec("diameter_height_ratio", "float", "Aspect D/H", "Отношение D/H",
                      0.44, 0.2, 0.9, 0.02, 3),
            FieldSpec("loop_length_lambda", "float", "Loop perimeter [λ]", "Периметр петли [λ]",
                      1.342, 0.8, 2.5, 0.02, 3),
            FieldSpec("segs_per_helix", "int", "Arc steps / arm", "Шагов на ветвь",
                      6, 4, 32, 1, 0),
            FieldSpec("wind_sense", "choice", "Polarization", "Поляризация",
                      "rhcp", choices=(
                          ("rhcp", "RHCP (Right-hand)", "Правая (RHCP)"),
                          ("lhcp", "LHCP (Left-hand)", "Левая (LHCP)"),
                      )),
        ),
        default_radius_mm=2.0, default_seg=2, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "cloverleaf",
        "Cloverleaf / Skew-Planar Wheel", "Клевер (Cloverleaf / SPW)",
        "Tilted 3-lobe Cloverleaf or 4-lobe SPW circularly polarized omni (FPV).",
        "Наклонная 3-лепестковая Cloverleaf или 4-лепестковая SPW круговой поляризации.",
        (
            FieldSpec("n_lobes", "int", "Lobes (3=CL, 4=SPW)", "Лепестков (3=CL, 4=SPW)",
                      3, 3, 6, 1, 0),
            FieldSpec(
                "lobe_perimeter_lambda", "float",
                "Lobe perimeter [λ]", "Периметр лепестка [λ]",
                0.88, 0.5, 1.5, 0.02, 3,
            ),
            FieldSpec("tilt_deg", "float", "Lobe tilt [°]", "Наклон лепестка [°]",
                      17.0, 5.0, 45.0, 1.0, 1),
            FieldSpec("alpha_deg", "float", "Opening angle [°]", "Угол раскрыва [°]",
                      115.0, 60.0, 150.0, 5.0, 1),
            FieldSpec("gap_lambda", "float", "Feed gap [λ]", "Зазор питания [λ]",
                      0.042, 0.015, 0.12, 0.005, 4),
            FieldSpec("segs_arc", "int", "Arc segments", "Сегментов дуги",
                      5, 3, 24, 1, 0),
        ),
        default_radius_mm=0.25, default_seg=2, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "star",
        "Radial Multi-Dipole Star / Turnstile", "Радиальная звезда / Турникет",
        "Open-center radial multi-dipole star (enable 90° phased for Turnstile CP).",
        "Радиальная многодипольная звезда (включите 90° сдвиг для турникета CP).",
        (
            FieldSpec("points", "int", "Dipole pairs", "Число диполей",
                      3, 2, 8, 1, 0),
            FieldSpec("r_outer_lambda", "float", "Arm tip radius [λ]", "Внешний радиус [λ]",
                      0.215, 0.08, 1.0, 0.01, 4),
            FieldSpec("r_inner_lambda", "float", "Center gap radius [λ]", "Радиус зазора [λ]",
                      0.018, 0.004, 0.15, 0.002, 4),
            FieldSpec("plane", "choice", "Plane", "Плоскость",
                      "XY", choices=_PLANE_CHOICES),
            FieldSpec("phased", "bool", "90° quadrature CP (Turnstile)",
                      "Квадратурная запитка 90° (турникет CP)", False),
        ),
        default_radius_mm=1.0, default_seg=9, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "spiral",
        "Spiral / 3D Axial Helix", "Спираль / 3D осевой геликс",
        "Planar Archimedean spiral, 3D conical spiral, or Kraus axial-mode helix.",
        "Плоская спираль Архимеда, 3D коническая спираль или осевой геликс Крауса.",
        (
            FieldSpec("arm_mode", "choice", "Geometry mode", "Тип спирали",
                      "two_arm", choices=(
                          ("two_arm", "Two-arm balanced spiral", "Двухзаходная спираль"),
                          ("single_arm", "Single-arm spiral (PEC)", "Однозаходная (PEC)"),
                          ("helix", "Axial-mode 3D helix (PEC)", "Осевой 3D-геликс (PEC)"),
                      )),
            FieldSpec("turns", "float", "Turns", "Витки",
                      2.0, 0.5, 12.0, 0.5, 2),
            FieldSpec("r_inner_lambda", "float", "Inner radius [λ]", "Внутр. радиус [λ]",
                      0.035, 0.01, 0.5, 0.005, 4),
            FieldSpec("r_outer_lambda", "float", "Outer radius [λ]", "Внешн. радиус [λ]",
                      0.28, 0.04, 1.2, 0.01, 4),
            FieldSpec(
                "height_lambda", "float",
                "3D height [λ] (0=planar)", "Высота 3D [λ] (0=плоск.)",
                0.0, 0.0, 4.0, 0.05, 3,
            ),
            FieldSpec("segs_per_turn", "int", "Steps per turn", "Шагов на виток",
                      8, 6, 36, 1, 0),
            FieldSpec("n_radials", "int", "Ground radials", "Противовесы",
                      0, 0, 32, 1, 0,
                      depends_on=("arm_mode", ("single_arm", "helix"))),
            FieldSpec("n_ref_rings", "int", "Reflector rings", "Колец сетки",
                      3, 2, 12, 1, 0,
                      depends_on=("arm_mode", ("helix",))),
        ),
        default_radius_mm=0.6, default_seg=2, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "parabolic",
        "3D Parabolic Wire Dish", "3D параболическая тарелка",
        "3D paraboloid wire-grid dish reflector with focal half-wave dipole.",
        "3D параболический сетчатый рефлектор с диполем в фокусе.",
        (
            FieldSpec("diameter_lambda", "float", "Dish diameter [λ]", "Диаметр чаши [λ]",
                      1.6, 0.6, 4.0, 0.1, 3),
            FieldSpec("focal_ratio", "float", "Focal ratio f/D", "Отношение f/D",
                      0.45, 0.25, 0.9, 0.05, 3),
            FieldSpec("n_ribs", "int", "Radial ribs", "Радиальных рёбер",
                      8, 4, 48, 2, 0),
            FieldSpec("n_rings", "int", "Concentric rings", "Концентрических колец",
                      3, 2, 20, 1, 0),
        ),
        default_radius_mm=0.4, default_seg=2, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "conical",
        "3D Discone / Biconical / Conus", "3D дискон / биконус / конус",
        "Wideband 3D wire-cage Discone, hourglass Biconical, or Monocone over PEC.",
        "Широкополосный 3D дискон, биконус или моноконус над PEC-землёй.",
        (
            FieldSpec("kind", "choice", "Cage type", "Тип каркаса",
                      "discone", choices=(
                          ("discone", "Discone (disc + cone)", "Дискон (диск + конус)"),
                          ("biconical", "Biconical (hourglass)", "Биконус (песочные часы)"),
                          ("cone", "Monocone / Conus (PEC)", "Моноконус (PEC)"),
                      )),
            FieldSpec("n_ribs", "int", "Cone ribs", "Число рёбер",
                      8, 4, 48, 2, 0),
            FieldSpec("n_rings", "int", "Concentric rings", "Концентрических колец",
                      1, 1, 12, 1, 0),
            FieldSpec("height_lambda", "float", "Cone height [λ]", "Высота конуса [λ]",
                      0.22, 0.08, 1.0, 0.02, 3),
            FieldSpec("radius_lambda", "float", "Base radius [λ]", "Радиус основания [λ]",
                      0.18, 0.05, 0.8, 0.02, 3),
        ),
        default_radius_mm=1.0, default_seg=5, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "spherical",
        "3D Spherical Wire Cage", "3D сферический каркас",
        "Split-equatorial 3D spherical dipole wire cage.",
        "3D сферический дипольный каркас с экваториальной запиткой.",
        (
            FieldSpec("radius_lambda", "float", "Sphere radius [λ]", "Радиус сферы [λ]",
                      0.16, 0.05, 1.0, 0.02, 3),
            FieldSpec("n_meridians", "int", "Meridians", "Меридианов",
                      6, 4, 36, 2, 0),
            FieldSpec("n_rings", "int", "Latitude rings", "Колец широты",
                      2, 1, 16, 1, 0),
        ),
        default_radius_mm=1.0, default_seg=2, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "phased_array",
        "Phased / Smart Antenna Array", "Фазированная / умная решётка",
        "Multi-architecture array: PESA/AESA, Hybrid, DBF, Adaptive Null, Butler, "
        "Conformal, Sparse, Curtain, End-Fire, TCDA, Phased Yagi, Crossed-Yagi.",
        "Многоархитектурная решётка: PESA/AESA, гибридная, DBF, адаптивная с нулём, "
        "Батлер, конформная, разреженная, занавес, бегущей волны, TCDA, стек Яги.",
        (
            FieldSpec(
                "architecture", "choice", "Architecture", "Архитектура",
                "linear",
                choices=(
                    ("linear", "Linear 1D (PESA / ADAS)", "Линейная 1D (PESA / ADAS)"),
                    ("planar", "Planar 2D (AESA)", "Планарная 2D (AESA)"),
                    ("hybrid", "Hybrid Subarray (5G mmWave)", "Гибридная подрешётка (5G)"),
                    ("dbf_dual", "DBF Dual-Beam (±Az)", "DBF двухлучевая (±Аз)"),
                    ("adaptive_null", "Adaptive Nulling", "Адаптивная с нулём"),
                    ("butler", "Butler Matrix (Switched-Beam)", "Матрица Батлера"),
                    ("conformal_ring", "Conformal Circular Ring", "Конформное кольцо"),
                    ("sparse", "Sparse / Thinned Aperiodic", "Разреженная апериодическая"),
                    ("curtain", "Curtain Broadside (HR)", "Занавес (HR)"),
                    ("endfire", "End-Fire (Hansen-Woodyard)", "Продольного излучения (HW)"),
                    ("tcda", "Tightly Coupled (TCDA)", "Сильносвязанная (TCDA)"),
                    ("phased_yagi", "Phased Stacked Yagi", "Фазированный стек Яги"),
                    ("cross_yagi", "Crossed-Yagi (RHCP)", "Кросс-Яги (RHCP)"),
                    (
                        "phased_verticals",
                        "2-El Phased Verticals (Cardioid)",
                        "2 фазированных вертикала (кардиоида)",
                    ),
                    ("four_square", "4-Square Vertical Array", "4-Square решётка вертикалов"),
                    ("collinear", "Collinear Stacked Dipoles", "Коллинеарный стек диполей"),
                ),
            ),
            FieldSpec("plane", "choice", "Aperture plane", "Плоскость апертуры",
                      "YZ",
                      choices=(
                          ("YZ", "YZ (broadside +X)", "YZ (излучение +X)"),
                          ("XY", "XY (zenith +Z)", "XY (излучение +Z)"),
                      ),
                      depends_on=("architecture", ("planar",))),
            FieldSpec("nx", "int", "Elements (Nx / Ring)", "Элементов (Nx / кольцо)",
                      8, 1, 32, 1, 0,
                      depends_on=("architecture", (
                          "linear", "planar", "hybrid", "dbf_dual",
                          "adaptive_null", "conformal_ring", "sparse",
                          "curtain", "endfire", "tcda",
                      ))),
            FieldSpec("ny", "int", "Rows / Tiers / Bays (Ny)", "Рядов / этажей (Ny)",
                      2, 1, 16, 1, 0,
                      depends_on=("architecture", (
                          "planar", "hybrid", "curtain", "phased_yagi",
                          "collinear",
                      ))),
            FieldSpec("dx_lambda", "float", "Spacing dx / R [λ]", "Шаг dx / R [λ]",
                      0.5, 0.15, 2.0, 0.05, 3,
                      depends_on=("architecture", (
                          "linear", "planar", "hybrid", "dbf_dual",
                          "adaptive_null", "butler", "conformal_ring",
                          "curtain", "endfire", "tcda",
                          "phased_verticals", "four_square",
                      ))),
            FieldSpec("dy_lambda", "float", "Row spacing dy [λ]", "Шаг рядов dy [λ]",
                      0.5, 0.25, 2.0, 0.05, 3,
                      depends_on=("architecture", (
                          "planar", "hybrid", "curtain", "phased_yagi",
                          "collinear",
                      ))),
            FieldSpec("steer_az_deg", "float", "Steer Az [°]", "Азимут луча [°]",
                      0.0, -80.0, 80.0, 5.0, 1,
                      depends_on=("architecture", (
                          "linear", "planar", "hybrid", "dbf_dual",
                          "adaptive_null", "butler", "conformal_ring",
                          "sparse", "curtain", "tcda", "phased_yagi",
                          "phased_verticals", "four_square",
                      ))),
            FieldSpec("steer_el_deg", "float", "Steer El [°]", "Угол места [°]",
                      0.0, -80.0, 89.0, 5.0, 1,
                      depends_on=("architecture", ("planar",))),
            FieldSpec("null_az_deg", "float", "Null Az [°]", "Азимут нуля [°]",
                      35.0, -80.0, 80.0, 5.0, 1,
                      depends_on=("architecture", ("adaptive_null",))),
            FieldSpec("taper", "choice", "Amplitude taper", "Амплитудное распределение",
                      "uniform",
                      choices=(
                          ("uniform", "Uniform", "Равномерное"),
                          ("cosine", "Cosine pedestal", "Косинусное"),
                          ("taylor", "Taylor low-SLL", "Тейлора (низкие БЛ)"),
                      ),
                      depends_on=("architecture", (
                          "linear", "planar", "sparse", "curtain",
                          "endfire", "tcda", "phased_yagi", "collinear",
                      ))),
            FieldSpec("reflector", "bool", "Rear reflector screen", "Экран-рефлектор",
                      True,
                      depends_on=("architecture", (
                          "linear", "planar", "hybrid", "dbf_dual",
                          "adaptive_null", "butler", "sparse", "curtain", "tcda",
                      ))),
        ),
        default_radius_mm=0.35, default_seg=5, default_zref_ohm=50.0,
    ),
    TemplateSpec(
        "reflectarray",
        "Planar Reflectarray", "Планарная отражательная решётка",
        "Spatially fed planar grid of phase-compensated dipole unit cells over a screen.",
        "Плоская решётка фазокомпенсированных вибраторов с пространственным облучателем.",
        (
            FieldSpec("nx", "int", "Cells Nx", "Ячеек Nx", 5, 2, 12, 1, 0),
            FieldSpec("ny", "int", "Cells Ny", "Ячеек Ny", 5, 2, 12, 1, 0),
            FieldSpec("spacing_lambda", "float", "Cell pitch [λ]", "Шаг ячеек [λ]",
                      0.5, 0.3, 0.8, 0.05, 3),
            FieldSpec("focal_lambda", "float", "Focal length F [λ]", "Фокус F [λ]",
                      1.1, 0.5, 4.0, 0.1, 2),
            FieldSpec("steer_az_deg", "float", "Steer Az [°]", "Азимут луча [°]",
                      0.0, -45.0, 45.0, 5.0, 1),
            FieldSpec("steer_el_deg", "float", "Steer El [°]", "Угол места [°]",
                      0.0, -45.0, 45.0, 5.0, 1),
        ),
        default_radius_mm=0.25, default_seg=3, default_zref_ohm=50.0,
    ),
)

TEMPLATE_SPEC_MAP: dict[str, TemplateSpec] = {s.key: s for s in TEMPLATE_SPECS}

_UI_TEXT: dict[str, dict[str, str]] = {
    "en": {
        "tpl_lbl": "Template",
        "freq_lbl": "Frequency",
        "auto_val": "Auto (resonant)",
        "common_rad": "Wire r [mm]",
        "common_seg": "Seg / wire",
        "common_zref": "Zref [Ω]",
        "btn_defaults": "Defaults",
        "btn_add_row": "+ Row",
        "btn_del_row": "− Row",
        "yagi_hdr_x": "Boom X [m]",
        "yagi_hdr_len": "Length [m]",
        "fan_hdr_len": "Arm length [m]",
        "fan_hdr_ang": "Angle [°]",
        "btn_cancel": "Cancel",
        "preview_ok": "Valid · {wires} wire(s) · λ = {lam:.4g} m · ground: {gnd}",
        "preview_err": "Check parameters: {err}",
    },
    "ru": {
        "tpl_lbl": "Шаблон",
        "freq_lbl": "Частота",
        "auto_val": "Авто (резонанс)",
        "common_rad": "Радиус r [мм]",
        "common_seg": "Сегм./провод",
        "common_zref": "Zref [Ом]",
        "btn_defaults": "По умолч.",
        "btn_add_row": "+ Строка",
        "btn_del_row": "− Строка",
        "yagi_hdr_x": "Позиция X [м]",
        "yagi_hdr_len": "Длина [м]",
        "fan_hdr_len": "Длина луча [м]",
        "fan_hdr_ang": "Угол [°]",
        "btn_cancel": "Отмена",
        "preview_ok": "Корректно · проводов: {wires} · λ = {lam:.4g} м · земля: {gnd}",
        "preview_err": "Проверьте параметры: {err}",
    },
}

_FREQ_UNITS = (("MHz", 1e6), ("kHz", 1e3), ("Hz", 1.0))


def _default_yagi_rows(lam: float) -> list[tuple[float, float]]:
    return [
        (round(-0.18 * lam, 4), round(0.495 * lam, 4)),
        (0.0, round(0.472 * lam, 4)),
        (round(0.16 * lam, 4), round(0.445 * lam, 4)),
    ]


def _default_fan_rows(lam: float) -> list[tuple[float, float]]:
    return [
        (round(0.4745 * lam, 4), 0.0),
        (round(0.237 * lam, 4), 18.0),
    ]


class AntennaBuilderWidget(QWidget):
    """Reusable typed dependent-fields builder for all 32 antenna templates."""

    template_changed = Signal(str)
    preview_changed = Signal()

    def __init__(
        self,
        parent=None,
        *,
        lang: str = "en",
        initial_freq_hz: float = 14.05e6,
        initial_template: str = "dipole",
        show_template_selector: bool = True,
    ) -> None:
        super().__init__(parent)
        self._lang = lang if lang in _UI_TEXT else "en"
        self._tr = _UI_TEXT[self._lang]
        self._ru = self._lang == "ru"
        self._field_widgets: dict[str, Any] = {}
        self._field_rows: dict[str, tuple[QLabel, QWidget, FieldSpec]] = {}
        self._syncing = False
        self._cur_spec: TemplateSpec = TEMPLATE_SPEC_MAP.get(
            initial_template, TEMPLATE_SPECS[0])
        self._freq_unit_scale: float = 1e6
        self._last_preview_doc = None
        self._last_preview_error: str = ""

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)

        # Row 1: Template selector + Defaults button (hidden when embedded in
        # the unified Add/Build wizard which owns the single merged dropdown)
        self._tpl_row_w = QWidget(self)
        self._tpl_row_w.setObjectName("RowWrap")
        trow = QHBoxLayout(self._tpl_row_w)
        trow.setContentsMargins(0, 0, 0, 0)
        trow.setSpacing(6)
        trow.addWidget(QLabel(self._tr["tpl_lbl"]))
        self.template_combo = CleanComboBox()
        for spec in TEMPLATE_SPECS:
            self.template_combo.addItem(
                spec.ru_name if self._ru else spec.en_name, spec.key)
        trow.addWidget(self.template_combo, 1)
        self.defaults_btn = QPushButton(self._tr["btn_defaults"])
        self.defaults_btn.setObjectName("ToolButton")
        self.defaults_btn.setFixedHeight(26)
        self.defaults_btn.clicked.connect(self.reset_template_defaults)
        trow.addWidget(self.defaults_btn)
        self._tpl_row_w.setVisible(bool(show_template_selector))
        outer.addWidget(self._tpl_row_w)

        # Short description of selected template
        self.desc_lbl = QLabel("")
        self.desc_lbl.setWordWrap(True)
        self.desc_lbl.setObjectName("MutedLabel")
        outer.addWidget(self.desc_lbl)

        # Row 2: Frequency + Unit (MHz / kHz / Hz) + live λ readout
        frow = QHBoxLayout()
        frow.setSpacing(6)
        frow.addWidget(QLabel(self._tr["freq_lbl"]))
        self.freq_spin = self._mk_dspin(14.05, 0.001, 1e11, 0.5, 4)
        self.freq_spin.setMinimumWidth(120)
        frow.addWidget(self.freq_spin)
        self.freq_unit_combo = CleanComboBox()
        self.freq_unit_combo.setObjectName("CompactCombo")
        self.freq_unit_combo.setMinimumWidth(68)
        for u_lbl, u_sc in _FREQ_UNITS:
            self.freq_unit_combo.addItem(u_lbl, u_sc)
        frow.addWidget(self.freq_unit_combo)
        self.lam_lbl = QLabel("")
        self.lam_lbl.setObjectName("HudValue")
        frow.addWidget(self.lam_lbl, 1)
        outer.addLayout(frow)

        # Dynamic template-specific fields inside a clean scroll area
        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._form_host = QWidget()
        self._form_host.setObjectName("TabPage")
        self._form = QFormLayout(self._form_host)
        self._form.setContentsMargins(2, 4, 6, 4)
        self._form.setSpacing(6)
        self._form.setFormAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._form.setLabelAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self._scroll.setWidget(self._form_host)
        outer.addWidget(self._scroll, 1)

        # Compact shared wire/setup footer card (r [mm], seg, Zref [Ω])
        wire_card = QFrame(self)
        wire_card.setObjectName("InfoCard")
        wlay = QHBoxLayout(wire_card)
        wlay.setContentsMargins(8, 6, 8, 6)
        wlay.setSpacing(6)
        self.rad_spin = self._mk_dspin(1.0, 0.01, 200.0, 0.1, 3)
        self.rad_spin.setMaximumWidth(78)
        self.seg_spin = QSpinBox()
        self.seg_spin.setRange(1, 201)
        self.seg_spin.setValue(21)
        self.seg_spin.setMaximumWidth(66)
        self.zref_spin = self._mk_dspin(50.0, 1.0, 2000.0, 10.0, 1)
        self.zref_spin.setMaximumWidth(78)
        wlay.addWidget(QLabel(self._tr["common_rad"]))
        wlay.addWidget(self.rad_spin)
        wlay.addSpacing(4)
        wlay.addWidget(QLabel(self._tr["common_seg"]))
        wlay.addWidget(self.seg_spin)
        wlay.addSpacing(4)
        wlay.addWidget(QLabel(self._tr["common_zref"]))
        wlay.addWidget(self.zref_spin)
        wlay.addStretch(1)
        outer.addWidget(wire_card)

        # Live validation / preview readout
        self.preview_lbl = QLabel("")
        self.preview_lbl.setWordWrap(True)
        self.preview_lbl.setObjectName("HudValue")
        outer.addWidget(self.preview_lbl)

        self.set_frequency_hz(initial_freq_hz)
        idx = self.template_combo.findData(self._cur_spec.key)
        self.template_combo.setCurrentIndex(max(0, idx))

        self.template_combo.currentIndexChanged.connect(
            self._on_template_changed)
        self.freq_unit_combo.currentIndexChanged.connect(
            self._on_freq_unit_changed)
        self.freq_spin.valueChanged.connect(self._on_freq_changed)
        self.rad_spin.valueChanged.connect(self._refresh_preview)
        self.seg_spin.valueChanged.connect(self._refresh_preview)
        self.zref_spin.valueChanged.connect(self._refresh_preview)

        self._rebuild_fields()
        disable_wheel_scroll(self)

    @staticmethod
    def _mk_dspin(
        val: float, lo: float, hi: float, step: float, decimals: int
    ) -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setLocale(QLocale.c())
        sp.setRange(lo, hi)
        sp.setDecimals(decimals)
        sp.setSingleStep(step)
        sp.setValue(val)
        return sp

    def frequency_hz(self) -> float:
        return max(1.0, float(self.freq_spin.value()) * self._freq_unit_scale)

    def set_frequency_hz(self, freq_hz: float) -> None:
        f = float(freq_hz) if (math.isfinite(freq_hz) and freq_hz > 0) else 14.05e6
        self._syncing = True
        try:
            if f >= 1e5:
                u_idx, scale = 0, 1e6
            elif f >= 1e3:
                u_idx, scale = 1, 1e3
            else:
                u_idx, scale = 2, 1.0
            self._freq_unit_scale = scale
            self.freq_unit_combo.blockSignals(True)
            self.freq_unit_combo.setCurrentIndex(u_idx)
            self.freq_unit_combo.blockSignals(False)
            self.freq_spin.blockSignals(True)
            self.freq_spin.setValue(f / scale)
            self.freq_spin.blockSignals(False)
            self._update_lam_label()
        finally:
            self._syncing = False

    def template_key(self) -> str:
        return str(self.template_combo.currentData() or "dipole")

    def set_template(self, key: str) -> None:
        idx = self.template_combo.findData(key)
        if idx >= 0:
            self.template_combo.setCurrentIndex(idx)

    def _update_lam_label(self) -> None:
        lam = C_M_PER_S / self.frequency_hz()
        unit = "м" if self._ru else "m"
        self.lam_lbl.setText(f"λ = {lam:.4g} {unit}")

    def _on_freq_unit_changed(self, _idx: int) -> None:
        if self._syncing:
            return
        cur_hz = self.frequency_hz()
        new_scale = float(self.freq_unit_combo.currentData() or 1e6)
        self._freq_unit_scale = new_scale
        self._syncing = True
        try:
            self.freq_spin.setValue(cur_hz / new_scale)
            self._update_lam_label()
        finally:
            self._syncing = False
        self._refresh_preview()

    def _on_freq_changed(self) -> None:
        if self._syncing:
            return
        self._update_lam_label()
        self._refresh_preview()

    def _on_template_changed(self) -> None:
        key = self.template_key()
        self._cur_spec = TEMPLATE_SPEC_MAP.get(key, TEMPLATE_SPECS[0])
        self._rebuild_fields()
        self.template_changed.emit(key)

    def reset_template_defaults(self) -> None:
        """Reset active template fields to frequency-scaled defaults."""
        self._rebuild_fields()

    def _clear_form(self) -> None:
        while self._form.rowCount() > 0:
            self._form.removeRow(0)
        self._field_widgets.clear()
        self._field_rows.clear()

    def _suggested_radius_mm(self, spec: TemplateSpec) -> float:
        f = self.frequency_hz()
        lam_mm = (C_M_PER_S / max(f, 1.0)) * 1000.0
        r = float(spec.default_radius_mm)
        if spec.key in ("loop", "vquad", "triangle"):
            # Small loops have perimeter <= 0.3λ (side ~ 0.025λ), so scale r
            # with λ at VHF/UHF/SHF to stay well inside the Δ/a >= 8 envelope.
            r = min(r, max(0.05, round(0.0005 * lam_mm, 3)))
        elif spec.key in (
            "jpole", "lpda", "cloverleaf", "biquad", "parabolic",
            "spherical", "spiral", "qfh", "star", "folded_dipole",
            "gp", "inverted_l",
        ):
            r = min(r, max(0.05, round(0.00075 * lam_mm, 3)))
        else:
            r = min(r, max(0.05, round(0.00105 * lam_mm, 3)))
        return r

    def _rebuild_fields(self) -> None:
        spec = self._cur_spec
        lam = C_M_PER_S / self.frequency_hz()
        self._syncing = True
        try:
            self._clear_form()
            self.desc_lbl.setText(spec.ru_desc if self._ru else spec.en_desc)
            self.rad_spin.setValue(self._suggested_radius_mm(spec))
            self.seg_spin.setValue(int(spec.default_seg))
            self.zref_spin.setValue(float(spec.default_zref_ohm))

            for fs in spec.fields:
                lbl = QLabel(fs.ru if self._ru else fs.en)
                if fs.kind in ("float", "opt_float"):
                    val = (
                        round(fs.lam_factor * lam, 4)
                        if fs.lam_factor is not None
                        else float(fs.default)
                    )
                    w = self._mk_dspin(val, fs.lo, fs.hi, fs.step, fs.decimals)
                    if fs.kind == "opt_float":
                        w.setSpecialValueText(self._tr["auto_val"])
                    w.valueChanged.connect(self._on_field_edited)
                elif fs.kind in ("int", "odd_int"):
                    w = QSpinBox()
                    w.setRange(int(fs.lo), int(fs.hi))
                    w.setSingleStep(int(fs.step))
                    w.setValue(int(fs.default))
                    w.valueChanged.connect(self._on_field_edited)
                elif fs.kind == "choice":
                    w = CleanComboBox()
                    for code, en_l, ru_l in fs.choices:
                        w.addItem(ru_l if self._ru else en_l, code)
                    c_idx = w.findData(fs.default)
                    w.setCurrentIndex(max(0, c_idx))
                    w.currentIndexChanged.connect(
                        lambda _i, fn=fs.name: self._on_choice_changed(fn))
                elif fs.kind == "bool":
                    w = QCheckBox(fs.ru if self._ru else fs.en)
                    w.setChecked(bool(fs.default))
                    w.toggled.connect(self._on_field_edited)
                    lbl = QLabel("")
                elif fs.kind in ("yagi_table", "fan_table"):
                    w = self._build_table_editor(fs, lam)
                else:
                    continue

                self._field_widgets[fs.name] = w
                self._field_rows[fs.name] = (lbl, w, fs)
                if fs.kind in ("yagi_table", "fan_table"):
                    self._form.addRow(lbl)
                    self._form.addRow(w)
                else:
                    self._form.addRow(lbl, w)

            self._sync_dependent_fields()
            disable_wheel_scroll(self._form_host)
        finally:
            self._syncing = False
        self._refresh_preview()

    def _build_table_editor(self, fs: FieldSpec, lam: float) -> QWidget:
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        tbl = QTableWidget(0, 2)
        if fs.kind == "yagi_table":
            tbl.setHorizontalHeaderLabels(
                [self._tr["yagi_hdr_x"], self._tr["yagi_hdr_len"]])
            seed = _default_yagi_rows(lam)
        else:
            tbl.setHorizontalHeaderLabels(
                [self._tr["fan_hdr_len"], self._tr["fan_hdr_ang"]])
            seed = _default_fan_rows(lam)
        tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        polish_data_table(tbl, row_height=26, alternating=True)
        tbl.setMinimumHeight(112)
        tbl.setMaximumHeight(180)

        def _append_row(v0: float, v1: float) -> None:
            r = tbl.rowCount()
            tbl.insertRow(r)
            tbl.setItem(r, 0, QTableWidgetItem(f"{v0:g}"))
            tbl.setItem(r, 1, QTableWidgetItem(f"{v1:g}"))

        for v0, v1 in seed:
            _append_row(v0, v1)

        def _add_row() -> None:
            cur_lam = C_M_PER_S / self.frequency_hz()
            if fs.kind == "yagi_table":
                last_x = 0.0
                if tbl.rowCount() > 0:
                    try:
                        last_x = float(tbl.item(tbl.rowCount() - 1, 0).text())
                    except (ValueError, AttributeError):
                        last_x = 0.0
                _append_row(round(last_x + 0.18 * cur_lam, 4),
                            round(0.43 * cur_lam, 4))
            else:
                ang = 15.0 * tbl.rowCount()
                _append_row(round(0.32 * cur_lam, 4), ang)
            self._sync_yagi_source_bounds()
            self._refresh_preview()

        def _del_row() -> None:
            min_rows = 2 if fs.kind == "yagi_table" else 1
            if tbl.rowCount() <= min_rows:
                return
            r = tbl.currentRow()
            tbl.removeRow(r if r >= 0 else tbl.rowCount() - 1)
            self._sync_yagi_source_bounds()
            self._refresh_preview()

        brow = QHBoxLayout()
        brow.setSpacing(6)
        b_add = QPushButton(self._tr["btn_add_row"])
        b_add.setObjectName("ToolButton")
        b_add.setFixedHeight(24)
        b_add.clicked.connect(_add_row)
        b_del = QPushButton(self._tr["btn_del_row"])
        b_del.setObjectName("ToolButton")
        b_del.setFixedHeight(24)
        b_del.clicked.connect(_del_row)
        brow.addWidget(b_add)
        brow.addWidget(b_del)
        brow.addStretch(1)
        lay.addWidget(tbl)
        lay.addLayout(brow)
        tbl.itemChanged.connect(lambda _it: self._refresh_preview())
        box._table = tbl  # type: ignore[attr-defined]
        return box

    def _sync_yagi_source_bounds(self) -> None:
        if "elements" in self._field_widgets and "source_index" in self._field_widgets:
            tbl = self._field_widgets["elements"]._table
            sp = self._field_widgets["source_index"]
            sp.setMaximum(max(0, tbl.rowCount() - 1))

    def _field_value(self, name: str) -> Any:
        w = self._field_widgets.get(name)
        if w is None:
            return None
        if isinstance(w, CleanComboBox):
            return w.currentData()
        if isinstance(w, QCheckBox):
            return bool(w.isChecked())
        if isinstance(w, (QDoubleSpinBox, QSpinBox)):
            return w.value()
        return None

    def _on_choice_changed(self, field_name: str) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            # Smart dependent presets when switching key mode choices
            if field_name == "ground_mode":
                gm = str(self._field_value("ground_mode") or "free")
                if gm != "free":
                    if "height_m" in self._field_widgets:
                        hw = self._field_widgets["height_m"]
                        if hw.value() <= 1e-6:
                            lam = C_M_PER_S / self.frequency_hz()
                            hw.setValue(round(0.5 * lam, 3))
                    if "height_lambda" in self._field_widgets:
                        hl = self._field_widgets["height_lambda"]
                        if hl.value() <= 1e-6:
                            hl.setValue(0.5)
            elif field_name == "arm_mode" and self._cur_spec.key == "spiral":
                am = str(self._field_value("arm_mode") or "two_arm")
                if am == "helix":
                    self._field_widgets["turns"].setValue(6.0)
                    self._field_widgets["r_inner_lambda"].setValue(0.165)
                    self._field_widgets["r_outer_lambda"].setValue(0.165)
                    self._field_widgets["height_lambda"].setValue(1.44)
                    self.zref_spin.setValue(140.0)
                elif am == "two_arm":
                    self._field_widgets["turns"].setValue(2.0)
                    self._field_widgets["r_inner_lambda"].setValue(0.035)
                    self._field_widgets["r_outer_lambda"].setValue(0.28)
                    self._field_widgets["height_lambda"].setValue(0.0)
                    self.zref_spin.setValue(50.0)
            self._sync_dependent_fields()
        finally:
            self._syncing = False
        self._refresh_preview()

    def _sync_dependent_fields(self) -> None:
        for _name, (lbl, w, fs) in self._field_rows.items():
            if fs.depends_on is None:
                continue
            parent_name, allowed = fs.depends_on
            active = self._field_value(parent_name) in allowed
            lbl.setVisible(active)
            w.setVisible(active)
            lbl.setEnabled(active)
            w.setEnabled(active)
        self._sync_yagi_source_bounds()

    def _on_field_edited(self) -> None:
        if not self._syncing:
            self._refresh_preview()

    def collect_build_args(self) -> tuple[str, float, dict[str, Any]]:
        """Collect typed widget values into ``(template_key, freq_hz, kwargs)``."""
        spec = self._cur_spec
        freq_hz = self.frequency_hz()
        params: dict[str, Any] = {
            "radius_mm": float(self.rad_spin.value()),
            "seg": int(self.seg_spin.value()),
            "zref_ohm": float(self.zref_spin.value()),
        }
        for fs in spec.fields:
            if fs.depends_on is not None:
                parent_name, allowed = fs.depends_on
                if self._field_value(parent_name) not in allowed:
                    continue
            w = self._field_widgets[fs.name]
            if fs.kind == "opt_float":
                v = float(w.value())
                if v > 0.0:
                    params[fs.name] = v
            elif fs.kind == "float":
                params[fs.name] = float(w.value())
            elif fs.kind == "odd_int":
                v = int(w.value())
                params[fs.name] = v if v % 2 == 1 else v + 1
            elif fs.kind == "int":
                params[fs.name] = int(w.value())
            elif fs.kind == "choice":
                params[fs.name] = str(w.currentData())
            elif fs.kind == "bool":
                params[fs.name] = bool(w.isChecked())
            elif fs.kind == "yagi_table":
                tbl = w._table
                els = []
                for r in range(tbl.rowCount()):
                    it_x = tbl.item(r, 0)
                    it_l = tbl.item(r, 1)
                    if it_x is None or it_l is None:
                        continue
                    els.append({
                        "x": float(it_x.text()),
                        "length": float(it_l.text()),
                    })
                params["elements"] = els
            elif fs.kind == "fan_table":
                tbl = w._table
                arms = []
                for r in range(tbl.rowCount()):
                    it_l = tbl.item(r, 0)
                    it_a = tbl.item(r, 1)
                    if it_l is None or it_a is None:
                        continue
                    arms.append({
                        "length": float(it_l.text()),
                        "angle_deg": float(it_a.text()),
                    })
                params["arms"] = arms
        return spec.key, freq_hz, params

    def last_preview_doc(self):
        return self._last_preview_doc

    def last_preview_error(self) -> str:
        return self._last_preview_error

    def _refresh_preview(self) -> None:
        if self._syncing:
            return
        try:
            from ..discretization.segment import discretize_document

            key, freq_hz, params = self.collect_build_args()
            fn = getattr(builders, f"build_{key}")
            doc = fn(freq_hz, **params)
            discretize_document(doc, freq_hz)
            self._last_preview_doc = doc
            self._last_preview_error = ""
            n_w = sum(len(a.wires) for a in doc.antennas)
            lam = C_M_PER_S / freq_hz
            self.preview_lbl.setStyleSheet("")
            self.preview_lbl.setText(
                self._tr["preview_ok"].format(
                    wires=n_w, lam=lam, gnd=doc.ground.mode)
            )
        except Exception as exc:  # noqa: BLE001 — live form preview
            self._last_preview_doc = None
            self._last_preview_error = str(exc)
            self.preview_lbl.setStyleSheet("color: #FF453A;")
            self.preview_lbl.setText(
                self._tr["preview_err"].format(err=str(exc)))
        self.preview_changed.emit()


def BuildAntennaDialog(  # noqa: N802 — unified single gate factory
    win,
    *,
    lang: str = "en",
    palette: dict[str, Any] | None = None,
    initial_kind: str = "dipole",
):
    """Single-gate factory returning the unified Add / Build Antenna wizard."""
    from .element_dialog import AddElementDialog

    return AddElementDialog(
        win, lang=lang, palette=palette, initial_kind=initial_kind
    )
