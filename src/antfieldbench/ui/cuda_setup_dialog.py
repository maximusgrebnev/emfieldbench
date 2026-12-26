"""Startup & Settings CUDA setup dialog for portable Windows/Linux builds.

Shown automatically on startup (unless suppressed) when an NVIDIA GPU is
detected on Windows or Linux, yet CUDA acceleration is not active (e.g., the
small ``-HostCuda`` portable executable on a machine without NVIDIA CUDA 12
Toolkit installed yet). Offers 1-click ``winget`` installation on Windows or
opening NVIDIA's official CUDA Toolkit download page in the default browser.
"""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..solver.gpu_dense import (
    CUDA_DOWNLOAD_URL,
    WINGET_CUDA_ID,
    cuda_setup_diagnosis,
    trigger_cuda_install,
)
from .theme import DARK_PALETTE, build_qss

_STRINGS: dict[str, dict[str, str]] = {
    "en": {
        "title": "NVIDIA CUDA GPU Setup",
        "headline_gpu": "NVIDIA GPU detected: {gpu}",
        "headline_generic": "NVIDIA GPU detected — CUDA Toolkit not ready",
        "body_host_cuda_missing": (
            "AntFieldBench includes CuPy support for [GPU] Dense MoM — CUDA "
            "(FP64), but NVIDIA CUDA Toolkit 12 is not installed on this PC.\n\n"
            "Install NVIDIA CUDA Toolkit 12 to unlock full FP64 GPU acceleration "
            "for large wire arrays and 3D surfaces, then restart AntFieldBench."
        ),
        "body_host_cuda_present_err": (
            "An NVIDIA GPU and CUDA Toolkit ({path}) were found, but the CUDA "
            "runtime could not initialize. Updating NVIDIA GPU drivers or "
            "reinstalling CUDA Toolkit 12 usually resolves this."
        ),
        "body_cpu_only_missing_toolkit": (
            "Your PC has an NVIDIA GPU, but this portable build is CPU-only "
            "and NVIDIA CUDA Toolkit 12 was not found.\n\n"
            "To use [GPU] Dense MoM — CUDA (FP64), install NVIDIA CUDA Toolkit 12 "
            "and use the CUDA-enabled portable build (or install "
            "antfieldbench[gpu])."
        ),
        "body_cpu_only_has_toolkit": (
            "Your PC has an NVIDIA GPU and CUDA Toolkit 12 ({path}), but this "
            "lightweight portable build does not include CuPy.\n\n"
            "Switch to the CUDA-enabled portable build (-HostCuda or -BundleCuda) "
            "or install antfieldbench[gpu] to enable GPU acceleration."
        ),
        "body_ready": (
            "CUDA GPU acceleration is active on {gpu}. You can select "
            "[GPU] Dense MoM — CUDA (FP64) in Solve / Sweep or Settings."
        ),
        "btn_install_winget": "Install CUDA 12 (winget)",
        "btn_download": "Download CUDA Toolkit…",
        "btn_continue": "Continue with CPU",
        "btn_close": "Close",
        "chk_dont_ask": "Don't show this prompt on startup again",
        "status_winget_started": (
            "Started Windows installer terminal ({cmd}). Finish the CUDA "
            "installation and restart AntFieldBench."
        ),
        "status_browser_opened": (
            "Opened {url} in your browser. After installing CUDA Toolkit 12, "
            "restart AntFieldBench."
        ),
    },
    "ru": {
        "title": "Настройка NVIDIA CUDA GPU",
        "headline_gpu": "Обнаружена видеокарта NVIDIA: {gpu}",
        "headline_generic": "Обнаружена видеокарта NVIDIA — CUDA Toolkit не установлен",
        "body_host_cuda_missing": (
            "В AntFieldBench уже включена поддержка CuPy для решателя "
            "[GPU] Dense MoM — CUDA (FP64), но на этом ПК не найден "
            "NVIDIA CUDA Toolkit 12.\n\n"
            "Установите NVIDIA CUDA Toolkit 12 для ускорения расчёта крупных "
            "решёток и 3D-поверхностей на GPU в FP64, затем перезапустите "
            "AntFieldBench."
        ),
        "body_host_cuda_present_err": (
            "Обнаружена видеокарта NVIDIA и CUDA Toolkit ({path}), но "
            "инициализировать CUDA не удалось. Обычно помогает обновление "
            "драйвера NVIDIA или переустановка CUDA Toolkit 12."
        ),
        "body_cpu_only_missing_toolkit": (
            "На этом ПК есть видеокарта NVIDIA, но текущая портативная сборка "
            "собрана только для CPU, и NVIDIA CUDA Toolkit 12 не найден.\n\n"
            "Чтобы включить [GPU] Dense MoM — CUDA (FP64), установите "
            "NVIDIA CUDA Toolkit 12 и используйте сборку с поддержкой CUDA "
            "(или установите antfieldbench[gpu])."
        ),
        "body_cpu_only_has_toolkit": (
            "На этом ПК есть видеокарта NVIDIA и CUDA Toolkit 12 ({path}), но "
            "в эту облегчённую сборку не включён CuPy.\n\n"
            "Используйте портативную сборку с поддержкой CUDA (-HostCuda или "
            "-BundleCuda) либо установите antfieldbench[gpu]."
        ),
        "body_ready": (
            "Ускорение на GPU NVIDIA CUDA активно ({gpu}). Вы можете выбрать "
            "[GPU] Dense MoM — CUDA (FP64) в разделе «Расчёт» или в Настройках."
        ),
        "btn_install_winget": "Установить CUDA 12 (winget)",
        "btn_download": "Скачать CUDA Toolkit…",
        "btn_continue": "Продолжить на CPU",
        "btn_close": "Закрыть",
        "chk_dont_ask": "Больше не показывать при запуске",
        "status_winget_started": (
            "Запущено окно установки ({cmd}). Завершите установку CUDA "
            "и перезапустите AntFieldBench."
        ),
        "status_browser_opened": (
            "Открыта страница {url} в браузере. После установки CUDA Toolkit 12 "
            "перезапустите AntFieldBench."
        ),
    },
}


class CudaSetupDialog(QDialog):
    """Guided NVIDIA CUDA setup prompt shown on startup or from Settings."""

    def __init__(
        self,
        diagnosis: dict[str, Any] | None = None,
        *,
        palette: dict[str, Any] | None = None,
        lang: str = "en",
        parent: QWidget | None = None,
        show_dont_ask: bool = True,
    ) -> None:
        super().__init__(parent)
        self._lang = lang if lang in _STRINGS else "en"
        self._pal = palette or DARK_PALETTE
        self._diag = dict(diagnosis) if diagnosis is not None else cuda_setup_diagnosis()
        self.last_action: tuple[str, str] | None = None

        self.setWindowTitle(self._tr("title"))
        self.setMinimumWidth(520)
        self.resize(560, 290)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        card = QFrame(self)
        card.setObjectName("SettingsCard")
        c_lay = QVBoxLayout(card)
        c_lay.setContentsMargins(14, 12, 14, 12)
        c_lay.setSpacing(8)

        gpu_name = self._diag.get("gpu_name")
        headline = (
            self._tr("headline_gpu").format(gpu=gpu_name)
            if gpu_name
            else self._tr("headline_generic")
        )
        self.lbl_headline = QLabel(headline, card)
        self.lbl_headline.setObjectName("SettingsTitle")
        self.lbl_headline.setWordWrap(True)
        c_lay.addWidget(self.lbl_headline)

        self.lbl_body = QLabel(self._compose_body(), card)
        self.lbl_body.setObjectName("SettingsDesc")
        self.lbl_body.setWordWrap(True)
        c_lay.addWidget(self.lbl_body)

        self.lbl_status = QLabel("", card)
        self.lbl_status.setObjectName("SettingsDesc")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.hide()
        c_lay.addWidget(self.lbl_status)

        root.addWidget(card)

        self.chk_dont_ask = QCheckBox(self._tr("chk_dont_ask"), self)
        self.chk_dont_ask.setVisible(bool(show_dont_ask))
        root.addWidget(self.chk_dont_ask)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)

        cuda_ok = bool(self._diag.get("cuda_available"))
        winget_ok = bool(self._diag.get("winget_available"))
        needs_tk = bool(self._diag.get("needs_cuda_toolkit"))

        self.btn_install_winget = QPushButton(self._tr("btn_install_winget"), self)
        self.btn_install_winget.setObjectName("PrimaryButton")
        self.btn_install_winget.setAutoDefault(False)
        self.btn_install_winget.clicked.connect(self._on_install_winget)
        self.btn_install_winget.setVisible(not cuda_ok and winget_ok and needs_tk)
        btn_row.addWidget(self.btn_install_winget)

        self.btn_download = QPushButton(self._tr("btn_download"), self)
        self.btn_download.setObjectName(
            "ToolButton" if self.btn_install_winget.isVisible() else "PrimaryButton"
        )
        self.btn_download.setAutoDefault(False)
        self.btn_download.clicked.connect(self._on_open_download)
        self.btn_download.setVisible(not cuda_ok)
        btn_row.addWidget(self.btn_download)

        btn_row.addStretch(1)

        close_lbl = self._tr("btn_close") if cuda_ok else self._tr("btn_continue")
        self.btn_continue = QPushButton(close_lbl, self)
        self.btn_continue.setObjectName("ToolButton")
        self.btn_continue.setAutoDefault(False)
        self.btn_continue.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_continue)

        root.addLayout(btn_row)
        self.setStyleSheet(build_qss(self._pal))

    def _tr(self, key: str) -> str:
        return _STRINGS.get(self._lang, _STRINGS["en"]).get(key, key)

    def _compose_body(self) -> str:
        if self._diag.get("cuda_available"):
            gpu = self._diag.get("gpu_name") or "NVIDIA CUDA GPU"
            return self._tr("body_ready").format(gpu=gpu)
        cupy_ok = bool(self._diag.get("cupy_installed"))
        host_path = self._diag.get("host_cuda_path")
        if cupy_ok:
            if host_path:
                return self._tr("body_host_cuda_present_err").format(path=host_path)
            return self._tr("body_host_cuda_missing")
        if host_path:
            return self._tr("body_cpu_only_has_toolkit").format(path=host_path)
        return self._tr("body_cpu_only_missing_toolkit")

    @property
    def dont_show_again(self) -> bool:
        return bool(self.chk_dont_ask.isChecked())

    def _on_install_winget(self) -> None:
        action, detail = trigger_cuda_install(launch_winget=True)
        self.last_action = (action, detail)
        if action == "winget":
            self.lbl_status.setText(
                self._tr("status_winget_started").format(
                    cmd=f"winget install --id {WINGET_CUDA_ID}"
                )
            )
        else:
            self.lbl_status.setText(
                self._tr("status_browser_opened").format(url=CUDA_DOWNLOAD_URL)
            )
        self.lbl_status.show()

    def _on_open_download(self) -> None:
        opened = QDesktopServices.openUrl(QUrl(CUDA_DOWNLOAD_URL))
        if not opened:
            trigger_cuda_install(launch_winget=False)
        self.last_action = ("browser", CUDA_DOWNLOAD_URL)
        self.lbl_status.setText(
            self._tr("status_browser_opened").format(url=CUDA_DOWNLOAD_URL)
        )
        self.lbl_status.show()
