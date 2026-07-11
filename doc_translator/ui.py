from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

from .catalog import PROVIDER_CATALOG, all_provider_modes
from .config import AppConfig, load_config, save_config
from .pipeline import (
    PipelineOptions,
    TranslationPipeline,
    file_fingerprint,
    format_duration,
    fresh_output_dir,
    provider_config_fingerprint,
)
from .storage import Storage

try:
    from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot
    from PySide6.QtGui import QAction, QDesktopServices
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QFileDialog,
        QFormLayout,
        QFrame,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QListWidget,
        QListWidgetItem,
        QMainWindow,
        QMessageBox,
        QPlainTextEdit,
        QProgressBar,
        QPushButton,
        QSplitter,
        QVBoxLayout,
        QWidget,
    )
    from PySide6.QtCore import QUrl
except ImportError as exc:  # pragma: no cover - depends on optional UI package
    raise SystemExit("PySide6 is not installed. Run: pip install -r requirements.txt") from exc


SUPPORTED_SUFFIXES = {".pdf", ".docx"}


class DropFileList(QListWidget):
    files_changed = Signal()

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.setAlternatingRowColors(True)
        self.setMinimumHeight(220)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        self.add_paths(paths)
        event.acceptProposedAction()

    def add_paths(self, paths: list[Path]) -> None:
        existing = set(self.paths())
        for path in paths:
            if path.suffix.lower() not in SUPPORTED_SUFFIXES:
                continue
            resolved = str(path.resolve())
            if resolved in existing:
                continue
            item = QListWidgetItem(resolved)
            item.setToolTip(resolved)
            self.addItem(item)
            existing.add(resolved)
        self.files_changed.emit()

    def paths(self) -> list[str]:
        return [self.item(i).text() for i in range(self.count())]

    def remove_selected(self) -> None:
        for item in self.selectedItems():
            self.takeItem(self.row(item))
        self.files_changed.emit()


class TranslationWorker(QObject):
    progress = Signal(str, int, int, str)
    job_started = Signal(str, str)
    finished = Signal(list)
    failed = Signal(str)

    def __init__(
        self,
        cfg: AppConfig,
        files: list[Path],
        output_dir: Path,
        cancel_event: threading.Event,
        resume_job_ids: dict[str, str] | None = None,
        options: PipelineOptions | None = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.files = files
        self.output_dir = output_dir
        self.cancel_event = cancel_event
        self.resume_job_ids = resume_job_ids or {}
        self.options = options or PipelineOptions()

    @Slot()
    def run(self) -> None:
        try:
            pipeline = TranslationPipeline(self.cfg, options=self.options)
            results = pipeline.translate_files(
                self.files,
                self.output_dir,
                progress=lambda phase, current, total, message: self.progress.emit(phase, current, total, message),
                cancel_event=self.cancel_event,
                resume_job_ids=self.resume_job_ids,
                job_started=lambda job_id, db_path: self.job_started.emit(job_id, str(db_path)),
            )
            self.finished.emit(results)
        except Exception as exc:  # pragma: no cover - UI boundary
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.cfg = load_config()
        self.thread: QThread | None = None
        self.worker: TranslationWorker | None = None
        self.cancel_event = threading.Event()
        self.last_output_dir: Path | None = None
        self.active_job_id: str | None = None
        self.active_storage_path: Path | None = None
        self._last_event_id = 0
        self.monitor_timer = QTimer(self)
        self.monitor_timer.timeout.connect(self.refresh_monitor)
        self.setWindowTitle("Doc Translator")
        self.resize(1080, 720)
        self._build_actions()
        self._build_ui()
        self._apply_style()
        self._sync_buttons()

    def _build_actions(self) -> None:
        open_output = QAction("Open Output Folder", self)
        open_output.triggered.connect(self.open_output_folder)
        self.addAction(open_output)

    def _build_ui(self) -> None:
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(18, 18, 18, 18)
        root_layout.setSpacing(14)

        header = QLabel("Traductor PDF/DOCX a Espanol")
        header.setObjectName("Header")
        subheader = QLabel("Carga documentos, traduce por lotes y conserva el layout con reportes de QA.")
        subheader.setObjectName("Subheader")
        root_layout.addWidget(header)
        root_layout.addWidget(subheader)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root_layout.addWidget(splitter, 1)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 12, 0)
        left_layout.setSpacing(10)
        files_label = QLabel("Archivos")
        files_label.setObjectName("SectionTitle")
        self.file_list = DropFileList()
        self.file_list.files_changed.connect(self._sync_buttons)
        left_layout.addWidget(files_label)
        left_layout.addWidget(self.file_list, 1)

        file_buttons = QHBoxLayout()
        self.add_files_button = QPushButton("Agregar archivos")
        self.remove_files_button = QPushButton("Quitar seleccionados")
        self.add_files_button.clicked.connect(self.choose_files)
        self.remove_files_button.clicked.connect(self.file_list.remove_selected)
        file_buttons.addWidget(self.add_files_button)
        file_buttons.addWidget(self.remove_files_button)
        left_layout.addLayout(file_buttons)
        splitter.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(12, 0, 0, 0)
        right_layout.setSpacing(14)

        settings_box = QFrame()
        settings_box.setObjectName("Panel")
        settings = QFormLayout(settings_box)
        settings.setContentsMargins(16, 16, 16, 16)
        settings.setSpacing(10)

        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("Selecciona carpeta de salida")
        self.output_edit.textChanged.connect(self._sync_buttons)
        self.output_button = QPushButton("Buscar")
        output_row = QHBoxLayout()
        output_row.addWidget(self.output_edit, 1)
        output_row.addWidget(self.output_button)
        self.output_button.clicked.connect(self.choose_output_dir)
        settings.addRow("Salida", output_row)

        self.provider_combo = QComboBox()
        self.provider_combo.addItems(all_provider_modes())
        self.provider_combo.setCurrentText(self.cfg.provider_mode)
        self.provider_combo.currentTextChanged.connect(self._on_provider_changed)
        settings.addRow("Proveedor", self.provider_combo)

        self.pdf_layout_combo = QComboBox()
        self.pdf_layout_combo.addItem("Fluido (agrega paginas)", "reflow")
        self.pdf_layout_combo.addItem("Fijo (mismas paginas)", "fixed")
        layout_index = self.pdf_layout_combo.findData(self.cfg.pdf_layout_mode)
        self.pdf_layout_combo.setCurrentIndex(max(0, layout_index))
        self.pdf_layout_combo.setToolTip(
            "Fluido conserva la jerarquia tipografica y crea paginas de continuacion cuando el texto crece."
        )
        settings.addRow("Layout PDF", self.pdf_layout_combo)

        self.api_key_edit = QLineEdit(self._provider_api_key(self.cfg.provider_mode))
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText("API key del proveedor seleccionado")
        settings.addRow("API key", self.api_key_edit)

        self.model_edit = QLineEdit(self._provider_model(self.cfg.provider_mode))
        settings.addRow("Modelo", self.model_edit)

        self.local_url_edit = QLineEdit(self.cfg.local_base_url)
        settings.addRow("Local URL", self.local_url_edit)

        self.offline_model_dir_edit = QLineEdit(self.cfg.offline_model_dir)
        settings.addRow("Offline model", self.offline_model_dir_edit)

        self.offline_tokenizer_edit = QLineEdit(self.cfg.offline_tokenizer)
        settings.addRow("Tokenizer", self.offline_tokenizer_edit)

        self.source_language_edit = QLineEdit(self.cfg.source_language)
        settings.addRow("Source lang", self.source_language_edit)

        self.offline_target_language_edit = QLineEdit(self.cfg.offline_target_language)
        settings.addRow("Target lang", self.offline_target_language_edit)

        offline_runtime_row = QHBoxLayout()
        self.offline_device_combo = QComboBox()
        self.offline_device_combo.addItems(["auto", "cuda", "cpu"])
        self.offline_device_combo.setCurrentText(self.cfg.offline_device)
        self.offline_compute_type_edit = QLineEdit(self.cfg.offline_compute_type)
        offline_runtime_row.addWidget(self.offline_device_combo)
        offline_runtime_row.addWidget(self.offline_compute_type_edit)
        settings.addRow("Offline runtime", offline_runtime_row)

        self.save_config_check = QCheckBox("Guardar configuracion local")
        self.save_config_check.setChecked(True)
        settings.addRow("", self.save_config_check)

        self.fresh_translation_check = QCheckBox("Traducir desde cero, sin cache ni reanudacion")
        self.fresh_translation_check.setToolTip("Crea una carpeta fresh nueva, no retoma jobs y no lee translation_cache.")
        settings.addRow("", self.fresh_translation_check)
        right_layout.addWidget(settings_box)

        status_box = QFrame()
        status_box.setObjectName("Panel")
        status_layout = QVBoxLayout(status_box)
        status_layout.setContentsMargins(16, 16, 16, 16)
        status_layout.setSpacing(10)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.phase_progress = QProgressBar()
        self.phase_progress.setRange(0, 100)
        self.status_label = QLabel("Listo")
        self.status_label.setWordWrap(True)
        self.monitor_labels: dict[str, QLabel] = {}
        monitor_form = QFormLayout()
        monitor_form.setSpacing(6)
        for key, label in [
            ("phase", "Fase"),
            ("segments", "Segmentos"),
            ("batches", "Batches"),
            ("eta", "Tiempo"),
            ("retry", "Reintentos"),
            ("error", "Ultimo error"),
        ]:
            value = QLabel("-")
            value.setWordWrap(True)
            self.monitor_labels[key] = value
            monitor_form.addRow(label, value)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        status_layout.addWidget(self.status_label)
        status_layout.addWidget(QLabel("Progreso global"))
        status_layout.addWidget(self.progress)
        status_layout.addWidget(QLabel("Progreso de fase"))
        status_layout.addWidget(self.phase_progress)
        status_layout.addLayout(monitor_form)
        status_layout.addWidget(self.log, 1)
        right_layout.addWidget(status_box, 1)

        action_row = QHBoxLayout()
        self.start_button = QPushButton("Traducir")
        self.cancel_button = QPushButton("Pausar")
        self.open_output_button = QPushButton("Abrir salida")
        self.start_button.setObjectName("PrimaryButton")
        self.cancel_button.setEnabled(False)
        self.start_button.clicked.connect(self.start_translation)
        self.cancel_button.clicked.connect(self.cancel_translation)
        self.open_output_button.clicked.connect(self.open_output_folder)
        action_row.addWidget(self.start_button)
        action_row.addWidget(self.cancel_button)
        action_row.addWidget(self.open_output_button)
        right_layout.addLayout(action_row)

        splitter.addWidget(right)
        splitter.setSizes([480, 600])
        self.setCentralWidget(root)

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QWidget {
              font-family: "Segoe UI", Arial, sans-serif;
              font-size: 13px;
              color: #172033;
              background: #f6f7f9;
            }
            QLabel#Header {
              font-size: 24px;
              font-weight: 700;
              color: #101828;
            }
            QLabel#Subheader {
              color: #526071;
            }
            QLabel#SectionTitle {
              font-size: 15px;
              font-weight: 650;
              color: #1f2937;
            }
            QFrame#Panel {
              background: #ffffff;
              border: 1px solid #d8dde6;
              border-radius: 8px;
            }
            QListWidget, QPlainTextEdit, QLineEdit, QComboBox {
              background: #ffffff;
              border: 1px solid #cfd6e2;
              border-radius: 6px;
              padding: 7px;
              selection-background-color: #c7d7fe;
            }
            QPushButton {
              background: #ffffff;
              border: 1px solid #b8c2d0;
              border-radius: 6px;
              padding: 8px 12px;
              min-height: 28px;
            }
            QPushButton:hover {
              background: #eef3fb;
            }
            QPushButton:disabled {
              color: #8b95a5;
              background: #eef1f5;
            }
            QPushButton#PrimaryButton {
              color: #ffffff;
              background: #2457c5;
              border-color: #2457c5;
              font-weight: 650;
            }
            QPushButton#PrimaryButton:hover {
              background: #1d4eb8;
            }
            QProgressBar {
              background: #e8edf4;
              border: 1px solid #cfd6e2;
              border-radius: 6px;
              height: 18px;
              text-align: center;
            }
            QProgressBar::chunk {
              background: #2457c5;
              border-radius: 5px;
            }
            """
        )

    @Slot()
    def choose_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Seleccionar documentos",
            "",
            "Documentos (*.pdf *.docx)",
        )
        self.file_list.add_paths([Path(file) for file in files])

    @Slot()
    def choose_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Seleccionar carpeta de salida")
        if folder:
            self.output_edit.setText(folder)
            self.last_output_dir = Path(folder)
            self._sync_buttons()

    def _provider_api_key(self, provider: str) -> str:
        key = self.cfg.api_keys.get(provider, "")
        if not key and provider == "deepseek":
            key = self.cfg.deepseek_api_key
        return key

    def _provider_model(self, provider: str) -> str:
        override = self.cfg.model_overrides.get(provider, "")
        if override:
            return override
        spec = PROVIDER_CATALOG.get(provider)
        if spec:
            return spec.default_model
        if provider == "local":
            return self.cfg.local_model
        return ""

    @Slot(str)
    def _on_provider_changed(self, provider: str) -> None:
        self.api_key_edit.setText(self._provider_api_key(provider))
        self.model_edit.setText(self._provider_model(provider))

    def _store_provider_credentials(self, provider: str, api_key: str, model: str) -> None:
        if provider in PROVIDER_CATALOG:
            if api_key:
                self.cfg.api_keys[provider] = api_key
            if model:
                self.cfg.model_overrides[provider] = model
            if provider == "deepseek":
                if api_key:
                    self.cfg.deepseek_api_key = api_key
                if model:
                    self.cfg.deepseek_model = model
        elif provider == "local" and model:
            self.cfg.local_model = model

    @Slot()
    def start_translation(self) -> None:
        files = [Path(path) for path in self.file_list.paths()]
        output_text = self.output_edit.text().strip()
        if not files:
            QMessageBox.warning(self, "Faltan archivos", "Agrega al menos un PDF o DOCX.")
            return
        if not output_text:
            QMessageBox.warning(self, "Falta salida", "Selecciona una carpeta de salida.")
            return

        provider = self.provider_combo.currentText()
        self.cfg.provider_mode = provider
        self.cfg.pdf_layout_mode = self.pdf_layout_combo.currentData()
        self._store_provider_credentials(
            provider,
            self.api_key_edit.text().strip(),
            self.model_edit.text().strip(),
        )
        self.cfg.local_base_url = self.local_url_edit.text().strip() or self.cfg.local_base_url
        self.cfg.offline_model_dir = self.offline_model_dir_edit.text().strip() or self.cfg.offline_model_dir
        self.cfg.offline_tokenizer = self.offline_tokenizer_edit.text().strip() or self.cfg.offline_tokenizer
        self.cfg.source_language = self.source_language_edit.text().strip() or self.cfg.source_language
        self.cfg.offline_target_language = (
            self.offline_target_language_edit.text().strip() or self.cfg.offline_target_language
        )
        self.cfg.offline_device = self.offline_device_combo.currentText()
        self.cfg.offline_compute_type = self.offline_compute_type_edit.text().strip() or self.cfg.offline_compute_type
        if self.save_config_check.isChecked():
            save_config(self.cfg)

        fresh_mode = self.fresh_translation_check.isChecked()
        output_dir = Path(output_text)
        if fresh_mode:
            output_dir = fresh_output_dir(output_dir, files)
            resume_job_ids = {}
        else:
            resume_job_ids = self._resolve_resume_jobs(files, output_dir)
        pipeline_options = PipelineOptions(
            use_cache=not fresh_mode,
            write_cache=True,
            fresh=fresh_mode,
        )
        self.cancel_event.clear()
        self.thread = QThread()
        self.worker = TranslationWorker(
            self.cfg,
            files,
            output_dir,
            self.cancel_event,
            resume_job_ids,
            pipeline_options,
        )
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.job_started.connect(self.on_job_started)
        self.worker.progress.connect(self.on_progress)
        self.worker.finished.connect(self.on_finished)
        self.worker.failed.connect(self.on_failed)
        self.worker.finished.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.thread.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.finished.connect(self._thread_done)
        self.start_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.progress.setValue(0)
        self.phase_progress.setValue(0)
        self._reset_monitor_labels()
        self.log.clear()
        self.log.appendPlainText("Iniciando traduccion...")
        if fresh_mode:
            self.log.appendPlainText(f"Modo fresh: {output_dir}")
        self.thread.start()

    @Slot()
    def cancel_translation(self) -> None:
        self.cancel_event.set()
        self.cancel_button.setEnabled(False)
        self.status_label.setText("Pausando despues del lote actual...")

    @Slot(str, str)
    def on_job_started(self, job_id: str, storage_path: str) -> None:
        self.active_job_id = job_id
        self.active_storage_path = Path(storage_path)
        self._last_event_id = 0
        self.monitor_timer.start(1000)
        self.log.appendPlainText(f"Job: {job_id}")

    @Slot(str, int, int, str)
    def on_progress(self, _phase: str, current: int, total: int, message: str) -> None:
        pct = int((current / total) * 100) if total else 0
        self.progress.setValue(max(0, min(100, pct)))
        self.status_label.setText(message)
        self.log.appendPlainText(message)

    @Slot()
    def refresh_monitor(self) -> None:
        if not self.active_job_id or not self.active_storage_path or not self.active_storage_path.exists():
            return
        storage = Storage(self.active_storage_path)
        try:
            progress = storage.load_progress(self.active_job_id)
            if progress:
                self._render_progress(progress)
            events = storage.load_events(self.active_job_id, after_id=self._last_event_id, limit=100)
            for event in events:
                self._last_event_id = max(self._last_event_id, int(event["id"]))
                self.log.appendPlainText(
                    f"[{event['level']}] {event['phase']} / {event['event_type']}: {event['message']}"
                )
        finally:
            storage.close()

    @Slot(list)
    def on_finished(self, results: list) -> None:
        self.refresh_monitor()
        self.monitor_timer.stop()
        self.progress.setValue(100)
        self.status_label.setText("Terminado")
        for result in results:
            self.log.appendPlainText(f"{result.status}: {result.output_path or result.qa_report_path}")
            for warning in result.warnings:
                self.log.appendPlainText(f"Advertencia: {warning}")
        if results:
            output = next((r.output_path for r in results if r.output_path), None)
            if output:
                self.last_output_dir = Path(output).parent

    @Slot(str)
    def on_failed(self, message: str) -> None:
        self.refresh_monitor()
        self.monitor_timer.stop()
        self.status_label.setText("Error")
        self.log.appendPlainText(message)
        QMessageBox.critical(self, "Error", message)

    @Slot()
    def _thread_done(self) -> None:
        self.start_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self._sync_buttons()

    @Slot()
    def open_output_folder(self) -> None:
        folder = self.last_output_dir or (Path(self.output_edit.text()) if self.output_edit.text().strip() else None)
        if folder and folder.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _sync_buttons(self) -> None:
        running = self.thread is not None and self.thread.isRunning()
        has_files = self.file_list.count() > 0
        has_output = bool(self.output_edit.text().strip())
        self.start_button.setEnabled(has_files and has_output and not running)
        self.remove_files_button.setEnabled(has_files and not running)

    def _render_progress(self, progress: dict) -> None:
        self.progress.setValue(max(0, min(100, int(round(progress["percent_global"])))))
        self.phase_progress.setValue(max(0, min(100, int(round(progress["percent_phase"])))))
        self.status_label.setText(progress["current_step"])
        self.monitor_labels["phase"].setText(
            f"{progress['phase']} | global {progress['percent_global']:.1f}% | fase {progress['percent_phase']:.1f}%"
        )
        self.monitor_labels["segments"].setText(
            f"{progress['segments_done']}/{progress['segments_total']} "
            f"(faltan {progress['segments_pending']}, fallidos {progress['segments_failed']})"
        )
        self.monitor_labels["batches"].setText(
            f"{progress['batches_done']}/{progress['batches_total']} "
            f"(actual {progress['batch_current']}, faltan {progress['batches_pending']}, "
            f"fallidos {progress['batches_failed']})"
        )
        eta = format_duration(progress["eta_seconds"]) if progress["eta_seconds"] is not None else "?"
        self.monitor_labels["eta"].setText(
            f"transcurrido {format_duration(progress['elapsed_seconds'])} | ETA {eta}"
        )
        self.monitor_labels["retry"].setText(
            f"API calls {progress['api_calls']} | reintentos {progress['retry_count']} | cache {progress['cache_hits']}"
        )
        error = progress["last_error"] or "-"
        if progress["next_retry_at"]:
            error = f"{error} | proximo retry {progress['next_retry_at']}"
        self.monitor_labels["error"].setText(error)

    def _reset_monitor_labels(self) -> None:
        for label in self.monitor_labels.values():
            label.setText("-")

    def _resolve_resume_jobs(self, files: list[Path], output_dir: Path) -> dict[str, str]:
        storage_path = output_dir.resolve() / ".doc_translator_jobs" / "jobs.sqlite"
        if not storage_path.exists():
            return {}
        pipeline = TranslationPipeline(self.cfg)
        provider = pipeline.build_provider()
        config_fp = provider_config_fingerprint(self.cfg, provider, PipelineOptions())
        storage = Storage(storage_path)
        resume_job_ids: dict[str, str] = {}
        try:
            storage.mark_stale_jobs()
            for file in files:
                try:
                    input_fp = file_fingerprint(file)
                except OSError:
                    continue
                matches = storage.find_resumable_jobs(input_fp, self.cfg.provider_mode, config_fp, limit=1)
                if not matches:
                    continue
                match = matches[0]
                choice = self._ask_resume_choice(file, match)
                if choice == "resume":
                    resume_job_ids[str(file.resolve())] = match["id"]
                elif choice == "archive":
                    storage.update_job_status(match["id"], "archived")
                    storage.record_event(match["id"], "archived", "warning", "job_archived", "Job archived from UI.")
        finally:
            storage.close()
        return resume_job_ids

    def _ask_resume_choice(self, file: Path, job_row: dict) -> str:
        segments_done = job_row.get("segments_done") or 0
        segments_total = job_row.get("segments_total") or 0
        batches_done = job_row.get("batches_done") or 0
        batches_total = job_row.get("batches_total") or 0
        percent = job_row.get("percent_global") or 0
        last_error = job_row.get("last_error") or "Sin ultimo error registrado."

        box = QMessageBox(self)
        box.setWindowTitle("Job incompleto detectado")
        box.setText(f"Hay una traduccion incompleta para:\n{file.name}")
        box.setInformativeText(
            f"Job: {job_row['id']}\n"
            f"Estado: {job_row['status']} | Avance: {percent:.1f}%\n"
            f"Segmentos: {segments_done}/{segments_total} | Batches: {batches_done}/{batches_total}\n"
            f"Ultimo error: {last_error}"
        )
        resume_button = box.addButton("Retomar", QMessageBox.ButtonRole.AcceptRole)
        restart_button = box.addButton("Reiniciar", QMessageBox.ButtonRole.DestructiveRole)
        archive_button = box.addButton("Archivar", QMessageBox.ButtonRole.ActionRole)
        box.setDefaultButton(resume_button)
        box.exec()
        clicked = box.clickedButton()
        if clicked == resume_button:
            return "resume"
        if clicked == archive_button:
            return "archive"
        if clicked == restart_button:
            return "restart"
        return "restart"

    def closeEvent(self, event) -> None:
        self.monitor_timer.stop()
        self.cancel_event.set()
        if self.thread and self.thread.isRunning():
            self.thread.quit()
            self.thread.wait(3000)
        event.accept()


def main() -> int:
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
