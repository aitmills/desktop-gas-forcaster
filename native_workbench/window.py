"""Qt Widgets application shell and responsive forecast execution."""

import sys
from pathlib import Path

from PyQt6.QtCore import Qt, QThread, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QColor, QDesktopServices, QPalette
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QMainWindow,
    QMessageBox, QProgressBar, QSplitter, QTabWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from model_runner import provider_status

from .forecast import ADAPTERS, BUILTINS, CATALOG, MINIMUM_HISTORY, benchmark, profile, recommendation
from .operations_ui import Operations
from .pages import DataPage, EventsPage, ScenarioPage, WeatherPage, button, title
from .widgets import RunView, label, number, populate, table
from .workspace import DATA, load_run, run_history, save_run

VERSION = "0.8.0-preview"


class BackgroundTask(QThread):
    progress = pyqtSignal(str)
    success = pyqtSignal(object)
    failure = pyqtSignal(str)

    def __init__(self, operation, parent):
        super().__init__(parent)
        self.operation = operation

    def run(self):
        try:
            self.success.emit(self.operation(self.progress.emit))
        except Exception as error:
            self.failure.emit(str(error))


class HistoryPage(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.addWidget(title("Forecast runs"))
        actions = QHBoxLayout()
        actions.addWidget(button("Refresh", self.refresh))
        actions.addWidget(button("Open saved run", self.open_selected, primary=True))
        actions.addWidget(button("Open manifest…", self.open_manifest))
        actions.addWidget(button("Open data folder", self.open_folder))
        actions.addStretch()
        layout.addLayout(actions)
        self.history = table(["Created (UTC)", "Dataset", "Models"], stretch=1)
        self.history.setMinimumHeight(100)
        self.history.cellDoubleClicked.connect(lambda *_: self.open_selected())
        self.view = RunView()
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.history)
        splitter.addWidget(self.view)
        splitter.setSizes([145, 500])
        layout.addWidget(splitter, 1)
        self.refresh()

    def refresh(self):
        self.entries = run_history()
        populate(self.history, [(stamp.replace("T", " ")[:19], name, count) for _, stamp, name, count in self.entries])
        if self.entries:
            self.history.selectRow(0)

    def open_selected(self):
        row = self.history.currentRow()
        if row >= 0:
            self.load(self.entries[row][0])

    def open_manifest(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open forecast run manifest", str(DATA), "JSON manifests (*.json)")
        if path:
            self.load(Path(path))

    def open_folder(self):
        try:
            DATA.mkdir(parents=True, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(DATA)))
        except OSError as error:
            QMessageBox.warning(self, "Could not open data folder", str(error))

    def load(self, path):
        try:
            manifest = load_run(path)
            self.view.set_runs(manifest["runs"], manifest.get("dataset", {}).get("name", "Saved run"))
        except Exception as error:
            QMessageBox.warning(self, "Could not load saved run", str(error))


class ModelLab(QWidget):
    saved = pyqtSignal()
    busy = pyqtSignal(bool)
    results = pyqtSignal(list)

    def __init__(self):
        super().__init__()
        self.available = set(BUILTINS)
        self.packages_checked = False
        self.records, self.name, self.summary = [], "", {}
        self.selected = set()
        self.worker = None
        self.probe = None
        layout = QVBoxLayout(self)
        layout.addWidget(title("Model Lab"))
        self.active = label()
        layout.addWidget(self.active)
        self.recommendation = label()
        layout.addWidget(self.recommendation)
        self.schedule = QCheckBox("Use event schedules known at forecast time")
        layout.addWidget(self.schedule)
        layout.addWidget(label("The backtest uses recorded weather as a proxy for day-ahead weather forecasts. Scores cover up to 30 days."))
        controls = QHBoxLayout()
        self.family = QComboBox()
        self.family.addItems(["All models", "Runnable models", *sorted({item[1] for item in CATALOG.values()})])
        self.family.currentTextChanged.connect(self.catalogue)
        controls.addWidget(self.family)
        self.recommend_button = button("Select recommended", self.select_recommended)
        controls.addWidget(self.recommend_button)
        controls.addStretch(1)
        self.run_button = button("Run selected models", self.run, primary=True)
        controls.addWidget(self.run_button)
        layout.addLayout(controls)
        self.message = label()
        layout.addWidget(self.message)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        layout.addWidget(self.progress)
        self.models = table(["Select model", "Family", "Provider", "Availability"], stretch=0)
        self.models.setMinimumHeight(120)
        self.models.itemChanged.connect(self.change_selection)
        self.view = RunView()
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.models)
        split.addWidget(self.view)
        split.setSizes([185, 490])
        layout.addWidget(split, 1)

    def start_probe(self):
        self.probe = BackgroundTask(lambda _: provider_status(), self)
        self.probe.success.connect(self.provider_ready)
        self.probe.failure.connect(self.provider_failed)
        self.probe.start()

    def provider_failed(self, message):
        self.packages_checked = True
        self.catalogue()
        self.update_recommendation()
        self.message.setText(f"Packaged model check failed: {message}")

    def provider_ready(self, status):
        self.packages_checked = True
        self.available.update(status["availableIds"])
        if self.worker is None and not self.view.runs:
            self.select_recommended()
        else:
            self.catalogue()
        self.update_recommendation()

    def set_dataset(self, name, records):
        self.name, self.records, self.summary = name, records, profile(records)
        self.schedule.setChecked(False)
        self.schedule.setEnabled(self.summary["hasEventState"])
        self.view.set_runs([])
        self.active.setText(f"{name}  •  {len(records):,} observations  •  "
                            f"{number(self.summary['intervalHours'], 2, ' h')} median interval")
        self.message.clear()
        self.select_recommended()
        self.update_recommendation()

    def eligible(self, model):
        return (model in self.available and self.summary.get("hourly") and
                len(self.records) >= MINIMUM_HISTORY[model] + 24)

    def ranked(self):
        return sorted((model for model in CATALOG if self.eligible(model)),
                      key=lambda model: recommendation(model, self.summary)[0], reverse=True)

    def update_recommendation(self):
        ranked = self.ranked()
        if ranked:
            champion = ranked[0]
            _, reason = recommendation(champion, self.summary)
            tail = " • Checking packaged models…" if not self.packages_checked else f" • {len(self.available)} offline models available"
            message = f"Suggested starting model: {CATALOG[champion][0]}. {reason}.{tail}"
        elif not self.summary.get("hourly"):
            message = "Model Lab needs a single series with continuous hourly timestamps. Check for duplicate or missing hours."
        else:
            message = "At least 48 hourly observations are needed for a day-ahead benchmark."
        self.recommendation.setText(message)

    def select_recommended(self):
        ranked = self.ranked()
        suggested = ranked[:3]
        if "seasonal-naive-168" in ranked:
            suggested.append("seasonal-naive-168")
        self.selected = set(suggested)
        self.catalogue()

    def catalogue(self):
        family = self.family.currentText()
        models = sorted(CATALOG, key=lambda model: (not self.eligible(model), -recommendation(model, self.summary)[0])
                        if self.summary else (True, 0))
        if family == "Runnable models":
            models = [model for model in models if model in self.available]
        elif family != "All models":
            models = [model for model in models if CATALOG[model][1] == family]
        self.models.blockSignals(True)
        self.models.clearContents()
        self.models.setRowCount(len(models))
        for row, model in enumerate(models):
            name, category, provider = CATALOG[model]
            item = QTableWidgetItem(name)
            item.setData(Qt.ItemDataRole.UserRole, model)
            if self.eligible(model):
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if model in self.selected else Qt.CheckState.Unchecked)
                status = "Runnable"
            elif model == "timesfm-3":
                status = "License-gated adapter"
            elif model in ADAPTERS:
                status = "Adapter required"
            elif model not in self.available:
                status = "Provider unavailable" if self.packages_checked else "Checking provider…"
            else:
                status = "More hourly data needed"
            self.models.setItem(row, 0, item)
            for column, value in enumerate((category, provider, status), 1):
                self.models.setItem(row, column, QTableWidgetItem(value))
        self.models.blockSignals(False)
        self.update_controls()

    def change_selection(self, item):
        model = item.data(Qt.ItemDataRole.UserRole)
        if item.column() == 0 and model and self.eligible(model):
            if item.checkState() == Qt.CheckState.Checked:
                self.selected.add(model)
            else:
                self.selected.discard(model)
            self.update_controls()

    def update_controls(self):
        active = self.worker is not None
        self.run_button.setEnabled(bool(self.selected) and not active)
        self.run_button.setText(f"Run selected models ({len(self.selected)})")
        self.recommend_button.setEnabled(bool(self.ranked()) and not active)
        self.models.setEnabled(not active)

    def run(self):
        selection = [model for model in self.ranked() if model in self.selected]
        if self.worker is not None or not selection:
            return
        dataset = {"name": self.name, **self.summary, "knownEventSchedule": self.schedule.isChecked()}
        records = self.records

        def operation(progress):
            runs, errors = benchmark(records, selection, dataset["knownEventSchedule"], progress)
            saved = None
            if runs:
                progress("Saving local forecast run…")
                try:
                    saved = save_run(dataset, runs)
                except Exception as error:
                    errors.append(f"Could not save the run: {error}")
            return dataset["name"], runs, errors, saved

        self.worker = BackgroundTask(operation, self)
        self.worker.progress.connect(self.message.setText)
        self.worker.success.connect(self.completed)
        self.worker.failure.connect(self.message.setText)
        self.worker.finished.connect(self.finished)
        self.progress.show()
        self.update_controls()
        self.busy.emit(True)
        self.worker.start()

    def completed(self, outcome):
        name, runs, errors, saved = outcome
        self.view.set_runs(runs, name, "Saved locally as JSON and Parquet." if saved else "")
        self.results.emit(runs)
        self.message.setText("\n".join(errors) if errors else f"Completed {len(runs)} model(s).")
        if saved:
            self.saved.emit()

    def finished(self):
        self.worker.deleteLater()
        self.worker = None
        self.progress.hide()
        self.update_controls()
        self.busy.emit(False)


class MainWindow(QMainWindow):
    def __init__(self, auto_refresh=True):
        super().__init__()
        self.setWindowTitle("Unified Demand Workbench")
        self.resize(1260, 890)
        self.setMinimumSize(760, 590)
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self.data, self.scenarios = DataPage(), ScenarioPage()
        self.models, self.events, self.history = ModelLab(), EventsPage(), HistoryPage()
        self.weather = WeatherPage(BackgroundTask, DATA / "weather")
        self.operations = Operations(BackgroundTask, DATA)
        self.dataset_from_csv = False
        self.scenarios.setParent(self)
        self.scenarios.hide()
        self.tabs.addTab(self.operations, "Dashboard")
        self.tabs.addTab(self.operations.connection, "Model Lab")
        self.tabs.addTab(self.operations.east_coast, "East Coast Gas")
        self.tabs.addTab(self.data, "Data Studio")
        self.tabs.addTab(self.weather, "Weather")
        self.tabs.addTab(self.models, "Hourly Backtests")
        self.tabs.addTab(self.events, "Event States")
        self.tabs.addTab(self.history, "Forecast Runs")
        self.data.dataset_selected.connect(lambda name, records: self.set_dataset(name, records, imported=True))
        self.scenarios.dataset_selected.connect(self.set_dataset)
        self.weather.apply_requested.connect(self.apply_weather)
        self.models.saved.connect(self.history.refresh)
        self.models.results.connect(self.events.set_runs)
        self.models.busy.connect(self.set_data_controls_busy)
        self.models.set_dataset("Import hourly demand to start", [])
        self.events.set_dataset("No active hourly demand series", [], None)
        self.tabs.setCurrentWidget(self.operations)
        self.statusBar().showMessage(f"Unified Demand Workbench {VERSION}  •  Local workspace", 0)
        self.models.start_probe()
        if auto_refresh:
            QTimer.singleShot(0, self.operations.start_refresh)
            QTimer.singleShot(0, self.weather.fetch)

    def set_dataset(self, name, records, imported=False):
        self.dataset_from_csv = imported
        self.models.set_dataset(name, records)
        self.events.set_dataset(name, records, self.models.summary["intervalHours"])
        if imported and self.operations.worker is None:
            self.operations.set_hourly(name, records)

    def apply_weather(self):
        if self.models.worker:
            self.statusBar().showMessage("Apply weather after the model run finishes.", 7000)
            return
        if not self.dataset_from_csv:
            self.statusBar().showMessage("Import hourly Brisbane demand in Data Studio before applying station observations.", 9000)
            return
        series = self.data.series.currentText()
        if not self.models.summary["hourly"]:
            self.statusBar().showMessage("Matching requires a continuous hourly demand series.", 9000)
            return
        merged, count = self.weather.merge(self.models.records)
        if count:
            self.data.groups[series] = merged
            self.data.select_series(series)
            self.statusBar().showMessage(f"Matched Brisbane station temperatures to {count:,} hourly demand rows.", 9000)
        else:
            self.statusBar().showMessage("No Brisbane station observation timestamps matched this demand series.", 9000)

    def set_data_controls_busy(self, busy):
        for tab in (self.data,):
            self.tabs.setTabEnabled(self.tabs.indexOf(tab), not busy)
            tab.setEnabled(not busy)

    def closeEvent(self, event):
        tasks = (self.models.worker, self.models.probe, self.weather.worker, self.operations.worker, self.operations.sync_task)
        if any(task and task.isRunning() for task in tasks):
            self.statusBar().showMessage("Wait for the current model run or weather download to finish before closing.")
            event.ignore()
        else:
            super().closeEvent(event)


def application():
    app = QApplication(sys.argv)
    app.setApplicationName("Unified Demand Workbench")
    app.setApplicationVersion(VERSION)
    app.setStyle("Fusion")
    palette = QPalette()
    for role, color in {
        "Window": "#f3f6f8", "WindowText": "#172f3c", "Base": "#ffffff", "AlternateBase": "#edf4f7",
        "Text": "#172f3c", "Button": "#f8fafb", "ButtonText": "#172f3c", "Highlight": "#146b83",
        "HighlightedText": "#ffffff", "ToolTipBase": "#ffffff", "ToolTipText": "#172f3c",
    }.items():
        palette.setColor(getattr(QPalette.ColorRole, role), QColor(color))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText, QPalette.ColorRole.WindowText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor("#748692"))
    app.setPalette(palette)
    return app


def main():
    app = application()
    window = MainWindow()
    window.show()
    return app.exec()
