"""Native data, weather, scenario and industrial state panels."""
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
    QMessageBox, QPushButton, QSpinBox, QSplitter, QTabWidget, QVBoxLayout, QWidget,
)

from model_runner import normalise_records

from .brisbane_weather import FORECAST_FIELDS, cached_weather, fetch_brisbane_weather, merge_hourly_observations
from .forecast import event_summary, profile, quick_baseline
from .scenarios import CLIMATES, CONNECTIONS, FIELDS, generate
from .widgets import COLORS, Plot, label, number, populate, table
from .workspace import open_csv, write_csv


def button(title, action, primary=False):
    control = QPushButton(title)
    control.clicked.connect(action)
    if primary:
        control.setObjectName("Primary")
    return control


def title(text):
    widget = label(text)
    widget.setObjectName("Title")
    return widget


def save_csv(parent, default, rows):
    path, _ = QFileDialog.getSaveFileName(parent, "Save dataset", default, "CSV files (*.csv)")
    if path:
        try:
            write_csv(Path(path), rows)
        except OSError as error:
            QMessageBox.warning(parent, "CSV export failed", str(error))


class DataPage(QWidget):
    dataset_selected = pyqtSignal(str, list)

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.groups, self.mapping, self.rejected = {}, {}, 0
        self.name = ""
        layout = QVBoxLayout(self)
        layout.addWidget(title("Data studio"))
        layout.addWidget(label("Open or drop a CSV with timestamp and demand columns. Temperature, event state and series ID are optional. Timestamps without a time zone are read as UTC."))
        controls = QHBoxLayout()
        controls.addWidget(button("Open CSV…", self.choose, primary=True))
        # Keep synthetic sample export available in source while the feature is hidden.
        self.sample_button = button("Save sample CSV…", lambda: save_csv(self, "demand-sample.csv", generate(next(iter(CLIMATES)), next(iter(CONNECTIONS)), 90)))
        controls.addWidget(self.sample_button)
        self.sample_button.hide()
        self.series = QComboBox()
        self.series.setAccessibleName("Series in imported dataset")
        self.series.currentTextChanged.connect(self.select_series)
        controls.addWidget(self.series, 1)
        self.quick_button = button("Run quick baseline", self.quick)
        self.quick_button.setEnabled(False)
        controls.addWidget(self.quick_button)
        layout.addLayout(controls)
        self.summary = label("No CSV loaded.")
        self.quick_summary = label()
        layout.addWidget(self.summary)
        layout.addWidget(self.quick_summary)
        self.preview = table(["Timestamp (UTC)", "Demand", "Temperature (°C)", "Event state"])
        layout.addWidget(self.preview, 1)
        layout.addWidget(label("Preview shows the first 200 valid observations. The selected series is available in Model Lab."))

    def choose(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open energy-demand dataset", "", "CSV files (*.csv)")
        if path:
            self.load(Path(path))

    def dragEnterEvent(self, event):
        if any(url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() == ".csv" for url in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        path = next((Path(url.toLocalFile()) for url in event.mimeData().urls()
                     if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() == ".csv"), None)
        if path:
            self.load(path)
            event.acceptProposedAction()

    def load(self, path):
        try:
            self.groups, self.mapping, self.rejected = open_csv(path)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Could not open CSV", str(error))
            return
        self.name = path.stem
        self.series.blockSignals(True)
        self.series.clear()
        self.series.addItems(sorted(self.groups))
        self.series.blockSignals(False)
        self.select_series(self.series.currentText())

    def select_series(self, name):
        if name not in self.groups:
            return
        records = self.groups[name]
        summary = profile(records)
        interval = summary["intervalHours"]
        mapping = " · ".join(f"{key.replace('_', ' ')} ← {value}" for key, value in self.mapping.items())
        self.summary.setText(f"{self.name}  •  {len(records):,} valid observations in {name}  •  {self.rejected:,} invalid rows in file"
                             f"  •  Median interval {number(interval, 2, ' h')}\n{mapping}")
        self.quick_summary.clear()
        self.quick_button.setEnabled(len(records) >= 48)
        populate(self.preview, [(row["timestamp"], number(row["demand"], 5), number(row["temperature_c"], 2),
                                 number(row["event_state"], 0)) for row in records[:200]])
        self.dataset_selected.emit(self.name if name == "default" else f"{self.name} · {name}", records)

    def quick(self):
        run = quick_baseline(self.groups[self.series.currentText()])
        scores = run["metrics"]
        self.quick_summary.setText(f"Seasonal baseline on {len(run['points']):,} held-out observations  •  "
                                   f"WAPE {number(scores['wape'], 2, '%')}  •  MAE {number(scores['mae'], 4)}  •  "
                                   f"RMSE {number(scores['rmse'], 4)}  •  Bias {number(scores['bias'], 4)}")


class ScenarioPage(QWidget):
    dataset_selected = pyqtSignal(str, list)

    def __init__(self):
        super().__init__()
        self.records = []
        layout = QVBoxLayout(self)
        layout.addWidget(title("Synthetic connections"))
        controls = QHBoxLayout()
        form = QFormLayout()
        self.climate, self.connection = QComboBox(), QComboBox()
        self.climate.addItems(CLIMATES)
        self.connection.addItems(CONNECTIONS)
        form.addRow("Climate", self.climate)
        form.addRow("Connection", self.connection)
        controls.addLayout(form, 2)
        settings = QFormLayout()
        self.days = QSpinBox()
        self.days.setRange(7, 366)
        self.days.setValue(90)
        self.days.setSuffix(" days")
        self.scale = QDoubleSpinBox()
        self.scale.setRange(.25, 5)
        self.scale.setValue(1)
        self.scale.setSingleStep(.1)
        self.scale.setSuffix("×")
        settings.addRow("Period", self.days)
        settings.addRow("Scale", self.scale)
        controls.addLayout(settings, 1)
        actions = QVBoxLayout()
        actions.addWidget(button("Generate scenario", self.regenerate, primary=True))
        actions.addWidget(button("Save CSV…", lambda: save_csv(self, "synthetic-gas.csv", self.records)))
        controls.addLayout(actions)
        layout.addLayout(controls)
        self.description = label()
        layout.addWidget(self.description)
        charts = QSplitter(Qt.Orientation.Vertical)
        time_page = QWidget()
        time_layout = QVBoxLayout(time_page)
        time_layout.setContentsMargins(0, 0, 0, 0)
        self.demand, self.weather = Plot(dates=True, legend=False), Plot(dates=True, legend=False)
        self.weather.setXLink(self.demand)
        self.demand.setTitle("Last 14 days of the generated scenario", color="#344752", size="10pt")
        time_layout.addWidget(self.demand)
        time_layout.addWidget(self.weather)
        charts.addWidget(time_page)
        lower = QWidget()
        lower_layout = QHBoxLayout(lower)
        lower_layout.setContentsMargins(0, 0, 0, 0)
        cross = QVBoxLayout()
        axes = QHBoxLayout()
        self.x, self.y = QComboBox(), QComboBox()
        for combo in (self.x, self.y):
            for key, name in FIELDS.items():
                combo.addItem(name, key)
            combo.currentIndexChanged.connect(self.draw_scatter)
        self.x.setCurrentIndex(1)
        axes.addWidget(label("X"))
        axes.addWidget(self.x, 1)
        axes.addWidget(label("Y"))
        axes.addWidget(self.y, 1)
        cross.addLayout(axes)
        self.correlation = label()
        cross.addWidget(self.correlation)
        self.scatter = Plot(legend=False)
        cross.addWidget(self.scatter, 1)
        lower_layout.addLayout(cross, 3)
        corr = QVBoxLayout()
        corr.addWidget(label("Pearson correlation matrix"))
        names = ["Demand", "Temp.", "Humidity", "Wind", "Heating", "Event"]
        self.matrix = table(names)
        corr.addWidget(self.matrix, 1)
        lower_layout.addLayout(corr, 2)
        charts.addWidget(lower)
        charts.setSizes([330, 290])
        layout.addWidget(charts, 1)

    def regenerate(self):
        climate, connection = self.climate.currentText(), self.connection.currentText()
        self.records = generate(climate, connection, self.days.value(), self.scale.value())
        demand = [row["demand_gj_h"] for row in self.records]
        self.description.setText(f"{CONNECTIONS[connection]} Deterministic modeled data.\n{len(demand):,} hourly observations"
                                 f"  •  {sum(demand):,.2f} GJ total  •  {max(demand):,.3f} GJ/h peak"
                                 f"  •  {mean(row['temperature_c'] for row in self.records):.1f} °C average")
        recent = self.records[-336:]
        self.demand.lines([("Demand", recent, "demand_gj_h", COLORS[0], 1.5)], "Gas demand (GJ/h)")
        self.weather.lines([("Weather", recent, "temperature_c", COLORS[1], 1.5)], "Temperature (°C)")
        self.draw_scatter()
        keys = ("demand_gj_h", "temperature_c", "relative_humidity_pct", "wind_kmh", "heating_degree_c", "event_state")
        data = np.asarray([[row[key] for row in self.records] for key in keys])
        with np.errstate(invalid="ignore", divide="ignore"):
            values = np.corrcoef(data)
        populate(self.matrix, [[number(value, 2) if np.isfinite(value) else "—" for value in row] for row in values])
        names = [self.matrix.horizontalHeaderItem(index).text() for index in range(len(keys))]
        self.matrix.verticalHeader().show()
        self.matrix.setVerticalHeaderLabels(names)
        for i, row in enumerate(values):
            for j, value in enumerate(row):
                if np.isfinite(value):
                    color = "#d2ece5" if value >= 0 else "#fae1d2"
                    self.matrix.item(i, j).setBackground(QColor(color))
                    self.matrix.item(i, j).setForeground(QColor("#172f3c"))
        self.dataset_selected.emit(f"{climate.split(' · ')[0]} · {connection}", normalise_records(self.records))

    def draw_scatter(self):
        if not self.records:
            return
        x = np.asarray([row[self.x.currentData()] for row in self.records])
        y = np.asarray([row[self.y.currentData()] for row in self.records])
        self.scatter.clear()
        self.scatter.setLabel("bottom", self.x.currentText())
        self.scatter.setLabel("left", self.y.currentText())
        self.scatter.plot(x, y, pen=None, symbol="o", symbolSize=4, symbolPen=None, symbolBrush=pg.mkBrush(20, 107, 131, 95))
        if np.ptp(x) and np.ptp(y):
            correlation = np.corrcoef(x, y)[0, 1]
            slope, intercept = np.polyfit(x, y, 1)
            bounds = np.array([x.min(), x.max()])
            self.scatter.plot(bounds, bounds * slope + intercept, pen=pg.mkPen(COLORS[1], width=2))
            self.correlation.setText(f"Pearson r = {correlation:+.3f}  •  {len(x):,} pairs")
        else:
            self.correlation.setText("Pearson r is undefined for a constant input.")
        self.scatter.enableAutoRange()


class EventsPage(QWidget):
    def __init__(self):
        super().__init__()
        self.runs = []
        layout = QVBoxLayout(self)
        layout.addWidget(title("Industrial operating states"))
        self.dataset_stats = label()
        layout.addWidget(self.dataset_stats)
        controls = QHBoxLayout()
        controls.addWidget(label("Chart range"))
        self.range = QComboBox()
        for name, hours in (("24 hours", 24), ("7 days", 168), ("30 days", 720)):
            self.range.addItem(name, hours)
        self.range.setCurrentIndex(2)
        self.range.currentIndexChanged.connect(self.draw)
        controls.addWidget(self.range)
        controls.addStretch()
        self.export_button = button("Export probabilities…", self.export)
        self.export_button.setEnabled(False)
        controls.addWidget(self.export_button)
        layout.addLayout(controls)
        self.note = label()
        layout.addWidget(self.note)
        self.chart = Plot(dates=True)
        layout.addWidget(self.chart, 3)
        self.scores = table(["Model", "Brier score ↓", "Event labels"], stretch=0)
        layout.addWidget(self.scores, 1)
        self.draw()

    def set_dataset(self, name, records, interval):
        summary = event_summary(records, interval or 1)
        if summary is None:
            detail = "No observed event-state labels. Industrial models can infer states from demand."
        else:
            on, transitions, on_hours, off_hours, difference = summary
            detail = (f"On {on:.1f}%  •  {transitions:,} transitions  •  "
                      f"Median on/off {number(on_hours, 1, ' h')} / {number(off_hours, 1, ' h')}  •  "
                      f"Raw on/off demand difference {number(difference, 4)}")
        self.dataset_stats.setText(f"{name}\n{detail}")
        self.set_runs([])

    def set_runs(self, runs):
        self.runs = [run for run in runs if any("probability_on" in point for point in run["points"])]
        scores = []
        for run in self.runs:
            labelled = [point for point in run["points"] if point.get("observed_state") in (0, 1)]
            brier = mean((point["probability_on"] - point["observed_state"]) ** 2 for point in labelled) if labelled else None
            scores.append((run["name"], number(brier, 4), len(labelled)))
        populate(self.scores, scores)
        self.export_button.setEnabled(bool(self.runs))
        self.draw()

    def draw(self):
        if not self.runs:
            self.note.setText("Run the Hidden Markov or duration-aware model in Model Lab to see probabilities here.")
            self.chart.clear()
            return
        traces = []
        actual = {}
        for index, run in enumerate(self.runs):
            points = run["points"][-self.range.currentData():]
            traces.append((run["name"], points, "probability_on", COLORS[index], 1.6))
            actual.update({point["timestamp"]: point for point in points})
        observed = [actual[key] for key in sorted(actual)]
        if any(point.get("observed_state") in (0, 1) for point in observed):
            traces.append(("Observed on/off", observed, "observed_state", "#172f3c", 1.8))
        self.chart.lines(traces, "Probability on")
        self.chart.setYRange(-.04, 1.04, padding=0)
        self.note.setText("Rolling day-ahead probability of the higher-demand state. Brier scores use uploaded operating labels when available.")

    def export(self):
        rows = [{"model": run["name"], **point} for run in self.runs for point in run["points"]]
        save_csv(self, "industrial-state-forecasts.csv", rows)


class WeatherPage(QWidget):
    apply_requested = pyqtSignal()

    def __init__(self, task_type, cache):
        super().__init__()
        self.task_type, self.cache = task_type, cache
        self.bundle = cached_weather(cache)
        self.worker = None
        layout = QVBoxLayout(self)
        layout.addWidget(title("Brisbane weather"))
        layout.addWidget(label("Download Brisbane station observations, historical reanalysis and the seven-day weather forecast. Match station temperatures to an imported Brisbane hourly demand series."))
        controls = QHBoxLayout()
        self.fetch_button = button("Fetch Brisbane weather", self.fetch, primary=True)
        controls.addWidget(self.fetch_button)
        self.auto_apply = QCheckBox("Apply observations to imported Brisbane demand after download")
        controls.addWidget(self.auto_apply, 1)
        self.apply_button = button("Apply observations", self.apply_requested.emit)
        controls.addWidget(self.apply_button)
        layout.addLayout(controls)
        self.status = label()
        layout.addWidget(self.status)
        self.views = QTabWidget()
        self.headers = {}
        daily_columns = ["Brisbane date", "Min (°C)", "Max (°C)", "Wind (km/h)", "Humidity (%)", "Source"]
        for tab, columns in (("Daily observations", daily_columns), ("Seven-day forecast", daily_columns),
                             ("Hourly station observations", ["UTC hour", "Temperature (°C)", "Source"])):
            widget = table(columns)
            self.headers[tab] = widget
            self.views.addTab(widget, tab)
        layout.addWidget(self.views, 1)
        layout.addWidget(button("Export current weather tab…", self.export), alignment=Qt.AlignmentFlag.AlignLeft)
        self.render_bundle(self.bundle)

    def frame(self, index):
        return (self.bundle.observations, self.bundle.forecast, self.bundle.hourly)[index]

    def render_bundle(self, bundle):
        self.bundle = bundle
        self.apply_button.setEnabled(not bundle.hourly.empty)
        notices = [f"Observations: {bundle.observation_source}", f"Forecast: {bundle.forecast_source}"]
        notices += bundle.messages
        self.status.setText("\n".join(notices))
        for index, (tab, view) in enumerate(self.headers.items()):
            frame = self.frame(index)
            if frame.empty:
                populate(view, [])
                continue
            if index == 2:
                populate(view, [(str(row["timestamp"]), number(row["temperature_c"], 1), "BOM station 94576")
                                for row in frame.tail(720).to_dict("records")])
                continue
            rows = []
            for row in frame.tail(366).to_dict("records"):
                source = row.get("source")
                if not isinstance(source, str):
                    source = bundle.forecast_source if index == 1 else bundle.observation_source
                if index == 0 and not row.get("is_complete_day"):
                    source += " · partial day"
                values = [row[key] if pd.notna(row[key]) else None for key in FORECAST_FIELDS]
                rows.append((str(row["date"])[:10], *(number(value, 1) for value in values), source))
            populate(view, rows)

    def fetch(self):
        if self.worker:
            return
        self.fetch_button.setEnabled(False)
        self.worker = self.task_type(lambda progress: fetch_brisbane_weather(cache_dir=self.cache, progress=progress), self)
        self.worker.progress.connect(self.status.setText)
        self.worker.success.connect(self.completed)
        self.worker.failure.connect(self.status.setText)
        self.worker.finished.connect(self.finished)
        self.worker.start()

    def completed(self, bundle):
        self.render_bundle(bundle)
        if self.auto_apply.isChecked() and not bundle.hourly.empty:
            self.apply_requested.emit()

    def finished(self):
        self.worker.deleteLater()
        self.worker = None
        self.fetch_button.setEnabled(True)

    def export(self):
        index = self.views.currentIndex()
        frame = self.frame(index)
        if frame.empty:
            QMessageBox.information(self, "Weather unavailable", "Download weather before exporting this tab.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export weather", f"brisbane-weather-{index + 1}.csv", "CSV files (*.csv)")
        if path:
            try:
                frame.to_csv(path, index=False)
            except OSError as error:
                QMessageBox.warning(self, "Weather export failed", str(error))

    def merge(self, records):
        return merge_hourly_observations(records, self.bundle.hourly)
