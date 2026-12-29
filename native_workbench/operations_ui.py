"""Connection selection, seven-day forecasts, scores and East Coast rollups."""

import json
from datetime import timedelta
from pathlib import Path

import pandas as pd
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QInputDialog, QLineEdit, QListWidget, QListWidgetItem,
    QMessageBox, QSpinBox, QSplitter, QTabWidget, QVBoxLayout, QWidget,
)

from .aemo import FlowStore, refresh
from .brisbane_weather import _atomic_write
from .forecast import CATALOG, recommendation
from .hourly_profiles import HourlyProfile, MeterProfiles, PROFILE_LABELS, infer_kind, meter_shares
from .operations import (
    MODELS, WEATHER_MODELS, aggregate, current_origin, demand_for, hindcast,
    load_hindcast, measured_vintages, operating_summary, persist_vintage, save_hindcast, score_predictions, series_forecast,
)
from .pages import button, save_csv, title
from .regional_weather import SITES, STATE_SITE, RegionalWeather, daily_temperature, now_hour
from .widgets import COLORS, Plot, label, number, populate, table
from .workspace import open_csv


def chart_series(name, series, index, field="value"):
    points = [{"timestamp": stamp.isoformat(), field: value} for stamp, value in series.items()]
    return name, points, field, COLORS[index % len(COLORS)], 1.5


class Operations(QWidget):
    def __init__(self, task_type, root):
        super().__init__()
        self.task_type = task_type
        self.store, self.regional = FlowStore(root / "aemo"), RegionalWeather(root / "weather" / "regional.json")
        self.vintages = root / "forecast-vintages"
        self.tests = root / "forecast-tests"
        self.meters = MeterProfiles(root / "hourly-meters")
        self.configuration_path = root / "connection-settings.json"
        try:
            self.configuration = json.loads(self.configuration_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.configuration = {}
        self.worker, self.sync_task = None, None
        self.catalogue = pd.DataFrame()
        self.issued_weather, self.temperatures = self.regional.load()
        self.key, self.name, self.frequency = None, "", "D"
        self.demand, self.historical_fit = pd.Series(dtype=float), pd.DataFrame()
        self.forecasts, self.aggregate_rows = {}, pd.DataFrame()
        self.profile, self.shape_weather, self.forecast_site = None, None, ""
        self.aggregate_detail = ""
        self.build_dashboard()
        self.build_connection()
        self.build_aggregate()

    def build_dashboard(self):
        layout = QVBoxLayout(self)
        layout.addWidget(title("Forecast performance dashboard"))
        actions = QHBoxLayout()
        self.sync = button("Refresh demand and regional weather", self.start_refresh, primary=True)
        actions.addWidget(self.sync)
        actions.addStretch()
        layout.addLayout(actions)
        self.sync_status = label("Load cached AEMO observations or refresh the public feeds.")
        layout.addWidget(self.sync_status)
        layout.addWidget(label("Choose a series in Model Lab. Saved live forecasts are scored as actuals arrive. Historical tests use retrospective weather instead of the forecast available at issue time."))
        controls = QHBoxLayout()
        self.score_mode = QComboBox()
        self.score_mode.addItems(["Archived live forecasts", "Historical test · retrospective weather"])
        self.score_mode.currentIndexChanged.connect(self.dashboard_scores)
        controls.addWidget(self.score_mode)
        self.lead = QComboBox()
        for day in range(1, 8):
            self.lead.addItem(f"Day {day} ahead", day)
        self.lead.currentIndexChanged.connect(self.dashboard_scores)
        controls.addWidget(self.lead)
        controls.addStretch()
        layout.addLayout(controls)
        self.dashboard_note = label()
        layout.addWidget(self.dashboard_note)
        self.accuracy = table(["Model", "Day ahead", "Matched samples", "MAE", "RMSE", "Bias", "WAPE"], stretch=0)
        layout.addWidget(self.accuracy, 1)
        self.performance_chart = Plot(dates=False)
        self.performance_chart.setLabel("bottom", "Forecast lead (days)")
        self.performance_chart.setLabel("left", "WAPE (%)")
        layout.addWidget(self.performance_chart, 2)
        self.actual_chart = Plot(dates=True)
        layout.addWidget(self.actual_chart, 2)

    def build_connection(self):
        self.connection = QWidget()
        layout = QVBoxLayout(self.connection)
        layout.addWidget(title("Seven-day Model Lab"))
        selectors = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find connection ID, name, pipeline or state")
        self.search.textChanged.connect(self.filter_points)
        selectors.addWidget(self.search, 1)
        self.points = QComboBox()
        self.points.setMinimumContentsLength(30)
        self.points.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        selectors.addWidget(self.points, 2)
        selectors.addWidget(button("Load connection", self.load_connection))
        self.site = QComboBox()
        self.site.addItems(SITES)
        self.site.currentTextChanged.connect(self.update_inputs)
        selectors.addWidget(label("Weather site"))
        selectors.addWidget(self.site)
        layout.addLayout(selectors)
        self.connection_note = label("Choose an AEMO connection or load an hourly CSV in Data Studio.")
        layout.addWidget(self.connection_note)
        self.suggestion = label()
        layout.addWidget(self.suggestion)
        split = QSplitter(Qt.Orientation.Horizontal)
        chooser = QWidget()
        left = QVBoxLayout(chooser)
        left.addWidget(label("Models for the next seven days"))
        self.models = QListWidget()
        for model in MODELS:
            item = QListWidgetItem(CATALOG[model][0])
            item.setData(Qt.ItemDataRole.UserRole, model)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.models.addItem(item)
        left.addWidget(self.models)
        self.test = QCheckBox("Also run a historical lead-time test")
        self.test.setChecked(True)
        left.addWidget(self.test)
        left.addWidget(label("Preferred model for East Coast rollups"))
        self.preferred = QComboBox()
        self.preferred.addItem("Default weather regression", "ridge-regression")
        for model in MODELS:
            if model != "ridge-regression":
                self.preferred.addItem(CATALOG[model][0], model)
        left.addWidget(self.preferred)
        left.addWidget(button("Save series settings", self.save_settings))
        self.run_button = button("Run selected models", self.run, primary=True)
        left.addWidget(self.run_button)
        self.operation_status = label()
        left.addWidget(self.operation_status)
        split.addWidget(chooser)
        self.views = QTabWidget()
        output = QWidget()
        chart_layout = QVBoxLayout(output)
        self.resolution = QComboBox()
        self.resolution.addItems(["Seven days · hourly view", "Seven days · daily totals"])
        self.resolution.currentIndexChanged.connect(self.draw_forecast)
        chart_layout.addWidget(self.resolution)
        self.profile_status = label()
        chart_layout.addWidget(self.profile_status)
        self.export_hourly = button("Export hourly forecasts…", self.save_hourly_forecasts)
        self.export_hourly.setEnabled(False)
        chart_layout.addWidget(self.export_hourly, alignment=Qt.AlignmentFlag.AlignLeft)
        self.forecast_chart = Plot(dates=True)
        chart_layout.addWidget(self.forecast_chart, 1)
        self.views.addTab(output, "Selected forecasts")
        self.demand_chart, self.temperature_chart = Plot(dates=True), Plot(dates=True)
        self.views.addTab(self.demand_chart, "Demand history")
        self.views.addTab(self.temperature_chart, "Weather inputs")
        controls = QWidget()
        profile_layout = QVBoxLayout(controls)
        profile_layout.addWidget(label("Link an hourly meter CSV to this AEMO connection and flow direction. "
                                       "Use nonnegative hourly quantities or average hourly rates, hour-start timestamps and explicit UTC offsets for local time."))
        self.link_button = button("Link hourly meter CSV…", self.link_meter, primary=True)
        profile_layout.addWidget(self.link_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.link_status = label()
        profile_layout.addWidget(self.link_status)
        profile_settings = QHBoxLayout()
        profile_settings.addWidget(label("Fallback profile"))
        self.profile_kind = QComboBox()
        for key, name in PROFILE_LABELS.items():
            self.profile_kind.addItem(name, key)
        profile_settings.addWidget(self.profile_kind)
        profile_settings.addWidget(label("Gas-day start (AEST)"))
        self.gas_start = QSpinBox()
        self.gas_start.setRange(0, 23)
        self.gas_start.setSuffix(":00")
        profile_settings.addWidget(self.gas_start)
        profile_settings.addStretch()
        profile_layout.addLayout(profile_settings)
        profile_layout.addWidget(label("Midnight AEST is the default reporting convention. Set the start hour for your pipeline or meter before running the forecast. "
                                       "At least three complete positive-volume meter days in the prior year are needed to learn a profile."))
        profile_layout.addWidget(button("Save series settings", self.save_settings), alignment=Qt.AlignmentFlag.AlignLeft)
        profile_layout.addStretch()
        self.profile_kind.currentIndexChanged.connect(self.preview_profile)
        self.gas_start.valueChanged.connect(self.preview_profile)
        self.views.addTab(controls, "Hourly profile")
        self.preview_profile()
        split.addWidget(self.views)
        split.setSizes([300, 800])
        layout.addWidget(split, 1)

    def build_aggregate(self):
        self.east_coast = QWidget()
        layout = QVBoxLayout(self.east_coast)
        layout.addWidget(title("Australian East Coast Gas forecast"))
        layout.addWidget(label("Seven-day demand across AEMO-mapped connection points. Receipts assigned to demand zones are subtracted. Weather uses state proxy sites. Coverage is shown for each result."))
        controls = QHBoxLayout()
        self.aggregate_button = button("Build East Coast forecast", self.run_aggregate, primary=True)
        controls.addWidget(self.aggregate_button)
        self.group = QComboBox()
        self.group.addItems(["Total demand", "By state or territory", "By pipeline name"])
        self.group.currentIndexChanged.connect(self.draw_aggregate)
        controls.addWidget(self.group)
        self.group_name = QComboBox()
        self.group_name.currentIndexChanged.connect(self.draw_group)
        controls.addWidget(self.group_name, 1)
        layout.addLayout(controls)
        self.coverage = label()
        layout.addWidget(self.coverage)
        self.rollup_chart = Plot(dates=True)
        layout.addWidget(self.rollup_chart, 2)
        self.rollup_table = table(["Group", "Day 1", "Day 2", "Day 3", "Day 4", "Day 5", "Day 6", "Day 7", "7-day TJ", "Coverage"], stretch=0)
        layout.addWidget(self.rollup_table, 1)

    def start_refresh(self):
        if self.sync_task:
            return
        self.sync.setEnabled(False)

        def operation(progress):
            progress("Reading cached AEMO connection catalogue…")
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=2) as pool:
                demand_task = pool.submit(refresh, self.store.root, progress)
                weather_task = pool.submit(self.regional.refresh)
                downloaded, errors = demand_task.result()
                progress("Checking downloaded regional weather…")
                try:
                    issued, temperatures = weather_task.result()
                except Exception as error:
                    issued, temperatures = self.regional.load()
                    errors.append(f"Regional weather: {error}")
            return self.store.catalogue(), issued, temperatures, downloaded, errors

        self.sync_task = self.task_type(operation, self)
        self.sync_task.progress.connect(self.sync_status.setText)
        self.sync_task.success.connect(self.refreshed)
        self.sync_task.failure.connect(self.sync_status.setText)
        self.sync_task.finished.connect(self.sync_finished)
        self.sync_task.start()

    def refreshed(self, result):
        self.catalogue, self.issued_weather, self.temperatures, downloads, errors = result
        selected = self.points.currentData()
        self.filter_points()
        previous = self.points.findData(selected)
        if previous >= 0:
            self.points.setCurrentIndex(previous)
        latest = self.catalogue.latest_valid.max() if not self.catalogue.empty else pd.NaT
        unique = self.catalogue.point_id.nunique() if not self.catalogue.empty else 0
        weather = self.issued_weather.strftime("%Y-%m-%d %H:%M UTC") if self.issued_weather is not None else "unavailable"
        date = latest.date() if pd.notna(latest) else "unavailable"
        self.sync_status.setText(f"{unique:,} AEMO connection points • Latest valid gas day {date} • "
                                 f"Regional weather {weather} • {len(downloads)} AEMO source files updated."
                                 + ("\n" + "\n".join(errors) if errors else ""))
        if self.key is None and not self.catalogue.empty:
            recent = self.catalogue.index[self.catalogue.latest_valid == latest]
            if len(recent):
                self.points.setCurrentIndex(int(recent[0]))
                self.load_connection()
        elif self.key is not None and self.frequency == "D":
            # Reload the active history so archived forecasts can be scored against new actuals.
            history = self.store.history(self.key)
            if not history.empty:
                self.demand = demand_for(history)
        self.update_inputs()
        self.dashboard_scores()

    def sync_finished(self):
        self.sync_task.deleteLater()
        self.sync_task = None
        self.sync.setEnabled(True)

    def filter_points(self):
        terms = self.search.text().casefold().split()
        self.points.clear()
        for row in self.catalogue.itertuples(index=False):
            text = f"{row.point} [{row.point_id}] • {row.pipeline} • {row.state} • {row.direction}"
            if all(term in text.casefold() for term in terms):
                self.points.addItem(text, (row.facility_id, row.point_id, row.direction))

    def load_connection(self):
        key = self.points.currentData()
        if not key or self.worker:
            return
        row = next(row for row in self.catalogue.itertuples(index=False)
                   if (row.facility_id, row.point_id, row.direction) == key)
        history = self.store.history(key)
        self.site.setCurrentText(STATE_SITE.get(row.state, "Brisbane"))
        self.set_series(key, self.points.currentText(), demand_for(history), "D")

    def set_hourly(self, name, records):
        if len(records) < 2:
            return
        index = pd.to_datetime([row["timestamp"] for row in records], format="mixed", utc=True).tz_localize(None)
        if index.has_duplicates or not index.equals(index.floor("h")):
            self.connection_note.setText("Hourly forecast inputs require unique, whole-hour timestamps.")
            return
        if len(index) > 2 and (index[1:] - index[:-1]).median() != pd.Timedelta(hours=1):
            self.connection_note.setText("This CSV is available in the hourly backtest when it has hourly demand history.")
            return
        self.set_series(("csv", name, "DEMAND"), name, pd.Series([row["demand"] for row in records], index=index), "h")

    def set_series(self, key, name, demand, frequency):
        self.key, self.name, self.demand, self.frequency = key, name, demand.sort_index(), frequency
        self.historical_fit, self.forecasts = load_hindcast(self.tests, key, frequency), {}
        self.profile, self.shape_weather, self.forecast_site = None, None, ""
        valid = self.demand.notna().sum()
        detail = "AEMO daily quantities (TJ per gas day). The hourly profile allocates each model’s total across 24 hours." if frequency == "D" else "Hourly meter history. Forecast values use the same units as the imported demand."
        self.connection_note.setText(f"{name}\n{valid:,} valid readings • {detail}")
        summary = operating_summary(self.demand)
        ranked = sorted(MODELS, key=lambda model: recommendation(model, summary)[0], reverse=True)
        self.suggestion.setText(f"Suggested first comparison: {CATALOG[ranked[0]][0]} and the previous-week baseline.")
        settings = self.configuration.get("|".join(key), {})
        selected = settings.get("models", [ranked[0], "seasonal-naive-168"])
        if settings.get("site") in SITES:
            self.site.setCurrentText(settings["site"])
        self.preferred.setCurrentIndex(max(0, self.preferred.findData(settings.get("preferred"))))
        self.preferred.setEnabled(frequency == "D")
        self.profile_kind.setCurrentIndex(max(0, self.profile_kind.findData(settings.get("profile_kind", "auto"))))
        self.gas_start.setValue(settings.get("gas_start", 0))
        self.preview_profile()
        for index in range(self.models.count()):
            item = self.models.item(index)
            item.setCheckState(Qt.CheckState.Checked if item.data(Qt.ItemDataRole.UserRole) in selected else Qt.CheckState.Unchecked)
        self.update_inputs()
        self.draw_forecast()
        self.dashboard_scores()

    def temperature(self):
        hourly = self.temperatures.get(self.site.currentText(), pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC")))
        return daily_temperature(hourly, self.gas_start.value()) if self.frequency == "D" else hourly.tz_localize(None)

    def connection_profile(self, issued):
        gas_start = self.gas_start.value()
        kind = self.profile_kind.currentData()
        if kind == "auto":
            kind = infer_kind(self.name.split(f" [{self.key[1]}]", 1)[0])
        values = self.meters.load(self.key)
        return HourlyProfile(kind, gas_start, meter_shares(values, gas_start, issued))

    def preview_profile(self):
        enabled = self.key is not None and self.frequency == "D"
        for widget in (self.link_button, self.profile_kind, self.gas_start):
            widget.setEnabled(enabled and self.worker is None)
        if enabled:
            try:
                profile = self.connection_profile(now_hour())
                self.link_status.setText(f"{profile.source} • Gas day starts at {profile.gas_start:02d}:00 AEST.")
            except (ValueError, OSError, RuntimeError) as error:
                self.link_status.setText(f"Could not read the linked meter: {error}")
        else:
            self.link_status.setText("Load an AEMO connection to attach a meter profile.")

    def link_meter(self):
        if self.key is None or self.frequency != "D" or self.worker:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Link hourly meter history to this connection", "", "CSV files (*.csv)")
        if not path:
            return
        try:
            groups, _, rejected = open_csv(Path(path))
            choices = sorted(groups)
            selected = choices[0]
            if len(choices) > 1:
                selected, accepted = QInputDialog.getItem(self, "Select meter series", self.name, choices, editable=False)
                if not accepted:
                    return
            values = self.meters.attach(self.key, groups[selected])
            self.preview_profile()
            self.link_status.setText(f"{self.link_status.text()} Linked {len(values):,} readings; {rejected:,} invalid CSV rows skipped.")
        except Exception as error:
            QMessageBox.warning(self, "Could not link meter history", str(error))

    def update_inputs(self):
        if self.key is None:
            return
        origin = current_origin(self.frequency)
        demand = self.demand.tail(90 if self.frequency == "D" else 24 * 30)
        temp = self.temperature()
        self.demand_chart.lines([chart_series("Measured demand", demand, 0)], "TJ per gas day" if self.frequency == "D" else "Demand")
        self.temperature_chart.lines([chart_series("Historical regional temperature (modelled)", temp[temp.index < origin], 0),
                                      chart_series("Forecast weather", temp[temp.index >= origin], 1)], "Temperature (°C)")

    def selected_models(self):
        return [self.models.item(index).data(Qt.ItemDataRole.UserRole) for index in range(self.models.count())
                if self.models.item(index).checkState() == Qt.CheckState.Checked]

    def save_settings(self):
        if self.key is None:
            return
        self.configuration["|".join(self.key)] = dict(site=self.site.currentText(), models=self.selected_models(),
                                                       preferred=self.preferred.currentData(), profile_kind=self.profile_kind.currentData(),
                                                       gas_start=self.gas_start.value())
        try:
            self.configuration_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write(self.configuration_path, json.dumps(self.configuration, indent=2))
            self.operation_status.setText("Series settings saved.")
        except OSError as error:
            self.operation_status.setText(f"Could not save settings: {error}")

    def run(self):
        if self.worker or self.key is None:
            self.operation_status.setText("Load a demand series first.")
            return
        models = self.selected_models()
        if not models:
            self.operation_status.setText("Select at least one model.")
            return
        key, name, frequency, demand = self.key, self.name, self.frequency, self.demand
        temp, site, provenance = self.temperature(), self.site.currentText(), self.issued_weather
        issued, origin, test = now_hour(), current_origin(frequency), self.test.isChecked()
        try:
            profile = self.connection_profile(issued) if frequency == "D" else None
        except Exception as error:
            self.operation_status.setText(f"Could not load the hourly profile: {error}")
            return
        shape_weather = self.temperatures[site].tz_localize(None) if site in self.temperatures and provenance is not None and issued - provenance <= timedelta(days=2) else None

        def operation(progress):
            predictions, tests, errors = {}, [], []
            for model in models:
                progress(f"Forecasting with {CATALOG[model][0]}…")
                try:
                    live_temp = temp if provenance is not None and issued - provenance <= timedelta(days=2) else temp.iloc[:0]
                    predictions[model] = series_forecast(model, demand, live_temp, origin, frequency)
                except Exception as error:
                    errors.append(f"{CATALOG[model][0]}: {error}")
                if test and not demand.dropna().empty:
                    try:
                        tests.append(hindcast(model, demand, temp, frequency))
                    except Exception as error:
                        errors.append(f"Historical test: {error}")
            if predictions:
                persist_vintage(self.vintages, key, name, predictions, origin, frequency, site, issued, provenance,
                                profile.gas_start if profile else None)
            tested = pd.concat(tests, ignore_index=True) if tests else pd.DataFrame()
            save_hindcast(self.tests, key, frequency, tested)
            return predictions, tested, errors, profile, shape_weather, site

        self.start_worker(operation, self.model_results, self.operation_status)

    def start_worker(self, operation, complete, status):
        self.run_button.setEnabled(False)
        self.aggregate_button.setEnabled(False)
        self.worker = self.task_type(operation, self)
        self.preview_profile()
        self.worker.progress.connect(status.setText)
        self.worker.success.connect(complete)
        self.worker.failure.connect(status.setText)
        self.worker.finished.connect(self.worker_finished)
        self.worker.start()

    def worker_finished(self):
        self.worker.deleteLater()
        self.worker = None
        self.run_button.setEnabled(True)
        self.aggregate_button.setEnabled(True)
        self.preview_profile()

    def model_results(self, result):
        self.forecasts, tested, errors, self.profile, self.shape_weather, self.forecast_site = result
        if not tested.empty:
            self.historical_fit = tested
        suffix = "\n" + "\n".join(errors) if errors else ""
        self.operation_status.setText(f"{len(self.forecasts)} seven-day forecast(s) saved.{suffix}")
        self.views.setCurrentIndex(0)
        self.draw_forecast()
        if not tested.empty:
            self.score_mode.setCurrentIndex(1)
        self.dashboard_scores()

    def save_hourly_forecasts(self):
        rows = []
        for model, series in self.forecasts.items():
            for day, total in series.items() if self.profile else [(None, None)]:
                hours = self.profile.allocate(pd.Series([total], index=[day]), self.shape_weather) if self.profile else series
                rows.extend({"model": model, "timestamp_utc": stamp.isoformat() + "Z", "hourly_forecast": value,
                             "gas_day": day.date().isoformat() if day is not None else "", "daily_total_tj": total,
                             "unit": "TJ per hour" if self.profile else "imported meter units", "weather_site": self.forecast_site,
                             "profile_source": self.profile.source if self.profile else "Hourly meter model"}
                            for stamp, value in hours.items())
        if rows:
            save_csv(self, "hourly-demand-forecast.csv", rows)

    def draw_forecast(self):
        traces = []
        hourly = self.resolution.currentIndex() == 0
        for index, (model, series) in enumerate(self.forecasts.items()):
            if self.profile and hourly:
                series = self.profile.allocate(series, self.shape_weather)
            if self.frequency == "h" and not hourly:
                series = pd.Series(series.to_numpy().reshape(7, 24).sum(axis=1), index=series.index[::24])
            traces.append(chart_series(CATALOG[model][0], series, index))
        units = "Forecast TJ per hour (UTC)" if hourly else "TJ per gas day"
        if self.frequency == "h":
            units = "Hourly demand (input units)" if hourly else "24-hour sum (input units)"
        self.forecast_chart.lines(traces, units)
        self.export_hourly.setEnabled(bool(traces))
        self.profile_status.setText(f"{self.profile.source} • 24 hours starting {self.profile.gas_start:02d}:00 AEST • Daily totals preserved."
                                    if self.profile and traces else "")

    def dashboard_scores(self):
        self.performance_chart.clear()
        self.actual_chart.clear()
        if self.key is None:
            return
        historical = self.score_mode.currentIndex() == 1
        if historical:
            frame, scores = self.historical_fit, score_predictions(self.historical_fit)
        else:
            frame, scores = measured_vintages(self.vintages, self.key, self.demand, self.frequency)
        count = len(frame)
        self.dashboard_note.setText(f"{self.name} • {count:,} matched forecasts" if count else
                                    f"{self.name} • No matched forecasts in this view yet.")
        if scores.empty:
            populate(self.accuracy, [])
            return
        populate(self.accuracy, [(CATALOG[row.model][0], row.lead, row.samples, number(row.mae), number(row.rmse),
                                 number(row.bias), number(row.wape, 2, "%") if pd.notna(row.wape) else "—")
                                for row in scores.itertuples(index=False)])
        for index, (model, group) in enumerate(scores.groupby("model")):
            self.performance_chart.plot(group.lead.to_numpy(), group.wape.to_numpy(), name=CATALOG[model][0],
                                        pen=COLORS[index % len(COLORS)], symbol="o")
        selected = frame.loc[frame.lead == self.lead.currentData()].sort_values("target")
        actual = selected.drop_duplicates("target").set_index("target").actual
        traces = [chart_series("Actual", actual, 0)]
        for index, (model, group) in enumerate(selected.groupby("model"), start=1):
            predicted = group.drop_duplicates("target").set_index("target").predicted
            traces.append(chart_series(CATALOG[model][0], predicted, index))
        self.actual_chart.lines(traces, "TJ per gas day" if self.frequency == "D" else "Hourly demand")

    def run_aggregate(self):
        if self.worker:
            return
        origin, temperatures = current_origin("D"), self.temperatures
        if self.issued_weather is None or now_hour() - self.issued_weather > timedelta(days=2):
            temperatures = {}
        settings = self.configuration.copy()
        self.start_worker(lambda progress: aggregate(self.store, temperatures, origin, progress, settings), self.aggregate_complete, self.coverage)

    def aggregate_complete(self, result):
        self.aggregate_rows, missing, total = result
        fitted = self.aggregate_rows.groupby("model").flow_key.nunique().to_dict() if not self.aggregate_rows.empty else {}
        self.aggregate_detail = f"{total - len(missing):,} of {total:,} mapped flows forecast • {len(missing):,} unavailable. "
        self.aggregate_detail += f"Weather-driven: {sum(value for model, value in fitted.items() if model in WEATHER_MODELS)} • Weekly baseline: {fitted.get('seasonal-naive-168', 0)}."
        if missing:
            self.aggregate_detail += " Partial totals exclude flows without a forecast."
        records = (self.aggregate_rows[["state", "pipeline", "flow_key"]].drop_duplicates().itertuples(index=False, name=None)
                   if not self.aggregate_rows.empty else iter(()))
        self.aggregate_counts = [(state, pipeline, point, True) for state, pipeline, point in records]
        self.aggregate_counts.extend((state, pipeline, point, False) for state, pipeline, point in missing)
        self.coverage.setText(self.aggregate_detail)
        self.draw_aggregate()

    def draw_aggregate(self):
        self.group_name.clear()
        self.rollup_chart.clear()
        if self.aggregate_rows.empty:
            populate(self.rollup_table, [])
            return
        key = (None, "state", "pipeline")[self.group.currentIndex()]
        groups = [("East Coast total", self.aggregate_rows)] if key is None else self.aggregate_rows.groupby(key)
        self.rollups = {name: rows.groupby("target").quantity.sum() for name, rows in groups}
        counts = {}
        for state, pipeline, _, covered in self.aggregate_counts:
            group = {None: "East Coast total", "state": state, "pipeline": pipeline}[key]
            yes, total = counts.get(group, (0, 0))
            counts[group] = yes + int(covered), total + 1
        populate(self.rollup_table, [(name, *(number(value, 2) for value in values), number(values.sum(), 2),
                                      f"{counts[name][0]}/{counts[name][1]}") for name, values in self.rollups.items()])
        self.group_name.addItems(self.rollups)
        self.draw_group()

    def draw_group(self):
        group = self.group_name.currentText()
        if group:
            self.rollup_chart.lines([chart_series(group, self.rollups[group], 0)], "TJ per gas day")
