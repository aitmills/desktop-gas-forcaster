"""Exercise the Qt workflow against the bundled model and storage runtime."""

import os
import runpy
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
TEMP = TemporaryDirectory(prefix="udw-qt-test-")
os.environ["UDW_DATA_DIR"] = TEMP.name
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
runpy.run_path(str(ROOT / "launch.pyw"))

from PyQt6.QtCore import QEventLoop, Qt, QTimer
from PyQt6.sip import isdeleted
import numpy as np
import pandas as pd
from model_runner import normalise_records

from native_workbench.brisbane_weather import BrisbaneWeatherBundle, cached_weather, fetch_brisbane_weather
from native_workbench.forecast import BUILTINS, MODEL_NAMES, benchmark
from native_workbench.industrial import regime_forecast
from native_workbench.hourly_profiles import HourlyProfile, meter_shares
from native_workbench.operations import (
    current_origin, measured_vintages, series_forecast,
)
from native_workbench.regional_weather import now_hour
from native_workbench.scenarios import CLIMATES, CONNECTIONS, generate
from native_workbench.window import MainWindow, application
from native_workbench.workspace import load_run, run_history, write_csv


def wait(task, label):
    loop = QEventLoop()
    task.finished.connect(loop.quit)
    QTimer.singleShot(180_000, loop.quit)
    if task.isRunning():
        loop.exec()
    if not isdeleted(task) and task.isRunning():
        raise AssertionError(f"Timed out waiting for {label}.")


class NativeWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = application()
        cls.window = MainWindow(auto_refresh=False)
        cls.window.show()
        wait(cls.window.models.probe, "provider check")
        cls.app.processEvents()

    @classmethod
    def tearDownClass(cls):
        cls.window.close()
        TEMP.cleanup()

    def test_native_user_flow(self):
        window = self.window
        self.assertEqual(window.tabs.count(), 8)
        self.assertEqual(window.tabs.indexOf(window.scenarios), -1)
        self.assertEqual(window.models.available, set(BUILTINS) | set(MODEL_NAMES))
        climate, connection = list(CLIMATES)[1], list(CONNECTIONS)[-1]
        window.scenarios.climate.setCurrentText(climate)
        window.scenarios.connection.setCurrentText(connection)
        window.scenarios.regenerate()
        scenario = window.scenarios.records
        self.assertEqual(scenario, generate(climate, connection))
        self.assertGreater(len(window.scenarios.scatter.listDataItems()), 1)
        self.assertEqual(window.scenarios.matrix.rowCount(), 6)

        csv = Path(TEMP.name) / "test-gas.csv"
        write_csv(csv, scenario)
        window.data.load(csv)
        window.data.quick_button.click()
        self.assertIn("WAPE", window.data.quick_summary.text())
        self.assertEqual(window.models.name, "test-gas")
        self.assertEqual(window.tabs.tabText(4), "Weather")
        self.assertIn("duration-regime", window.models.ranked()[:2])
        window.models.selected = {"seasonal-naive-168", "linear-regression", "lightgbm", "gaussian-hmm", "duration-regime"}
        window.models.catalogue()
        window.models.run_button.click()
        wait(window.models.worker, "month-long Model Lab forecast")
        self.app.processEvents()
        view = window.models.view
        self.assertEqual(view.scores.rowCount(), 5, window.models.message.text())
        for index, size in ((2, 720), (0, 24), (1, 168), (2, 720)):
            view.range.setCurrentIndex(index)
            self.assertEqual([len(line.getData()[0]) for line in view.chart.listDataItems()], [size] * 6)
        self.assertFalse(window.models.schedule.isChecked())
        manifests = run_history()
        self.assertEqual(len(manifests), 1)
        path = manifests[0][0]
        self.assertTrue((path.parent / "predictions.parquet").is_file())
        window.history.open_selected()
        self.assertEqual(window.history.view.scores.rowCount(), 5)
        self.assertEqual(len(window.history.view.runs[0]["points"]), 720)
        for previous in (ROOT / "workspace-data" / "runs").glob("*/manifest.json"):
            self.assertGreater(len(load_run(previous)["runs"][0]["points"]), 0)
        window.events.range.setCurrentIndex(1)
        self.assertEqual(window.events.scores.rowCount(), 2)
        self.assertEqual(len(window.events.chart.listDataItems()[0].getData()[0]), 168)
        for run in load_run(path)["runs"]:
            if run["id"] in {"gaussian-hmm", "duration-regime"}:
                self.assertTrue(all(0 <= point["probability_on"] <= 1 for point in run["points"]))
                self.assertTrue(all(point["observed_state"] in (0, 1) for point in run["points"]))

    def test_all_estimators_and_common_short_holdout(self):
        rows = normalise_records(generate(next(iter(CLIMATES)), next(iter(CONNECTIONS)), 22))
        models = list(BUILTINS | MODEL_NAMES)
        runs, errors = benchmark(rows, models)
        self.assertFalse(errors, errors)
        self.assertEqual(len(runs), 17)
        self.assertTrue(all(len(run["points"]) == 24 for run in runs))
        self.assertEqual(len({run["points"][0]["timestamp"] for run in runs}), 1)

    def test_industrial_forecast_origin_ignores_future_demand(self):
        rows = generate(next(iter(CLIMATES)), "Industrial batch process", days=45)
        demand = np.array([row["demand_gj_h"] for row in rows])
        start = len(demand) - 48
        changed = demand.copy()
        changed[start:start + 24] += 100
        for duration_aware in (False, True):
            predicted, probability = regime_forecast(demand, start, 24, duration_aware)
            other_predicted, other_probability = regime_forecast(changed, start, 24, duration_aware)
            np.testing.assert_allclose(predicted[:24], other_predicted[:24])
            np.testing.assert_allclose(probability[:24], other_probability[:24])

    def test_weather_download_fallback_cache_and_matching(self):
        stamps = ["20260103100000", "20260103103000"]
        payload = {"observations": {"data": [{"local_date_time_full": stamp, "air_temp": temp,
                   "wind_spd_kmh": 7, "rel_hum": 60} for stamp, temp in zip(stamps, (20, 22))]}}
        days = pd.date_range(pd.Timestamp.now(tz="Australia/Brisbane").date(), periods=7)
        forecast = pd.DataFrame({"date": days, "min_temp": 20, "max_temp": 27, "wind_speed": 10, "humidity": 55})
        cache = Path(TEMP.name) / "weather-test"
        with patch("native_workbench.brisbane_weather._get_json", return_value=payload), \
             patch("native_workbench.brisbane_weather.fetch_historical_weather_once", return_value=pd.DataFrame()), \
             patch("native_workbench.brisbane_weather.fetch_bom_forecast", side_effect=ValueError("offline")), \
             patch("native_workbench.brisbane_weather.fetch_open_meteo_forecast", return_value=forecast):
            bundle = fetch_brisbane_weather(cache_dir=cache)
        self.assertEqual(len(bundle.forecast), 7)
        self.assertEqual(bundle.hourly.iloc[0]["temperature_c"], 21)
        self.assertIn("Open-Meteo", bundle.forecast_source)
        with patch("native_workbench.brisbane_weather._get_json", side_effect=ValueError("offline")), \
             patch("native_workbench.brisbane_weather.fetch_historical_weather_once", side_effect=ValueError("offline")), \
             patch("native_workbench.brisbane_weather.fetch_bom_forecast", side_effect=ValueError("offline")), \
             patch("native_workbench.brisbane_weather.fetch_open_meteo_forecast", side_effect=ValueError("offline")):
            cached = fetch_brisbane_weather(cache_dir=cache)
        self.assertIn("Cached", cached.forecast_source)
        self.assertEqual(cached_weather(cache).forecast_source, cached.forecast_source)
        self.window.weather.render_bundle(bundle)
        record = {"timestamp": "2026-01-03T00:00:00Z", "timestampValue": pd.Timestamp("2026-01-03T00:00:00Z"), "demand": 11}
        merged, count = self.window.weather.merge([record])
        self.assertEqual(count, 1)
        self.assertEqual(merged[0]["temperature_c"], 21)
        self.assertEqual(merged[0]["demand"], 11)

    def test_seven_day_weather_chart_and_scoring(self):
        window = self.window
        app = window.operations
        origin = current_origin("h")
        index = pd.date_range(origin - pd.Timedelta(days=65), periods=24 * 75, freq="h")
        temperature = pd.Series(17 + np.sin(np.arange(len(index)) / 11) * 5, index=index)
        measured = temperature.loc[temperature.index < origin] * 2 + 10
        app.issued_weather = now_hour()
        app.temperatures["Brisbane"] = temperature.tz_localize("UTC")
        key = ("csv", "Live test meter", "DEMAND")
        app.set_series(key, "Live test meter", measured, "h")
        app.test.setChecked(False)
        for index in range(app.models.count()):
            item = app.models.item(index)
            item.setCheckState(Qt.CheckState.Checked if item.data(Qt.ItemDataRole.UserRole) in
                               {"ridge-regression", "seasonal-naive-168"} else Qt.CheckState.Unchecked)
        app.run_button.click()
        wait(app.worker, "seven-day chart")
        self.app.processEvents()
        self.assertEqual(sorted(app.forecasts), ["ridge-regression", "seasonal-naive-168"], app.operation_status.text())
        self.assertEqual([len(line.getData()[0]) for line in app.forecast_chart.listDataItems()], [168, 168])
        changed = temperature.copy()
        changed.loc[changed.index > origin] += 4
        response = series_forecast("ridge-regression", measured, changed, origin, "h")
        self.assertGreater(float((response - app.forecasts["ridge-regression"]).mean()), 1)
        actual = app.forecasts["ridge-regression"] + 1
        joined, scores = measured_vintages(app.vintages, key, actual, "h")
        self.assertEqual(len(joined), 336)
        self.assertEqual(set(scores.lead), set(range(1, 8)))
        only_ridge = scores.loc[scores.model == "ridge-regression"]
        np.testing.assert_allclose(only_ridge.mae, 1)

    def test_hourly_profiles_conserve_daily_totals(self):
        app = self.window.operations
        day = pd.Timestamp("2026-11-02")
        start_utc = day - pd.Timedelta(hours=4)
        hours = pd.date_range(start_utc, periods=24 * 18, freq="h")
        meter = pd.Series(np.tile(np.arange(1., 25.), 18), index=hours)
        key = ("test-facility", "test-point", "DELIVERY")
        app.meters.save(key, meter)
        issued = start_utc + pd.Timedelta(days=17, hours=3)
        trained = meter_shares(app.meters.load(key), 6, issued)
        self.assertEqual(len(trained), 17)
        self.assertNotIn(day + pd.Timedelta(days=17), trained.index)
        learned = HourlyProfile("industrial", 6, trained)
        fallback = HourlyProfile("distribution", 6, pd.DataFrame())
        dates = pd.date_range(day + pd.Timedelta(days=25), periods=7)
        daily = pd.Series([24.3, 48., 72.2, 0., .002, 13., 23.], index=dates)
        estimate = learned.allocate(daily)
        self.assertEqual(len(estimate), 168)
        self.assertEqual(estimate.index[0], dates[0] - pd.Timedelta(hours=4))
        self.assertIn("Meter-derived", learned.source)
        np.testing.assert_allclose(estimate.iloc[:24].values, daily.iloc[0] * np.arange(1., 25.) / 300)
        temperature = pd.Series(2 + np.sin(np.arange(168) / 4) * 5, index=estimate.index)
        inferred = fallback.allocate(daily, temperature)
        self.assertGreater(inferred.iloc[:24].std(), .01)
        self.assertIn("Estimated", fallback.source)
        self.assertFalse(np.allclose(fallback.allocate(daily), inferred))
        for series in (estimate, inferred):
            self.assertTrue((series >= 0).all())
            np.testing.assert_allclose(series.to_numpy().reshape(7, 24).sum(axis=1), daily, rtol=1e-14)
        app.set_series(key, "Metered industrial test connection", daily, "D")
        app.profile, app.forecasts = learned, {"seasonal-naive-168": daily}
        app.resolution.setCurrentIndex(0)
        app.draw_forecast()
        self.assertIn("Meter-derived", app.profile_status.text())
        np.testing.assert_allclose(app.forecast_chart.listDataItems()[0].getData()[1], estimate)


if __name__ == "__main__":
    unittest.main(argv=sys.argv, verbosity=2)
