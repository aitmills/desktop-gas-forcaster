"""Reusable Qt tables and interactive native plots."""

from datetime import timedelta

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QAbstractItemView, QHeaderView, QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

COLORS = ("#146b83", "#ba5424", "#6e4aa3", "#287542", "#9e3b70", "#4267b2", "#9a6d07", "#38796f")


def number(value, digits=3, suffix=""):
    return "—" if value is None else f"{value:,.{digits}f}{suffix}"


def label(message="", wrap=True):
    widget = QLabel(message)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(wrap)
    return widget


def table(headers, stretch=None):
    widget = QTableWidget(0, len(headers))
    widget.setHorizontalHeaderLabels(headers)
    widget.setAlternatingRowColors(True)
    widget.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    widget.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    widget.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    widget.verticalHeader().hide()
    header = widget.horizontalHeader()
    if stretch is None:
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    else:
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(stretch, QHeaderView.ResizeMode.Stretch)
    return widget


def populate(widget, rows):
    widget.clearContents()
    widget.setRowCount(len(rows))
    for row_index, row in enumerate(rows):
        for column, value in enumerate(row):
            item = QTableWidgetItem(str(value))
            item.setToolTip(str(value))
            widget.setItem(row_index, column, item)


class Plot(pg.PlotWidget):
    def __init__(self, *, dates=False, legend=True):
        super().__init__(axisItems={"bottom": pg.DateAxisItem(utcOffset=0)} if dates else None, background="#ffffff")
        self.getPlotItem().showGrid(x=True, y=True, alpha=.20)
        for side in ("bottom", "left"):
            self.getAxis(side).setPen("#84949d")
            self.getAxis(side).setTextPen("#344752")
        if legend:
            self.addLegend(brush="#f5f8fa", pen="#d5e0e6", labelTextColor="#172f3c")
        self.setMinimumHeight(135)

    def lines(self, traces, y_label):
        self.clear()
        self.setLabel("left", y_label)
        for name, points, field, color, width in traces:
            if not points:
                continue
            stamps = pd.to_datetime([point["timestamp"] for point in points], format="mixed", utc=True)
            seconds = stamps.as_unit("s").asi8
            values = np.asarray([point[field] for point in points], dtype=float)
            self.plot(seconds, values, name=name, pen=pg.mkPen(color, width=width), connect="finite")
        self.enableAutoRange()


class RunView(QWidget):
    def __init__(self):
        super().__init__()
        from PyQt6.QtWidgets import QComboBox, QHBoxLayout

        layout = QVBoxLayout(self)
        self.summary = label("Run selected models to compare day-ahead predictions with actual demand.")
        layout.addWidget(self.summary)
        controls = QHBoxLayout()
        controls.addWidget(label("Chart range"))
        self.range = QComboBox()
        for title, hours in (("24 hours", 24), ("7 days", 168), ("30 days", 720)):
            self.range.addItem(title, hours)
        self.range.setCurrentIndex(2)
        controls.addWidget(self.range)
        self.coverage = label()
        controls.addWidget(self.coverage, 1)
        layout.addLayout(controls)
        self.chart = Plot(dates=True)
        layout.addWidget(self.chart, 3)
        self.scores = table(["Model", "MAE", "RMSE", "WAPE", "sMAPE", "Bias", "R²"], stretch=0)
        self.scores.setMinimumHeight(130)
        layout.addWidget(self.scores, 1)
        self.runs = []
        self.range.currentIndexChanged.connect(self.redraw)

    def set_runs(self, runs, dataset="", note=""):
        self.runs = [run for run in runs if run["points"]]
        ranked = sorted(self.runs, key=lambda run: (run["metrics"].get("wape") is None, run["metrics"].get("wape") or 0))
        leader = ranked[0] if ranked and ranked[0]["metrics"].get("wape") is not None else None
        comparable = all(
            [point["timestamp"] for point in run["points"]] == [point["timestamp"] for point in self.runs[0]["points"]]
            for run in self.runs
        )
        mode = "Rolling day-ahead holdout" if any(run.get("horizon") == 24 for run in self.runs) else "Seasonal holdout"
        status = f"{dataset}  •  {mode}  •  {len(ranked)} model(s)"
        if leader and comparable and len(ranked) > 1:
            status += f"  •  Lowest WAPE: {leader['name']} ({number(leader['metrics']['wape'], 2, '%')})"
        if not comparable:
            status += "  •  Score periods differ"
        if note:
            status += "\n" + note
        self.summary.setText(status if ranked else "No predictions to display.")
        populate(self.scores, [(run["name"], *(number(run["metrics"].get(key), 2 if key in ("wape", "smape") else 4,
                       "%" if key in ("wape", "smape") else "") for key in ("mae", "rmse", "wape", "smape", "bias", "r2")))
                               for run in ranked])
        self.redraw()

    def redraw(self):
        actual = {point["timestamp"]: point for run in self.runs for point in run["points"]}
        if not actual:
            self.chart.clear()
            self.coverage.clear()
            return
        ordered = [actual[stamp] for stamp in sorted(actual)]
        times = pd.to_datetime([point["timestamp"] for point in ordered], format="mixed", utc=True)
        cutoff = times[-1] - timedelta(hours=self.range.currentData())
        kept = {point["timestamp"] for point, stamp in zip(ordered, times) if stamp > cutoff}
        shown = [point for point in ordered if point["timestamp"] in kept]
        self.coverage.setText(f"{len(shown):,} observations shown · scores use the full evaluation period")
        traces = [("Actual", shown, "actual", "#172f3c", 2.3)]
        for index, run in enumerate(self.runs):
            points = [point for point in run["points"] if point["timestamp"] in kept]
            traces.append((run["name"], points, "predicted", COLORS[index % len(COLORS)], 1.35))
        self.chart.lines(traces, "Demand")
