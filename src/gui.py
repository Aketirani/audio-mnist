import copy
import csv
import ctypes
import datetime
import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import yaml
from PIL import Image, ImageDraw, ImageTk
from sklearn.metrics import balanced_accuracy_score

from src.utilities.setup import Setup


class GUI:
    """AudioMNIST graphical interface."""

    modes = (
        ("Data Preparation", "process", "-d"),
        ("Feature Engineering", "reduction", "-f"),
        ("Data Splitting", "split", "-s"),
        ("Model Tuning", "optimization", "-u"),
        ("Model Training", "training", "-t"),
        ("Model Prediction", "prediction", "-p"),
        ("Save to PostgreSQL", "upload", "-q"),
    )

    def __init__(self, root: tk.Tk):
        self.root = root
        self.SU = Setup("config.yaml")
        self.config = self.SU.read_config()
        self.defaults = {"config": copy.deepcopy(self.config)}
        for key in ("model_param", "model_hyperparam"):
            self.defaults[self.config["param"][key]] = self.SU.read_file(
                self.SU.set_param_path(), self.config["param"][key]
            )
        self.parameters = copy.deepcopy(self.defaults)
        self.colors = {
            "white": "#FFFFFF",
            "section": "#EFF4F8",
            "accent": "#315E80",
            "text": "#1E293B",
            "muted": "#475569",
            "border": "#CCD5DF",
            "selected": "#D6E6F5",
            "run": "#267345",
            "stop": "#B54842",
            "run_disabled": "#ADCBBB",
            "stop_disabled": "#E3B7B5",
            "navigation": "#EDEFF2",
        }
        self.selected = [False] * len(self.modes)
        self.process = None
        self.closing = False
        self.history_log = []
        self.icons = {}
        self.page = None

        root.title("AudioMNIST GUI")
        width = min(800, root.winfo_screenwidth() - 40)
        height = min(820, root.winfo_screenheight() - 80)
        x = 40
        y = max(0, (root.winfo_screenheight() - height) // 2 - 40)
        root.geometry(f"{width}x{height}+{x}+{y}")
        root.minsize(min(680, width), min(480, height))
        root.configure(bg=self.colors["white"])
        root.protocol("WM_DELETE_WINDOW", self.exit_app)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(
            "Audio.Horizontal.TProgressbar",
            background=self.colors["accent"],
            troughcolor="#DDE8ED",
            bordercolor="#DDE8ED",
            thickness=7,
        )
        self.create_menu()
        self.main = tk.Frame(root, bg=self.colors["white"], padx=10, pady=6)
        self.main.pack(fill=tk.BOTH, expand=True)
        self.create_widgets()

    def label(self, parent, text="", bold=False, size=10, bg=None, fg=None, **kwargs):
        return tk.Label(
            parent,
            text=text,
            bg=bg or parent["bg"],
            fg=fg or self.colors["text"],
            font=("Segoe UI", size, "bold" if bold else "normal"),
            **kwargs,
        )

    def icon(self, name):
        if name not in self.icons:
            path = os.path.join(self.SU.set_img_path(), "icons", f"{name}.png")
            if name in ("save", "history", "process"):
                image = Image.new("RGBA", (24, 24))
                draw = ImageDraw.Draw(image)
                color = self.colors["accent"]
                if name == "process":
                    draw.line([(12, 21), (3, 21), (3, 3), (12, 3), (17, 8), (17, 10)], fill=color, width=2)
                    draw.line([(12, 3), (12, 8), (17, 8)], fill=color, width=2)
                    draw.ellipse((13, 12, 21, 20), outline=color, width=2)
                    for dx, dy in ((0, -6), (0, 6), (-6, 0), (6, 0), (-4, -4), (4, 4), (-4, 4), (4, -4)):
                        draw.line([(17 + dx * 0.6, 16 + dy * 0.6), (17 + dx, 16 + dy)], fill=color, width=2)
                elif name == "save":
                    draw.line([(4, 3), (17, 3), (21, 7), (21, 21), (3, 21), (3, 3), (4, 3)], fill=color, width=2)
                    draw.rectangle((7, 3, 16, 9), outline=color, width=2)
                    draw.rectangle((7, 14, 17, 21), outline=color, width=2)
                else:
                    draw.arc((3, 3, 21, 21), 210, 510, fill=color, width=2)
                    draw.line([(3, 3), (3, 10), (10, 10)], fill=color, width=2)
                    draw.line([(12, 6), (12, 12), (16, 15)], fill=color, width=2)
                self.icons[name] = ImageTk.PhotoImage(image)
            else:
                with Image.open(path) as image:
                    self.icons[name] = ImageTk.PhotoImage(image)
        return self.icons[name]

    def button(self, parent, text, command, icon=None, color=None, **kwargs):
        background = color or self.colors["white"]
        foreground = self.colors["white"] if color else self.colors["accent"]
        options = dict(
            text=text,
            command=command,
            bg=background,
            fg=foreground,
            activebackground=background,
            activeforeground=foreground,
            disabledforeground=foreground,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=self.colors["border"],
            font=("Segoe UI", 9),
            padx=6,
            pady=3,
            cursor="hand2",
        )
        options.update(kwargs)
        if icon:
            options["image"] = self.icon(icon)
            options.setdefault("compound", tk.TOP)
        return tk.Button(parent, **options)

    def create_menu(self):
        menu = tk.Menu(self.root)
        menu.add_command(label="About", command=self.show_about)
        self.root.config(menu=menu)

    def section(self, title, parent=None):
        frame = tk.Frame(parent or self.main, bg=self.colors["section"], padx=6, pady=4)
        frame.pack(fill=tk.X, pady=(0, 4))
        self.label(frame, title, bold=True, fg=self.colors["accent"]).pack(anchor="w")
        return frame

    def cards(self, parent, entries):
        row = tk.Frame(parent, bg=parent["bg"])
        row.pack(fill=tk.X, pady=(3, 0))
        buttons = []
        for i, (name, icon, command) in enumerate(entries):
            button = self.button(row, name, command, icon=icon)
            button.grid(row=0, column=i, sticky="nsew", padx=2)
            row.columnconfigure(i, weight=1, uniform="cards")
            buttons.append(button)
        return buttons

    def create_widgets(self):
        self.label(
            self.main, "Gender Recognition By Voice Analysis", bold=True, size=17
        ).pack(pady=(2, 4))
        with Image.open(
            os.path.join(self.SU.set_img_path(), self.config["image"]["logo"])
        ) as image:
            image = image.convert("RGBA")
            image = image.resize((650, round(image.height * 650 / image.width)), Image.LANCZOS)
            image.thumbnail((650, 155), Image.LANCZOS)
            self.hero = ImageTk.PhotoImage(image)
        self.label(self.main, image=self.hero).pack()
        self.label(
            self.main,
            "Classify voices using acoustic features and XGBoost.",
            size=10,
            fg=self.colors["muted"],
        ).pack(pady=(2, 4))

        execution = self.section("Execution Modes")
        entries = [
            (name, icon, lambda i=i: self.toggle_mode(i))
            for i, (name, icon, _) in enumerate(self.modes)
        ]
        self.mode_buttons = self.cards(execution, entries[:4]) + self.cards(
            execution, entries[4:]
        )

        resources = self.section("Project Resources")
        self.resource_buttons = self.cards(
            resources,
            [
                ("Data", "data", self.show_data),
                ("Parameters", "parameters", self.show_parameters),
                ("Results", "results", self.show_results),
                ("Plots", "plots", self.show_plots),
            ],
        )

        log = tk.Frame(self.main, bg=self.colors["section"], padx=6, pady=4)

        heading = tk.Frame(log, bg=log["bg"])
        heading.pack(fill=tk.X, pady=(0, 5))
        self.label(heading, "Execution Log", bold=True, fg=self.colors["accent"]).pack(
            side=tk.LEFT
        )
        self.clear_button = self.button(
            heading, "", self.clear_log, icon="clear", padx=4, pady=2
        )
        self.history_button = self.button(heading, "", self.show_history, icon="history", padx=4, pady=2)
        self.save_button = self.button(heading, "", self.save_output, icon="save", padx=4, pady=2)
        for button in (self.history_button, self.save_button, self.clear_button):
            button.pack(side=tk.RIGHT, padx=2)
        self.elapsed = self.label(heading, "Elapsed: 00:00:00", fg=self.colors["muted"])
        self.elapsed.pack(side=tk.RIGHT, padx=8)
        self.output_text = self.text_area(
            log, "Select execution modes and click Run.", height=3, scrollbar=True
        )

        footer = tk.Frame(self.main, bg=self.colors["white"])
        footer.pack(side=tk.BOTTOM, fill=tk.X)
        status = tk.Frame(footer, bg=self.colors["white"])
        status.pack(fill=tk.X, pady=(2, 5))
        self.status = self.label(status, "● Ready", bold=True, fg=self.colors["run"])
        self.status.pack(side=tk.LEFT)
        self.stage_label = self.label(
            status, "No Stages Started", fg=self.colors["muted"]
        )
        self.stage_label.pack(side=tk.RIGHT)
        self.progress = ttk.Progressbar(
            footer, style="Audio.Horizontal.TProgressbar", maximum=1, value=0
        )
        self.progress.pack(fill=tk.X, pady=(0, 5))

        actions = tk.Frame(footer, bg=self.colors["white"])
        actions.pack( fill=tk.X)
        self.run_button = self.button(
            actions, "Run", self.run_pipeline, color=self.colors["run"]
        )
        self.stop_button = self.button(
            actions, "Stop", self.stop_pipeline, color=self.colors["stop"]
        )
        self.close_button = self.button(
            actions, "Close", self.exit_app, color=self.colors["accent"]
        )
        for i, button in enumerate(
            (self.run_button, self.stop_button, self.close_button)
        ):
            button.grid(row=0, column=i, sticky="ew", padx=3, ipady=1)
            actions.columnconfigure(i, weight=1, uniform="actions")
        log.pack(fill=tk.BOTH, expand=True, pady=(0, 4))
        self.update_controls()
        self.root.update_idletasks()
        self.root.minsize(min(self.root.winfo_reqwidth(), self.root.winfo_screenwidth() - 40), min(self.root.winfo_reqheight(), self.root.winfo_screenheight() - 100))

    def text_area(self, parent, content, height=10, scrollbar=True):
        frame = tk.Frame(parent, bg=parent["bg"])
        frame.pack(fill=tk.BOTH, expand=True)
        text = tk.Text(
            frame,
            height=height,
            wrap=tk.WORD,
            font=("Consolas", 9),
            bg=self.colors["white"],
            fg=self.colors["text"],
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=self.colors["border"],
            padx=8,
            pady=6,
        )
        if scrollbar:
            scroll = ttk.Scrollbar(frame, command=text.yview)
            text.config(yscrollcommand=scroll.set)
            scroll.pack(side=tk.RIGHT, fill=tk.Y)
        text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        text.insert(tk.END, content)
        text.config(state=tk.DISABLED)
        return text

    def create_page(self, title):
        if self.process is not None:
            return None
        self.show_main()
        self.main.pack_forget()
        self.page = tk.Frame(self.root, bg=self.colors["white"], padx=10, pady=6)
        self.page.pack(fill=tk.BOTH, expand=True)
        header = tk.Frame(self.page, bg=self.colors["white"])
        header.pack(fill=tk.X, pady=(0, 10))
        header.columnconfigure(0, minsize=90)
        header.columnconfigure(1, weight=1)
        header.columnconfigure(2, minsize=90)
        self.button(
            header, "Back", self.show_main, icon="previous", compound=tk.LEFT,
            bg=self.colors["navigation"], activebackground=self.colors["navigation"],
        ).grid(row=0, column=0, sticky="ew")
        self.label(header, title, bold=True, size=17).grid(row=0, column=1)
        tk.Frame(header, width=90, bg=header["bg"]).grid(row=0, column=2)
        return self.page

    def show_main(self):
        if self.page is not None:
            self.page.destroy()
            self.page = None
        if not self.main.winfo_ismapped():
            self.main.pack(fill=tk.BOTH, expand=True)

    def show_text(self, title, content):
        page = self.create_page(title)
        if page is not None:
            self.text_area(page, content)

    def show_about(self):
        page = self.create_page("About")
        if page is None:
            return
        content = self.read_text("about")
        project, details = content.split("Author:", 1)
        author, description = details.split("Description:", 1)
        description, copyright = description.rsplit("©", 1)
        self.info_section(page, "Project Information", [
            ("Project", project.strip()),
            ("Author", author.strip()),
            ("Description", description.strip()),
            ("Copyright", "© " + copyright.strip()),
        ])

    def read_text(self, key):
        path = os.path.join(self.SU.set_txt_path(), self.config["text"][key])
        with open(path, encoding="utf-8") as file:
            return file.read().replace("**", "")

    def show_data(self):
        page = self.create_page("Data")
        if page is None:
            return
        for title, rows in (
            ("Dataset", [
                ("Audio", "30,000 recordings of spoken digits from 60 speakers."),
                ("Prepared", "52 acoustic features extracted from each recording."),
                ("Engineered", f"Up to {self.parameters['config']['feature_count']} selected acoustic features."),
                ("Predicted", "3,000 test recordings from six unseen speakers."),
            ]),
            ("Model Features", [
                ("Time Domain", "Statistical measures, zero-crossing rate and entropy."),
                ("Frequency Domain", "FFT statistics, spectral flatness and centroid."),
                ("Voice Features", "Pitch, spectral bandwidth, roll-off and 13 MFCC means and standard deviations."),
            ]),
            ("Classification", [
                ("Target", "Female (0) and Male (1)."),
                ("Speaker ID", "Metadata used for speaker-disjoint evaluation."),
            ]),
        ):
            self.info_section(page, title, rows)

    def info_section(self, page, title, rows):
        section = self.section(title, page)
        section.columnconfigure(1, weight=1)
        body = tk.Frame(section, bg=section["bg"])
        body.pack(fill=tk.X, pady=(4, 2))
        detailed = any(len(row) == 3 for row in rows)
        body.columnconfigure(2 if detailed else 1, weight=1)
        if detailed:
            body.columnconfigure(1, minsize=125)
        for i, row in enumerate(rows):
            name, value = row[:2]
            self.label(body, name, bold=True, anchor="w", width=22).grid(
                row=i, column=0, sticky="nw", pady=3
            )
            label = self.label(body, value, anchor="w", justify=tk.LEFT)
            label.grid(row=i, column=1, sticky="ew", pady=3)
            if detailed:
                description = self.label(body, row[2] if len(row) == 3 else "", anchor="w", justify=tk.LEFT, fg=self.colors["muted"])
                description.grid(row=i, column=2, sticky="ew", padx=(8, 0), pady=3)
                description.bind("<Configure>", lambda event, widget=description: widget.config(wraplength=max(100, event.width)))
            else:
                label.bind("<Configure>", lambda event, widget=label: widget.config(wraplength=max(100, event.width)))

    def show_parameters(self):
        page = self.create_page("Parameters")
        if page is None:
            return
        footer = tk.Frame(page, bg=page["bg"])
        footer.pack(side=tk.BOTTOM, fill=tk.X)
        message = self.label(footer, "Changes take effect when you click Apply.")
        message.pack(pady=4)
        canvas = tk.Canvas(page, bg=self.colors["section"], highlightthickness=0)
        scroll = ttk.Scrollbar(page, orient=tk.VERTICAL, command=canvas.yview)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        canvas.config(yscrollcommand=scroll.set)
        form = tk.Frame(canvas, bg=self.colors["section"], padx=8, pady=4)
        window = canvas.create_window((0, 0), window=form, anchor="nw")
        def resize_form(event=None):
            canvas.itemconfigure(window, width=canvas.winfo_width())
            canvas.configure(scrollregion=canvas.bbox("all"))
            if form.winfo_reqheight() > canvas.winfo_height():
                if not scroll.winfo_manager():
                    scroll.pack(side=tk.RIGHT, fill=tk.Y, before=canvas)
            elif scroll.winfo_manager():
                scroll.pack_forget()
                canvas.yview_moveto(0)

        form.bind("<Configure>", resize_form)
        canvas.bind("<Configure>", resize_form)
        groups = [
            ("Data Splitting & Feature Engineering", "config",
             [("split", "val"), ("split", "test"), ("seed",), ("threshold", "corr"), ("feature_count",)]),
        ]
        for title, key in (("Model Parameters", "model_param"), ("Tuning Grid", "model_hyperparam")):
            name = self.config["param"][key]
            groups.append((title, name, [(k,) for k in self.defaults[name]]))
        fields = []
        row = 0
        form.columnconfigure(0, weight=1)
        form.columnconfigure(1, weight=1)
        for title, name, keys in groups:
            self.label(form, title, bold=True, fg=self.colors["accent"]).grid(
                row=row, column=0, columnspan=2, sticky="w", pady=(4, 2)
            )
            row += 1
            for key in keys:
                label = {"val": "Validation Fraction", "test": "Test Fraction",
                         "corr": "Correlation Threshold"}.get(key[-1], key[-1].replace("_", " ").title())
                self.label(form, label, bold=True, size=10).grid(row=row, column=0, sticky="w")
                entry = ttk.Entry(form)
                entry.grid(row=row, column=1, sticky="ew", pady=1)
                entry.bind("<KeyRelease>", lambda _: message.config(text="Changes not applied."))
                fields.append((name, key, entry))
                row += 1

        def fill(values):
            for name, key, entry in fields:
                value = values[name]
                for part in key:
                    value = value[part]
                entry.delete(0, tk.END)
                entry.insert(0, str(value))

        def restore():
            fill(self.defaults)
            message.config(text="Defaults restored. Click Apply to use them.")

        def apply():
            values = copy.deepcopy(self.defaults)
            try:
                for name, key, entry in fields:
                    target = values[name]
                    for part in key[:-1]:
                        target = target[part]
                    original = target[key[-1]]
                    value = yaml.safe_load(entry.get())
                    if type(value) is not type(original) and not (
                        type(original) is float and type(value) is int
                    ):
                        raise ValueError(f"Invalid value for {key[-1]}")
                    if isinstance(original, list):
                        if not value or any(type(v) is not type(original[0]) for v in value):
                            raise ValueError(f"Invalid tuning grid for {key[-1]}")
                    target[key[-1]] = value
                config = values["config"]
                val, test = config["split"]["val"], config["split"]["test"]
                if not (0 < val < 1 and 0 < test < 1 and val + test < 1):
                    raise ValueError("Validation and test fractions must be positive and sum to less than 1.")
                if not 0 < config["threshold"]["corr"] <= 1 or not 0 <= config["seed"] < 2**32:
                    raise ValueError("Invalid correlation threshold or seed.")
                if not 1 <= config["feature_count"] <= 52:
                    raise ValueError("Feature count must be between 1 and 52.")
                for key in ("model_param", "model_hyperparam"):
                    model = values[self.config["param"][key]]
                    for param in ("learning_rate", "max_depth", "n_estimators", "scale_pos_weight"):
                        if param not in model:
                            continue
                        candidates = model[param] if isinstance(model[param], list) else [model[param]]
                        if any(not 0 < v < float("inf") for v in candidates):
                            raise ValueError(f"{param} must be positive and finite.")
                self.parameters = values
                message.config(text="Parameters applied.")
            except (ValueError, yaml.YAMLError) as error:
                messagebox.showerror("Invalid Parameters", str(error))
                message.config(text="Parameters not applied.")

        fill(self.parameters)
        self.button(footer, "Restore Defaults", restore).pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.button(footer, "Apply", apply, color=self.colors["run"]).pack(side=tk.LEFT, fill=tk.X, expand=True)

    def show_results(self):
        lines = []
        predicted = os.path.join(
            self.SU.set_data_path(), self.config["data"]["predicted"]
        )
        try:
            with open(predicted, encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            target, prediction = self.config["target"], self.config["predicted"]
            if rows:
                actual = [int(float(row[target])) for row in rows]
                predicted = [int(float(row[prediction])) for row in rows]
                correct = sum(a == p for a, p in zip(actual, predicted))
                lines.extend([
                    "Saved Predictions",
                    f"Recordings: {len(rows)}",
                    f"Recording Accuracy: {correct / len(rows):.2%}",
                    f"Balanced Accuracy: {balanced_accuracy_score(actual, predicted):.2%}",
                ])
                if "speaker_id" in rows[0]:
                    speakers = {}
                    for row, a, p in zip(rows, actual, predicted):
                        speakers.setdefault(row["speaker_id"], []).append((a, p))
                    correct = sum(
                        (sum(p for _, p in records) / len(records) >= 0.5) == records[0][0]
                        for records in speakers.values()
                    )
                    lines.extend([
                        f"Speakers: {len(speakers)}",
                        f"Speaker Accuracy: {correct / len(speakers):.2%}",
                    ])
                lines.append("")
        except (OSError, KeyError, ValueError) as error:
            lines.extend([f"Predictions unavailable: {error}", ""])
        try:
            params = self.SU.read_file(
                self.SU.set_result_path(), self.config["result"]["model_param_best"]
            )
            lines.append("Saved Best Parameters")
            lines.extend(f"{key}: {value}" for key, value in params.items())
        except (OSError, ValueError) as error:
            lines.append(f"Tuning results unavailable: {error}")
        try:
            metrics = self.SU.read_file(
                self.SU.set_result_path(), self.config["result"]["model_res"]
            )
            lines.append("\nSaved Model Metrics")
            best = metrics.get("best_iteration")
            if best is not None:
                lines.append(f"Best Iteration: {best + 1}")
            if "decision_threshold" in metrics:
                lines.append(f"Decision Threshold: {metrics['decision_threshold']:.2f}")
            for key, name in (
                ("validation_0", "Training"),
                ("validation_1", "Validation"),
            ):
                values = metrics[key]
                if values.get("accuracy"):
                    lines.append(f"{name} Accuracy: {values['accuracy'][best if best is not None else -1]:.2%}")
                if values.get("logloss"):
                    lines.append(f"{name} Log Loss: {values['logloss'][best if best is not None else -1]:.4f}")
        except (OSError, KeyError, TypeError, ValueError) as error:
            lines.append(f"Training metrics unavailable: {error}")
        page = self.create_page("Results")
        if page is None:
            return
        title, rows = None, []
        descriptions = {
            "Recordings": "Test audio samples",
            "Recording Accuracy": "Correctly classified recordings",
            "Balanced Accuracy": "Mean recall across both classes",
            "Speakers": "Unseen test speakers",
            "Speaker Accuracy": "Correct speakers by majority vote",
            "Learning Rate": "Boosting step size",
            "Max Depth": "Maximum tree depth",
            "N Estimators": "Number of boosting rounds",
            "Objective": "Binary classification loss",
            "Scale Pos Weight": "Weight of the male class",
            "Tree Method": "Histogram-based tree construction",
            "Best Iteration": "Round with lowest validation loss",
            "Decision Threshold": "Male-class probability cutoff",
            "Training Accuracy": "Training accuracy at cutoff 0.5",
            "Training Log Loss": "Training probability error",
            "Validation Accuracy": "Validation accuracy at cutoff 0.5",
            "Validation Log Loss": "Validation probability error",
        }
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.startswith("Saved ") and ":" not in line:
                if title:
                    self.info_section(page, title, rows)
                title, rows = line.removeprefix("Saved "), []
            else:
                name, separator, value = line.partition(":")
                name = name.replace("_", " ").title()
                value = value.strip() if separator else ""
                rows.append((name, value, descriptions.get(name, "")))
        if rows:
            self.info_section(page, title or "Results", rows)

    def show_plots(self):
        page = self.create_page("Plots")
        if page is None:
            return
        path = self.SU.set_plot_path()
        self.plot_files = (
            sorted(
                os.path.join(path, name)
                for name in os.listdir(path)
                if name.lower().endswith(".png")
            )
            if os.path.isdir(path)
            else []
        )
        if not self.plot_files:
            self.label(page, "No plots available.").pack(pady=20)
            return
        self.plot_index = 0
        self.plot_label = self.label(page)
        navigation = tk.Frame(page, bg=page["bg"])
        navigation.pack(side=tk.BOTTOM, fill=tk.X, pady=8)
        self.plot_count = self.label(navigation, fg=self.colors["muted"])
        self.plot_count.pack(fill=tk.X, pady=(0, 6))
        buttons = tk.Frame(navigation, bg=page["bg"])
        buttons.pack(fill=tk.X)
        for i, (name, icon, offset) in enumerate((
            ("Previous", "previous", -1), ("Next", "next", 1)
        )):
            self.button(
                buttons, name, lambda offset=offset: self.change_plot(offset),
                icon=icon, compound=tk.LEFT, bg=self.colors["navigation"], activebackground=self.colors["navigation"],
            ).grid(row=0, column=i, sticky="ew", padx=3, ipady=3)
            buttons.columnconfigure(i, weight=1, uniform="navigation")
        self.plot_label.pack(fill=tk.BOTH, expand=True)
        self.change_plot(0)
        page.bind("<Configure>", lambda _: self.change_plot(0))

    def change_plot(self, offset):
        self.plot_index = (self.plot_index + offset) % len(self.plot_files)
        with Image.open(self.plot_files[self.plot_index]) as image:
            image.thumbnail(
                (
                    max(200, self.root.winfo_width() - 50),
                    max(200, self.root.winfo_height() - 180),
                ),
                Image.LANCZOS,
            )
            self.plot_photo = ImageTk.PhotoImage(image)
        self.plot_label.config(image=self.plot_photo)
        self.plot_count.config(text=f"{os.path.splitext(os.path.basename(self.plot_files[self.plot_index]))[0].replace(chr(95), chr(32)).title()}  ·  {self.plot_index + 1} / {len(self.plot_files)}")

    def toggle_mode(self, index):
        self.selected[index] = not self.selected[index]
        self.update_controls()

    def update_controls(self):
        running = self.process is not None
        for button, selected in zip(self.mode_buttons, self.selected):
            background = self.colors["selected"] if selected else self.colors["white"]
            button.config(
                bg=background,
                activebackground=background,
                font=("Segoe UI", 9, "bold" if selected else "normal"),
                state=tk.DISABLED if running else tk.NORMAL,
            )
        for button in (*self.resource_buttons, self.clear_button, self.history_button, self.save_button):
            button.config(state=tk.DISABLED if running else tk.NORMAL)
        enabled = not running and any(self.selected)
        self.run_button.config(
            state=tk.NORMAL if enabled else tk.DISABLED,
            bg=self.colors["run" if enabled else "run_disabled"],
        )
        self.stop_button.config(
            state=tk.NORMAL if running else tk.DISABLED,
            bg=self.colors["stop" if running else "stop_disabled"],
        )

    def clear_log(self):
        self.output_text.config(state=tk.NORMAL)
        self.output_text.delete("1.0", tk.END)
        self.output_text.config(state=tk.DISABLED)

    def log(self, message):
        self.output_text.config(state=tk.NORMAL)
        self.output_text.insert(tk.END, message)
        self.output_text.see(tk.END)
        self.output_text.config(state=tk.DISABLED)

    def save_output(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text Files", "*.txt")],
            initialfile=datetime.datetime.now().strftime("run_%d%m%Y_%H%M%S.txt"),
        )
        if path:
            with open(path, "w", encoding="utf-8") as file:
                file.write(self.output_text.get("1.0", "end-1c"))

    def show_history(self):
        content = "\n\n".join(self.history_log) or "No runs recorded."
        self.show_text("History", content)

    def run_pipeline(self):
        if self.process is not None or not any(self.selected):
            return
        if self.selected[-1] and not messagebox.askyesno(
            "PostgreSQL", "Replace the configured PostgreSQL tables?"
        ):
            return
        command = [sys.executable, "-u", "-m", "src.audio_mnist"]
        for (_, _, flag), selected in zip(self.modes, self.selected):
            command.extend([flag, str(selected).lower()])
        self.clear_log()
        try:
            self.process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=self.SU.root,
                env={**os.environ, "PYTHONIOENCODING": "utf-8",
                     "AUDIOMNIST_PARAMETERS": json.dumps(self.parameters)},
            )
        except OSError as error:
            self.log(f"Error: {error}")
            self.status.config(text="● Failed", fg=self.colors["stop"])
            return

        effective = self.selected.copy()
        effective[2] = effective[2] or any(effective[3:6])
        self.stages = [
            mode[0] for mode, enabled in zip(self.modes, effective) if enabled
        ]
        self.stage_index = -1
        self.progress.config(maximum=len(self.stages), value=0)
        self.stage_label.config(text=f"0/{len(self.stages)} Stages Completed")
        self.status.config(text="● Running", fg=self.colors["accent"])
        self.started = time.monotonic()
        self.elapsed.config(text="Elapsed: 00:00:00")
        self.stopped = False
        self.messages = queue.SimpleQueue()
        self.log("Running application...\n")
        self.update_controls()
        threading.Thread(target=self.read_output, daemon=True).start()
        self.root.after(100, self.poll_output)

    def read_output(self):
        with self.process.stdout as stream:
            for line in stream:
                self.messages.put(line)
        self.messages.put(None)

    def poll_output(self):
        elapsed = int(time.monotonic() - self.started)
        self.elapsed.config(
            text=f"Elapsed: {elapsed // 3600:02}:{elapsed // 60 % 60:02}:{elapsed % 60:02}"
        )
        batch = []
        for _ in range(200):
            if self.messages.empty():
                break
            line = self.messages.get()
            if line is None:
                code = self.process.poll()
                if code is None:
                    self.messages.put(None)
                    break
                self.log("".join(batch))
                self.finish_run(code)
                return
            stage = line.strip().removesuffix("...")
            if stage.lower() == "save to postgresql":
                stage = "Save to PostgreSQL"
            if stage in self.stages and self.stages.index(stage) > self.stage_index:
                self.stage_index = self.stages.index(stage)
                self.progress.config(value=self.stage_index)
                self.stage_label.config(
                    text=f"{self.stage_index}/{len(self.stages)} Stages Completed"
                )
                if not self.stopped:
                    self.status.config(text=f"● Running: {stage}")
            batch.append(line)
        if batch:
            self.log("".join(batch))
        self.root.after(100, self.poll_output)

    def finish_run(self, code):
        if self.stopped:
            status, color = "Stopped", "#92400E"
        elif code:
            status, color = f"Failed (exit code {code})", self.colors["stop"]
        else:
            status, color = "Completed", self.colors["run"]
            self.progress.config(value=len(self.stages))
            self.stage_label.config(
                text=f"{len(self.stages)}/{len(self.stages)} Stages Completed"
            )
        self.status.config(text=f"● {status}", fg=color)
        self.log(f"\n{status}.\n")
        self.history_log.append(
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            + "\n"
            + ", ".join(
                mode[0] for mode, enabled in zip(self.modes, self.selected) if enabled
            )
            + "\n"
            + self.output_text.get("1.0", "end-1c")
        )
        self.process = None
        self.update_controls()
        if self.closing:
            self.root.destroy()

    def stop_pipeline(self):
        if self.process is not None and self.process.poll() is None:
            self.stopped = True
            self.status.config(text="● Stopping", fg="#92400E")
            self.stop_button.config(state=tk.DISABLED, bg=self.colors["stop_disabled"])
            self.log("Stopping application...\n")
            self.process.terminate()

    def exit_app(self):
        if self.process is not None:
            if messagebox.askyesno("Close", "Stop the current run and close?"):
                self.closing = True
                self.stop_pipeline()
        else:
            self.root.destroy()


def main():
    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            ctypes.windll.user32.SetProcessDPIAware()
    root = tk.Tk()
    GUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
