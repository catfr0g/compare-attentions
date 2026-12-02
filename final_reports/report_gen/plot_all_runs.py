"""Build the five figures embedded in final_reports/all_runs.md.

Requires Matplotlib. The default input is the consolidated local all_runs.csv,
which includes the full-budget Classic and DeltaNet runs from ClearML.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator

REPOSITORY = Path(__file__).resolve().parents[2]
DEFAULT_CSV = REPOSITORY / "local/reports/all-runs/all_runs.csv"
DEFAULT_OUTPUT = REPOSITORY / "final_reports/img/all_runs"

TASKS = {
    "mqar-k64": "MQAR-K64",
    "ruler": "RULER",
    "sorting": "Sorting",
    "tiny-shakespeare": "Tiny Shakespeare",
}
METHODS = {
    "longnet": ("LongNet", "#146991"),
    "moba": ("MoBA", "#a84324"),
    "window": ("Window", "#335bd1"),
    "window_hybrid": ("Window Hybrid", "#720d87"),
    "classic": ("Classic", "#425771"),
    "deltanet": ("DeltaNet", "#14765a"),
}
T4_METHODS = ["classic", "deltanet", "longnet", "moba"]
WINDOW_METHODS = ["window", "window_hybrid"]
MAIN_METHODS = T4_METHODS + WINDOW_METHODS
HARDWARE = [("2 × Tesla T4 · DDP", T4_METHODS), ("1 × RTX 3060 Laptop", WINDOW_METHODS)]
SEED_MARKERS = {"202": "o", "303": "s", "404": "^"}

PLOT_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "text.color": "#17223a",
    "axes.labelcolor": "#33435f",
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.edgecolor": "#bac5d2",
    "xtick.color": "#42536b",
    "ytick.color": "#42536b",
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "grid.color": "#dde4ec",
    "grid.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.axisbelow": True,
}


def full_budget_runs(rows):
    runs = defaultdict(list)
    for row in rows:
        key = (row["benchmark"], row["method"], row["seed"])
        task, method, seed = key
        if (
            row["run_kind"] == "benchmark"
            and row["status"] == "completed"
            and row["requested_train_flops"] == "5000000000000000"
            and task in TASKS
            and method in MAIN_METHODS
            and seed in SEED_MARKERS
        ):
            runs[key].append(row)

    missing = [
        f"{task}/{method}"
        for task in TASKS
        for method in MAIN_METHODS
        if not any((task, method, seed) in runs for seed in SEED_MARKERS)
    ]
    if missing:
        raise ValueError("Нет запусков с полным бюджетом для " + ", ".join(missing))
    return runs


def values(runs, task, method, metric, scale=1):
    return {
        seed: mean(float(row[metric]) for row in runs[task, method, seed]) * scale
        for seed in SEED_MARKERS
        if (task, method, seed) in runs
    }


def average(series):
    return mean(series.values())


def dec(value, _position, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def header(fig, title, subtitle):
    fig.text(0.055, 0.96, title, fontsize=22, weight="bold", va="top")
    fig.text(0.055, 0.899, subtitle, fontsize=11, color="#42536b", va="top")


def save(fig, output, filename):
    fig.savefig(output / filename, dpi=185, facecolor="white")
    plt.close(fig)


def seed_legend(fig):
    handles = [
        Line2D(
            [],
            [],
            marker="D",
            linestyle="-",
            color="#33435f",
            markersize=6,
            label="Среднее и мин.–макс.",
        ),
        *[
            Line2D(
                [],
                [],
                marker=marker,
                linestyle="none",
                markerfacecolor="white",
                markeredgecolor="#42536b",
                markersize=6,
                label=seed,
            )
            for seed, marker in SEED_MARKERS.items()
        ],
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.025), ncol=4, frameon=False
    )


def dot_range(ax, position, series, color):
    ax.plot(
        [min(series.values()), max(series.values())],
        [position, position],
        color=color,
        alpha=0.5,
        linewidth=1.6,
    )
    for index, (seed, marker) in enumerate(SEED_MARKERS.items()):
        offset = (index - 1) * 0.15
        if seed in series:
            ax.scatter(
                series[seed],
                position + offset,
                marker=marker,
                s=28,
                facecolor="white",
                edgecolor=color,
                zorder=3,
            )
    ax.scatter(
        average(series),
        position,
        marker="D",
        s=39,
        color=color,
        edgecolor="white",
        linewidth=0.65,
        zorder=4,
    )


def quality_panel(ax, runs, task, metric, label, digits, *, log=False):
    for j, method in enumerate(MAIN_METHODS):
        dot_range(ax, j, values(runs, task, method, metric), METHODS[method][1])
    ax.set_yticks(range(len(MAIN_METHODS)), [METHODS[method][0] for method in MAIN_METHODS])
    ax.set_ylim(len(MAIN_METHODS) - 0.45, -0.55)
    ax.set_title(TASKS[task], loc="left", pad=9)
    ax.set_xlabel(label, labelpad=6)
    if log:
        ax.set_xscale("log")
        ticks = {
            "mqar-k64": [0.03, 0.1, 0.3, 1, 3, 10, 30, 100],
            "ruler": [0.0005, 0.002, 0.01, 0.05, 0.2, 1],
            "sorting": [0.0003, 0.001, 0.003],
        }[task]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",")))
        ax.grid(axis="x", which="minor", alpha=0.23)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, index: dec(value, index, digits)))
    ax.grid(axis="x")
    ax.margins(x=0.08)


def flops_per_token(row):
    tokens = int(row["steps"]) * int(row["train_batch_size"]) * int(row["input_seq_len"])
    return int(row["train_flops"]) / tokens / 1e6


def plot_validation(runs, output):
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.3))
    fig.subplots_adjust(left=0.14, right=0.96, top=0.805, bottom=0.14, wspace=0.48, hspace=0.67)
    header(
        fig,
        "Качество на валидации",
        "Финальные замеры при бюджете 5 × 10¹⁵ FLOPs · у каждой задачи своя шкала",
    )
    for index, task in enumerate(TASKS):
        ax = axes.flat[index]
        digits = (2, 0, 2, 1)[index]
        text_lm = task == "tiny-shakespeare"
        quality_panel(
            ax,
            runs,
            task,
            "val_bits_per_character" if text_lm else "val_accuracy_percent",
            "Бит на символ ↓"
            if text_lm
            else "Точность, % ↑" + (" · лог. шкала" if task == "mqar-k64" else ""),
            digits,
            log=task == "mqar-k64",
        )
        if task == "mqar-k64":
            ax.set_xlim(0.02, 110)
        if task == "ruler":
            ax.set_xlim(15, 103)
        if task == "sorting":
            ax.set_xlim(99.73, 100.008)
    seed_legend(fig)
    save(fig, output, "validation_quality.png")

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.3))
    fig.subplots_adjust(left=0.14, right=0.96, top=0.805, bottom=0.14, wspace=0.48, hspace=0.67)
    header(fig, "Кросс-энтропия на валидации", "Финальный val_loss при бюджете 5 × 10¹⁵ FLOPs")
    for index, task in enumerate(TASKS):
        ax = axes.flat[index]
        log = task in {"ruler", "sorting"}
        quality_panel(
            ax,
            runs,
            task,
            "val_loss",
            "Кросс-энтропия ↓" + (" · лог. шкала" if log else ""),
            2,
            log=log,
        )
    seed_legend(fig)
    save(fig, output, "validation_loss.png")


def plot_training_efficiency(runs, output):
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.0), sharex="col", sharey="row")
    fig.subplots_adjust(left=0.125, right=0.965, top=0.82, bottom=0.14, wspace=0.30, hspace=0.42)
    header(
        fig,
        "Скорость обучения и пиковая GPU-память",
        "Глобальная пропускная способность · память на GPU измеряемого процесса",
    )
    for column, (device, pair) in enumerate(HARDWARE):
        for row_index, (metric, label, scale) in enumerate(
            [
                ("train_tokens_per_second", "Тыс. токенов/с ↑", 0.001),
                ("peak_gpu_gib", "Пик памяти, ГиБ ↓", 1),
            ]
        ):
            ax = axes[row_index, column]
            ax.spines.left.set_visible(True)
            ax.spines.left.set_color("#d6dfe8")
            ax.grid(axis="y")
            ax.set_ylim(0, 1450 if row_index == 0 else 4.5)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_formatter(
                FuncFormatter(lambda value, _: f"{value:g}".replace(".", ","))
            )
            if column == 0:
                ax.set_ylabel(label)
            ax.set_xticks(range(len(TASKS)), ["MQAR-K64", "RULER", "Sorting", "Tiny\nShakespeare"])
            ax.tick_params(axis="x", labelbottom=True)
            width = 0.19 if len(pair) == 4 else 0.30
            for index, method in enumerate(pair):
                offset = (index - (len(pair) - 1) / 2) * (width + 0.035)
                name, color = METHODS[method]
                groups = [values(runs, task, method, metric, scale) for task in TASKS]
                x = [j + offset for j in range(len(TASKS))]
                ax.bar(
                    x,
                    list(map(average, groups)),
                    width=width,
                    color=color,
                    alpha=0.83,
                    label=name,
                    zorder=2,
                )
                for x0, series in enumerate(groups):
                    for seed_index, (seed, marker) in enumerate(SEED_MARKERS.items()):
                        dx = (seed_index - 1) * width / 4
                        if seed in series:
                            ax.scatter(
                                x[x0] + dx,
                                series[seed],
                                s=17,
                                marker=marker,
                                facecolor="white",
                                edgecolor=color,
                                linewidth=0.8,
                                zorder=3,
                            )
            if row_index == 0:
                ax.set_title(device, loc="left", pad=9, fontsize=13)
                ax.legend(
                    loc="upper left",
                    frameon=False,
                    handlelength=1,
                    fontsize=9,
                    ncol=2,
                    borderpad=0.25,
                )
    fig.text(
        0.055,
        0.038,
        "Столбцы — средние по seed · маркеры — 202 (круг), 303 (квадрат), 404 (треугольник)",
        fontsize=10,
        color="#42536b",
    )
    save(fig, output, "training_efficiency.png")


def plot_algorithmic_cost(runs, output):
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.8), sharex=True)
    fig.subplots_adjust(left=0.14, right=0.91, top=0.80, bottom=0.125, wspace=0.58, hspace=0.50)
    header(
        fig,
        "Алгоритмические FLOPs на токен",
        "FLOPs обучения, делённые на число обработанных входных токенов",
    )
    for index, task in enumerate(TASKS):
        ax = axes.flat[index]
        ax.grid(axis="x")
        ax.set_title(TASKS[task], loc="left", pad=8)
        ax.set_xlim(0, 16)
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.set_yticks(range(len(MAIN_METHODS)), [METHODS[m][0] for m in MAIN_METHODS])
        ax.set_ylim(len(MAIN_METHODS) - 0.45, -0.55)
        for j, method in enumerate(MAIN_METHODS):
            result = mean(
                mean(flops_per_token(r) for r in runs[task, method, seed])
                for seed in SEED_MARKERS
                if (task, method, seed) in runs
            )
            ax.barh(j, result, color=METHODS[method][1], height=0.55, alpha=0.85)
            ax.text(result + 0.20, j, dec(result, 0), va="center", fontsize=9)
    for ax in axes[-1, :]:
        ax.set_xlabel("Млн FLOPs на токен ↓")
    save(fig, output, "algorithmic_cost.png")


def plot_lower_budget_validation(rows, output):
    paired_tasks = {
        "ruler": "RULER",
        "sorting": "Sorting",
        "state-based-recall": "State-Based Recall",
    }
    paired_methods = ("classic", "deltanet")
    clearml = {
        (r["benchmark"], r["method"]): r
        for r in rows
        if r["run_kind"] == "heldout-test"
        and r["seed"] == "42"
        and r["benchmark"] in paired_tasks
        and r["method"] in paired_methods
    }
    if len(clearml) != len(paired_tasks) * len(paired_methods):
        raise ValueError("Для графика меньших бюджетов нужны пары Classic и DeltaNet с seed 42")
    labels = {"classic": "Classic", "deltanet": "Vanilla DeltaNet"}
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.85), sharey=True)
    fig.subplots_adjust(left=0.16, right=0.96, top=0.64, bottom=0.23, wspace=0.36)
    fig.text(
        0.055, 0.94, "Classic и Vanilla DeltaNet на валидации", fontsize=21, weight="bold", va="top"
    )
    fig.text(
        0.055,
        0.825,
        "Серия ClearML · по одному запуску на метод · seed 42",
        color="#42536b",
        va="top",
    )
    for index, (task, title) in enumerate(paired_tasks.items()):
        ax = axes[index]
        ax.set_title(title, fontsize=12, loc="left", pad=11)
        for j, method in enumerate(paired_methods):
            value = float(clearml[task, method]["val_accuracy_percent"])
            ax.scatter(value, j, color=METHODS[method][1], s=54, zorder=3)
            ax.annotate(
                dec(value, 0) + "%",
                (value, j),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
        ax.set_yticks([0, 1], [labels[method] for method in paired_methods])
        ax.set_ylim(1.55, -0.55)
        limits = {"ruler": (0, 110), "sorting": (99.84, 99.98), "state-based-recall": (49.4, 50.6)}
        ax.set_xlim(*limits[task])
        ax.xaxis.set_major_locator(MaxNLocator(4))
        digits = {"ruler": 0, "sorting": 2, "state-based-recall": 1}[task]
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda value, index, digits=digits: dec(value, index, digits))
        )
        ax.set_xlabel("Точность, % ↑", labelpad=6)
        ax.grid(axis="x")
    save(fig, output, "clearml_validation.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Consolidated all_runs.csv")
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Output PNG directory"
    )
    args = parser.parse_args()
    try:
        with args.csv.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        runs = full_budget_runs(rows)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        plt.switch_backend("Agg")
        with plt.rc_context(PLOT_STYLE):
            plot_validation(runs, args.output_dir)
            plot_training_efficiency(runs, args.output_dir)
            plot_algorithmic_cost(runs, args.output_dir)
            plot_lower_budget_validation(rows, args.output_dir)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{args.csv}: {error}\n")
    print(f"Графики сохранены в {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
