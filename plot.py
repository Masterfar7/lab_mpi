import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("results.csv") as f:
    times = {(a, int(n), int(p)): float(t) for a, n, p, t in csv.reader(f)}

with open("metrics.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["algorithm", "n", "processes", "seconds", "speedup", "efficiency"])
    for (a, n, p), t in times.items():
        speed = times[a, n, 1] / t
        writer.writerow([a, n, p, t, round(speed, 4), round(speed/p, 4)])

for name, labels in [
    ("vector", {"rows": "Строки", "columns": "Столбцы", "blocks": "Блоки"}),
    ("cannon", {"cannon": "Кэннон"}),
]:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    for a, label in labels.items():
        sizes = sorted({n for alg, n, p in times if alg == a})
        for p, style in [(1, ":"), (4, "--"), (9, "-")]:
            t = [times[a, n, p] for n in sizes]
            speed = [times[a, n, 1]/sec for n, sec in zip(sizes, t)]
            for i, series in enumerate(([sec*1000 for sec in t], speed, [s/p for s in speed])):
                if p == 1 and i:
                    continue
                color = ["#006ba6", "#bc4620", "#008364"][list(labels).index(a)]
                axes[i].plot(range(4), series, style, marker="o", color=color,
                             label=f"{label}, p={p}")
    axes[0].set_yscale("log")
    for ax, title in zip(axes, ["Время, мс (лог. шкала)", "Ускорение", "Эффективность"]):
        ax.set_title(title)
        ax.set_xticks(range(4), sizes)
        ax.set_xlabel("Порядок матрицы")
        ax.grid(alpha=.22)
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.18), ncol=3 if name=="vector" else 2)
    fig.savefig(name+".png", dpi=150)
