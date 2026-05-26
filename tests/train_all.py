import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, f1_score, recall_score
import pickle
import os
import json
import time

os.makedirs('models', exist_ok=True)
os.makedirs('plots', exist_ok=True)

print("=" * 60)
print("🌾  Crop Recommendation — Multi-Model Benchmark")
print("=" * 60)

# ── 1. Load ──────────────────────────────────────────────────
print("\n[1/6] Loading dataset...")
data = pd.read_csv('Crop_recommendation.csv')
print(f"      Shape   : {data.shape}")
print(f"      Columns : {list(data.columns)}")

# ── 2. Preprocess ────────────────────────────────────────────
print("\n[2/6] Preprocessing data...")
X = data.drop('label', axis=1)
y = data['label']

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
crop_classes = label_encoder.classes_

print(f"      Crops ({len(crop_classes)}): {list(crop_classes)}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"      Train : {X_train.shape[0]} samples")
print(f"      Test  : {X_test.shape[0]} samples")

# ── 3. Define models ─────────────────────────────────────────
models = {
    "Random Forest":        RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient Boosting":    GradientBoostingClassifier(n_estimators=100, random_state=42),
    "Decision Tree":        DecisionTreeClassifier(random_state=42),
    "K-Nearest Neighbors":  KNeighborsClassifier(n_neighbors=5),
    "SVM":                  Pipeline([("scaler", StandardScaler()), ("svm", SVC(kernel='rbf', random_state=42))]),
    "Logistic Regression":  Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(max_iter=5000, solver='lbfgs', random_state=42))]),
}

# ── 4. Benchmark all models ──────────────────────────────────
print("\n[3/6] Benchmarking models...")
results = {}

for name, model in models.items():
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0

    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc  = accuracy_score(y_test,  model.predict(X_test))

    cv_scores = cross_val_score(model, X, y_encoded, cv=5, n_jobs=-1)

    y_pred = model.predict(X_test)
    f1     = f1_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')

    results[name] = {
        "train_acc":  round(train_acc  * 100, 2),
        "test_acc":   round(test_acc   * 100, 2),
        "cv_mean":    round(cv_scores.mean() * 100, 2),
        "cv_std":     round(cv_scores.std()  * 100, 2),
        "f1":         round(f1     * 100, 2),
        "recall":     round(recall * 100, 2),
        "train_time": round(train_time, 3),
    }
    print(f"      {name:<22} | acc {test_acc*100:.2f}%  f1 {f1*100:.2f}%  recall {recall*100:.2f}%  ({train_time:.2f}s)")

# ── 5. Save best model ───────────────────────────────────────
best_name = min(results, key=lambda k: (
    -results[k]["cv_mean"],        # primary:   higher CV is better
    -results[k]["test_acc"],       # secondary: higher test acc is better
    results[k]["train_time"]       # tiebreaker: lower time is better
))
best_model = models[best_name]
print(f"\n      🏆  Best model: {best_name} (CV {results[best_name]['cv_mean']}%)")

with open('models/crop_rf_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
with open('models/label_encoder.pkl', 'wb') as f:
    pickle.dump(label_encoder, f)
with open('models/benchmark_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print("      ✅  Best model  → models/crop_rf_model.pkl")
print("      ✅  Encoder     → models/label_encoder.pkl")
print("      ✅  Results     → models/benchmark_results.json")

# ── 6. Plots ─────────────────────────────────────────────────
print("\n[4/6] Generating plots...")

PALETTE = {
    "bg":      "#ffffff",
    "panel":   "#f8f9fa",
    "border":  "#dee2e6",
    "green":   "#2d8a4e",
    "blue":    "#2563eb",
    "purple":  "#7c3aed",
    "orange":  "#ea580c",
    "text":    "#1e293b",
    "subtext": "#64748b",
}

plt.rcParams.update({
    "figure.facecolor":  PALETTE["bg"],
    "axes.facecolor":    PALETTE["panel"],
    "axes.edgecolor":    PALETTE["border"],
    "axes.labelcolor":   PALETTE["text"],
    "xtick.color":       PALETTE["subtext"],
    "ytick.color":       PALETTE["subtext"],
    "text.color":        PALETTE["text"],
    "grid.color":        PALETTE["border"],
    "grid.linestyle":    "--",
    "grid.alpha":        0.8,
    "font.family":       "DejaVu Sans",
})

names     = list(results.keys())
test_accs = [results[n]["test_acc"] for n in names]
cv_means  = [results[n]["cv_mean"]  for n in names]
cv_stds   = [results[n]["cv_std"]   for n in names]
times     = [results[n]["train_time"] for n in names]

# sort by cv_mean descending
order = sorted(range(len(names)), key=lambda i: cv_means[i], reverse=True)
names_s     = [names[i]     for i in order]
test_accs_s = [test_accs[i] for i in order]
cv_means_s  = [cv_means[i]  for i in order]
cv_stds_s   = [cv_stds[i]   for i in order]
times_s     = [times[i]     for i in order]

bar_colors = [PALETTE["green"] if n == best_name else PALETTE["blue"] for n in names_s]

# ── Plot A: Model Benchmark ──────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.patch.set_facecolor(PALETTE["bg"])
fig.suptitle("Model Benchmark — Crop Recommendation", fontsize=16,
             fontweight="bold", color=PALETTE["text"], y=1.02)

ax = axes[0]
y_pos = np.arange(len(names_s))
bars = ax.barh(y_pos, cv_means_s, xerr=cv_stds_s,
               color=bar_colors, edgecolor=PALETTE["border"],
               capsize=4, error_kw={"ecolor": PALETTE["orange"], "lw": 1.5},
               height=0.55)
ax.scatter(test_accs_s, y_pos, color=PALETTE["orange"], zorder=5,
           s=60, label="Test Accuracy", marker="D")
ax.set_yticks(y_pos)
ax.set_yticklabels(names_s, fontsize=10)
ax.set_xlabel("Accuracy (%)", fontsize=11)
ax.set_title("5-Fold CV Accuracy ± Std  (◆ = Test)", fontsize=12, pad=10)
ax.set_xlim(max(0, min(cv_means_s) - 5), 102)
ax.axvline(100, color=PALETTE["border"], lw=1)
ax.grid(axis="x")
for bar, val in zip(bars, cv_means_s):
    ax.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%", va="center", fontsize=9, color=PALETTE["text"])
gold_patch  = mpatches.Patch(color=PALETTE["green"], label=f"Best: {best_name}")
other_patch = mpatches.Patch(color=PALETTE["blue"],  label="Other models")
ax.legend(handles=[gold_patch, other_patch], fontsize=9,
          facecolor=PALETTE["bg"], edgecolor=PALETTE["border"])

ax2 = axes[1]
t_colors = [PALETTE["purple"] if n == best_name else PALETTE["subtext"] for n in names_s]
bars2 = ax2.barh(y_pos, times_s, color=t_colors,
                 edgecolor=PALETTE["border"], height=0.55)
ax2.set_yticks(y_pos)
ax2.set_yticklabels(names_s, fontsize=10)
ax2.set_xlabel("Training Time (seconds)", fontsize=11)
ax2.set_title("Training Time Comparison", fontsize=12, pad=10)
ax2.grid(axis="x")
for bar, val in zip(bars2, times_s):
    ax2.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
             f"{val:.3f}s", va="center", fontsize=9, color=PALETTE["text"])

plt.tight_layout()
plt.savefig("plots/model_benchmark.png", dpi=150, bbox_inches="tight",
            facecolor=PALETTE["bg"])
plt.close()
print("      ✅  plots/model_benchmark.png")

# ── Plot A2: Grouped bar — Accuracy vs F1 vs Recall ──────────
f1_s     = [results[n]["f1"]     for n in names_s]
recall_s = [results[n]["recall"] for n in names_s]

x      = np.arange(len(names_s))
width  = 0.26

fig, ax = plt.subplots(figsize=(16, 6))
fig.patch.set_facecolor(PALETTE["bg"])

b1 = ax.bar(x - width, test_accs_s, width, label="Accuracy", color=PALETTE["green"],   edgecolor=PALETTE["border"], linewidth=0.5)
b2 = ax.bar(x,         f1_s,        width, label="F1-Score", color=PALETTE["blue"],    edgecolor=PALETTE["border"], linewidth=0.5)
b3 = ax.bar(x + width, recall_s,    width, label="Recall",   color=PALETTE["purple"],  edgecolor=PALETTE["border"], linewidth=0.5)

ax.set_xticks(x)
ax.set_xticklabels(names_s, rotation=20, ha="right", fontsize=10)
ax.set_ylabel("Score (%)", fontsize=11)
ax.set_ylim(max(0, min(test_accs_s + f1_s + recall_s) - 8), 103)
ax.set_title("Accuracy vs F1-Score vs Recall — All Models", fontsize=13, pad=12)
ax.grid(axis="y")
ax.axhline(100, color=PALETTE["border"], lw=0.8, ls="--")

for bars in [b1, b2, b3]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.3,
                f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, color=PALETTE["text"])

legend = ax.legend(fontsize=10, facecolor=PALETTE["panel"],
                   edgecolor=PALETTE["border"], loc="lower right")

plt.tight_layout()
plt.savefig("plots/metrics_comparison.png", dpi=150, bbox_inches="tight",
            facecolor=PALETTE["bg"])
plt.close()
print("      ✅  plots/metrics_comparison.png")

# ── Plot B: Feature Importance ───────────────────────────────
if hasattr(best_model, "feature_importances_"):
    importances = best_model.feature_importances_
    feat_names  = list(X.columns)
    pct         = importances / importances.sum() * 100
    order_f     = np.argsort(pct)

    fig, (ax_bar, ax_pie) = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor(PALETTE["bg"])
    fig.suptitle(f"Feature Importance — {best_name}", fontsize=15,
                 fontweight="bold", color=PALETTE["text"], y=1.02)

    feat_colors = [PALETTE["green"], PALETTE["blue"], PALETTE["purple"],
                   PALETTE["orange"], "#f472b6", "#34d399", "#fbbf24"][:len(feat_names)]

    # horizontal bar
    bars_f = ax_bar.barh([feat_names[i] for i in order_f],
                         [pct[i] for i in order_f],
                         color=[feat_colors[i] for i in order_f],
                         edgecolor=PALETTE["border"], height=0.6)
    ax_bar.set_xlabel("Importance (%)", fontsize=11)
    ax_bar.set_title("Feature Importance (% of total)", fontsize=12, pad=10)
    ax_bar.grid(axis="x")
    for bar, val in zip(bars_f, [pct[i] for i in order_f]):
        ax_bar.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}%", va="center", fontsize=10, color=PALETTE["text"])

    # donut
    wedges, texts, autotexts = ax_pie.pie(
        pct, labels=feat_names, colors=feat_colors,
        autopct="%1.1f%%", startangle=140,
        wedgeprops={"edgecolor": PALETTE["bg"], "linewidth": 2},
        pctdistance=0.78,
    )
    for t in texts:
        t.set_color(PALETTE["text"]); t.set_fontsize(10)
    for at in autotexts:
        at.set_color(PALETTE["bg"]); at.set_fontsize(9); at.set_fontweight("bold")

    # draw inner circle for donut
    centre = plt.Circle((0, 0), 0.55, color=PALETTE["bg"])
    ax_pie.add_patch(centre)
    ax_pie.text(0, 0, f"{best_name[:12]}", ha="center", va="center",
                fontsize=9, color=PALETTE["subtext"], style="italic")
    ax_pie.set_title("Feature Share (Donut)", fontsize=12, pad=10)

    plt.tight_layout()
    plt.savefig("plots/feature_importance.png", dpi=150, bbox_inches="tight",
                facecolor=PALETTE["bg"])
    plt.close()
    print("      ✅  plots/feature_importance.png")
else:
    print("      ⚠️  Best model has no feature_importances_; skipping feature plot.")

# ── Plot C: Label Distribution ───────────────────────────────
print("\n[5/6] Label distribution plot...")
label_counts = y.value_counts().sort_values(ascending=True)

fig, (ax_h, ax_p) = plt.subplots(1, 2, figsize=(16, max(6, len(label_counts) * 0.35)))
fig.patch.set_facecolor(PALETTE["bg"])
fig.suptitle("Crop Label Distribution", fontsize=15,
             fontweight="bold", color=PALETTE["text"], y=1.01)

cmap   = matplotlib.colormaps.get_cmap("cool").resampled(len(label_counts))
lc_colors = [cmap(i) for i in range(len(label_counts))]

ax_h.barh(label_counts.index, label_counts.values,
          color=lc_colors, edgecolor=PALETTE["border"], height=0.7)
ax_h.set_xlabel("Number of Samples", fontsize=11)
ax_h.set_title("Sample Count per Crop", fontsize=12, pad=10)
ax_h.grid(axis="x")
for i, (crop, cnt) in enumerate(label_counts.items()):
    ax_h.text(cnt + 1, i, str(cnt), va="center", fontsize=8, color=PALETTE["text"])

pct_labels = label_counts / label_counts.sum() * 100
wedges, texts, autotexts = ax_p.pie(
    label_counts.values, labels=label_counts.index,
    colors=lc_colors, autopct="%1.1f%%", startangle=90,
    wedgeprops={"edgecolor": PALETTE["bg"], "linewidth": 1.5},
    pctdistance=0.82, textprops={"fontsize": 7},
)
for t in texts:
    t.set_color(PALETTE["text"])
for at in autotexts:
    at.set_color(PALETTE["bg"]); at.set_fontsize(7); at.set_fontweight("bold")
ax_p.set_title("Label Share (%)", fontsize=12, pad=10)

plt.tight_layout()
plt.savefig("plots/label_distribution.png", dpi=150, bbox_inches="tight",
            facecolor=PALETTE["bg"])
plt.close()
print("      ✅  plots/label_distribution.png")

# ── Summary ──────────────────────────────────────────────────
print("\n[6/6] Final summary")
print(f"\n  {'Model':<24} {'Acc %':>7} {'F1 %':>7} {'Recall %':>9} {'CV %':>7} {'Time(s)':>9}")
print("  " + "-" * 68)
for n in names_s:
    r = results[n]
    flag = " 🏆" if n == best_name else ""
    print(f"  {n:<24} {r['test_acc']:>6.2f}% {r['f1']:>6.2f}% {r['recall']:>8.2f}% {r['cv_mean']:>6.2f}% {r['train_time']:>9.3f}{flag}")

print("\n" + "=" * 60)
print("🎉  All done!  Files saved:")
print("    models/  → crop_rf_model.pkl, label_encoder.pkl, benchmark_results.json")
print("    plots/   → model_benchmark.png, metrics_comparison.png, feature_importance.png, label_distribution.png")
print("=" * 60)