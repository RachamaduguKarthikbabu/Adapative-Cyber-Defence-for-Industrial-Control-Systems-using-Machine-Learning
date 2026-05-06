"""
generate_charts.py — Chunked loading version
Reads only N_SAMPLE rows from the CSV without loading the whole file.
Run: python generate_charts.py
"""
import os, warnings, sys
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_curve, auc)

DATASET_FILE = r"Wednesday-workingHours.pcap_ISCX.csv"
N_SAMPLE     = 8000
OUTPUT_DIR   = "charts"
CHUNKSIZE    = 50000

SELECTED_FEATURES = [
    'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
    'Packet Length Mean', 'Source Port', 'Destination Port',
    'Flow IAT Mean', 'Flow IAT Std', 'Flow Packets/s', 'Flow Bytes/s',
    'Fwd Packet Length Max', 'Bwd Packet Length Max',
    'SYN Flag Count', 'RST Flag Count', 'ACK Flag Count'
]

MODELS = {
    "Random Forest":        (RandomForestClassifier(n_estimators=10, max_depth=8, random_state=42, n_jobs=-1), False),
    "Decision Tree":        (DecisionTreeClassifier(max_depth=8, random_state=42), False),
    "KNN":                  (KNeighborsClassifier(n_neighbors=5, n_jobs=-1), True),
    "Logistic Regression":  (LogisticRegression(max_iter=150, random_state=42, n_jobs=-1), True),
    "MLP":                  (MLPClassifier(hidden_layer_sizes=(32,), max_iter=30,
                                           early_stopping=False, random_state=42), True),
}
SHORT  = {"Random Forest":"RF","Decision Tree":"DT","KNN":"KNN","Logistic Regression":"LR","MLP":"MLP"}
COLORS = ['#1f77b4','#2ca02c','#17becf','#9467bd','#d62728']

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── CHUNKED LOAD ─────────────────────────────
print("Reading dataset in chunks ...")
chunks = []
for chunk in pd.read_csv(DATASET_FILE, chunksize=CHUNKSIZE, low_memory=False):
    chunk.columns = chunk.columns.str.strip()
    avail_cols = [f for f in SELECTED_FEATURES if f in chunk.columns] + ['Label']
    chunk = chunk[avail_cols]
    chunk.replace([np.inf,-np.inf], np.nan, inplace=True)
    chunk.dropna(inplace=True)
    chunks.append(chunk)
    if sum(len(c) for c in chunks) >= N_SAMPLE * 10:
        break   # enough rows collected

df = pd.concat(chunks, ignore_index=True)
avail = [f for f in SELECTED_FEATURES if f in df.columns]

# Stratified sample
df = df.groupby('Label', group_keys=False).apply(
    lambda x: x.sample(n=max(1, round(len(x)/len(df)*N_SAMPLE)), random_state=42)
).reset_index(drop=True)

print(f"Final sample: {len(df)} rows | {df['Label'].nunique()} classes")
print(df['Label'].value_counts().to_string())

X = df[avail]; y = df['Label']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

# ── TRAIN ────────────────────────────────────
print("\nTraining models ...")
results = {}; trained = {}
for name, (clf_core, needs_scale) in MODELS.items():
    print(f"  {name} ...", end=" ", flush=True)
    clf = Pipeline([("sc", StandardScaler()), ("clf", clf_core)]) if needs_scale else clf_core
    le, y_tr = None, y_train
    if name == "MLP":
        le = LabelEncoder(); y_tr = le.fit_transform(y_train)
    clf.fit(X_train, y_tr)
    raw    = clf.predict(X_test)
    y_pred = le.inverse_transform(raw) if le else raw
    results[name] = dict(
        Accuracy  = accuracy_score(y_test,  y_pred),
        Precision = precision_score(y_test, y_pred, average='weighted', zero_division=0),
        Recall    = recall_score(y_test,   y_pred, average='weighted', zero_division=0),
        F1        = f1_score(y_test,       y_pred, average='weighted', zero_division=0),
    )
    trained[name] = dict(clf=clf, le=le)
    print(f"Acc={results[name]['Accuracy']:.3f}")

names  = list(results.keys())
shorts = [SHORT[m] for m in names]

# ── FIG 1: ACCURACY ──────────────────────────
acc_vals = [results[m]['Accuracy']*100 for m in names]
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(shorts, acc_vals, color=COLORS[:len(names)], edgecolor='black', linewidth=0.7, width=0.5)
ax.set_title("Accuracy Comparison of ML Models — CICIDS-2017", fontsize=13, fontweight='bold')
ax.set_xlabel("Model"); ax.set_ylabel("Accuracy (%)")
ax.set_ylim(max(0, min(acc_vals)-3), 101)
ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
ax.grid(axis='y', linestyle='--', alpha=0.5)
ax.spines[['top','right']].set_visible(False)
for b, v in zip(bars, acc_vals):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.1, f"{v:.2f}%",
            ha='center', va='bottom', fontsize=9, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig1_accuracy.png", dpi=150, bbox_inches='tight'); plt.close()
print("\nSaved fig1_accuracy.png")

# ── FIG 2: PRECISION/RECALL/F1 ───────────────
x = np.arange(len(names)); w=0.25
fig, ax = plt.subplots(figsize=(10, 5))
b1=ax.bar(x-w,[results[m]['Precision'] for m in names],w,label='Precision',color='#1f77b4',edgecolor='black',linewidth=0.5)
b2=ax.bar(x,  [results[m]['Recall']    for m in names],w,label='Recall',   color='#ff7f0e',edgecolor='black',linewidth=0.5)
b3=ax.bar(x+w,[results[m]['F1']        for m in names],w,label='F1-Score', color='#2ca02c',edgecolor='black',linewidth=0.5)
ax.set_title("Precision, Recall and F1-Score — ML Models (CICIDS-2017)", fontsize=12, fontweight='bold')
ax.set_xlabel("Model"); ax.set_ylabel("Score")
ax.set_xticks(x); ax.set_xticklabels(shorts)
all_v = [results[m][k] for m in names for k in ['Precision','Recall','F1']]
ax.set_ylim(max(0, min(all_v)-0.05), 1.03)
ax.legend(loc='lower right', fontsize=9)
ax.grid(axis='y', linestyle='--', alpha=0.5)
ax.spines[['top','right']].set_visible(False)
for bg in [b1,b2,b3]:
    for b in bg:
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.002, f"{b.get_height():.3f}",
                ha='center', va='bottom', fontsize=6.5)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig2_precision_recall_f1.png", dpi=150, bbox_inches='tight'); plt.close()
print("Saved fig2_precision_recall_f1.png")

# ── FIG 3: CORRELATION  ───────────────────────
fig, ax = plt.subplots(figsize=(12, 9))
sns.heatmap(X_train.corr(), ax=ax, cmap='coolwarm', vmin=-1, vmax=1,
            annot=True, fmt=".2f", annot_kws={"size":6.5},
            linewidths=0.3, linecolor='white',
            cbar_kws={"shrink":0.8,"label":"Correlation"})
ax.set_title("Feature Correlation Matrix — CICIDS-2017 Selected Features", fontsize=12, fontweight='bold')
ax.tick_params(axis='x', rotation=45, labelsize=8)
ax.tick_params(axis='y', rotation=0,  labelsize=8)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig3_correlation.png", dpi=150, bbox_inches='tight'); plt.close()
print("Saved fig3_correlation.png")

# ── FIG 4: ROC / AUC  ────────────────────────
classes    = sorted(y_test.unique())
y_bin      = label_binarize(y_test, classes=classes)
nc         = len(classes)
fig, ax    = plt.subplots(figsize=(9, 7))

for idx, (name, info) in enumerate(trained.items()):
    try:
        clf = info['clf']
        y_sc = clf.predict_proba(X_test)
        if nc == 2:
            fpr, tpr, _ = roc_curve(y_bin[:,1], y_sc[:,1])
            ax.plot(fpr, tpr, color=COLORS[idx], lw=2,
                    label=f"{SHORT[name]} (AUC={auc(fpr,tpr):.3f})")
        else:
            all_fpr = np.unique(np.concatenate(
                [roc_curve(y_bin[:,i], y_sc[:,i])[0] for i in range(nc)]))
            mt = np.zeros_like(all_fpr)
            for i in range(nc):
                fi,ti,_ = roc_curve(y_bin[:,i], y_sc[:,i])
                mt += np.interp(all_fpr, fi, ti)
            mt /= nc
            ax.plot(all_fpr, mt, color=COLORS[idx], lw=2,
                    label=f"{SHORT[name]} (AUC={auc(all_fpr,mt):.3f})")
    except Exception as e:
        print(f"  ROC skipped {name}: {e}")

ax.plot([0,1],[0,1],'k--',lw=1,label='Random (AUC=0.50)')
ax.set_xlim([0,1]); ax.set_ylim([0,1.02])
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC – AUC Curves for ML Models (CICIDS-2017)", fontsize=12, fontweight='bold')
ax.legend(loc='lower right', fontsize=9)
ax.grid(linestyle='--', alpha=0.4)
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig4_roc_auc.png", dpi=150, bbox_inches='tight'); plt.close()
print("Saved fig4_roc_auc.png")

# ── FIG 5: CONFUSION MATRIX (Best Model = Random Forest) ─────────
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

best_model_name = "Random Forest"
best_info  = trained[best_model_name]
best_clf   = best_info['clf']
best_pred  = best_clf.predict(X_test)

cm     = confusion_matrix(y_test, best_pred, labels=sorted(y_test.unique()))
labels = sorted(y_test.unique())

# Shorten long class names for display
label_map = {
    "BENIGN":            "BENIGN",
    "DoS Hulk":          "DoS Hulk",
    "DoS slowloris":     "DoS Slowloris",
    "DoS Slowhttptest":  "DoS Slowhttp",
    "DoS GoldenEye":     "DoS GoldenEye",
    "Heartbleed":        "Heartbleed",
}
disp_labels = [label_map.get(l, l) for l in labels]

fig, ax = plt.subplots(figsize=(9, 7))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=disp_labels)
disp.plot(ax=ax, cmap='Blues', colorbar=True, xticks_rotation=30)
ax.set_title(f"Confusion Matrix — Random Forest (CICIDS-2017 Wednesday)",
             fontsize=12, fontweight='bold', pad=12)
ax.set_xlabel("Predicted Label", fontsize=10)
ax.set_ylabel("True Label", fontsize=10)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig5_confusion_matrix.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved fig5_confusion_matrix.png")

# ── FIG 6: CLASS / LABEL DISTRIBUTION (bar chart, white bg, matches Fig 1 style) ──
label_counts = df['Label'].value_counts().sort_values(ascending=False)
COLORS6 = ['#1f77b4','#d62728','#ff7f0e','#2ca02c','#9467bd','#8c564b']

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(label_counts.index, label_counts.values,
              color=COLORS6[:len(label_counts)], edgecolor='black', linewidth=0.7, width=0.55)
ax.set_title("Class Distribution — CICIDS-2017 Wednesday Dataset",
             fontsize=13, fontweight='bold', pad=10)
ax.set_xlabel("Traffic / Attack Class", fontsize=11)
ax.set_ylabel("Sample Count", fontsize=11)
ax.tick_params(axis='x', rotation=20, labelsize=9)
ax.grid(axis='y', linestyle='--', alpha=0.5)
ax.spines[['top','right']].set_visible(False)
for b in bars:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+8,
            str(int(b.get_height())), ha='center', va='bottom',
            fontsize=8, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig6_class_distribution.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved fig6_class_distribution.png")

# ── FIG 7: SHAP FEATURE IMPORTANCE (Random Forest – TreeExplainer) ──
try:
    import shap
    rf_clf     = trained["Random Forest"]['clf']
    bg_sample  = X_train.sample(n=min(100, len(X_train)), random_state=42)
    sample_row = X_test.iloc[:1]
    pred_class_idx = int(rf_clf.predict_proba(sample_row).argmax())

    # Use modern unified Explainer (works across all SHAP versions)
    explainer   = shap.Explainer(rf_clf, bg_sample)
    shap_exp    = explainer(sample_row)  # Explanation object

    sv_raw = np.array(shap_exp.values)  # shape: (1, n_features) or (1, n_features, n_classes)
    if sv_raw.ndim == 3:
        sv = sv_raw[0, :, pred_class_idx]   # pick predicted class
    elif sv_raw.ndim == 2:
        sv = sv_raw[0, :]
    else:
        sv = sv_raw.flatten()

    sorted_idx  = np.argsort(np.abs(sv))[::-1][:10]
    feat_names  = [avail[i] for i in sorted_idx]
    feat_vals   = sv[sorted_idx]
    colors_shap = ['#d62728' if v > 0 else '#1f77b4' for v in feat_vals]

    # White bg academic style matching Fig 1-5
    colors_shap = ['#d62728' if v > 0 else '#1f77b4' for v in feat_vals]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(feat_names[::-1], feat_vals[::-1], color=colors_shap[::-1],
            edgecolor='black', linewidth=0.5)
    ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
    ax.set_title("SHAP Feature Importance — Random Forest (Top 10 Features)",
                 fontsize=12, fontweight='bold')
    ax.set_xlabel("SHAP Value  (red = pushes toward predicted class, blue = pushes away)",
                  fontsize=10)
    ax.tick_params(axis='y', labelsize=9)
    ax.grid(axis='x', linestyle='--', alpha=0.4)
    ax.spines[['top','right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/fig7_shap_importance.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved fig7_shap_importance.png")
except ImportError:
    print("SHAP not installed — skipping fig7.")
except Exception as e:
    print(f"SHAP chart skipped: {e}")

# ── FIG 8: THREAT LEVEL DISTRIBUTION PIE (white bg, academic style) ─────
# Uses exact same threat level colors as config.py THREAT_LEVELS
THREAT_MAP = {
    "BENIGN":"Low","DoS Hulk":"High","DoS slowloris":"High",
    "DoS Slowhttptest":"High","DoS GoldenEye":"High",
    "Heartbleed":"Critical","DDoS":"Critical",
    "FTP-Patator":"High","SSH-Patator":"High",
    "PortScan":"Medium","Bot":"High","Infiltration":"High",
}
threat_labels = [THREAT_MAP.get(l, "Medium") for l in y_test]
threat_counts = pd.Series(threat_labels).value_counts()
level_colors  = {"Low":"#3fb950","Medium":"#faca2b","High":"#ffa421","Critical":"#d62728"}
pie_colors    = [level_colors.get(l, '#aaaaaa') for l in threat_counts.index]

fig, ax = plt.subplots(figsize=(7, 6))
wedges, texts, autotexts = ax.pie(
    threat_counts.values, labels=threat_counts.index,
    colors=pie_colors, autopct='%1.1f%%', startangle=90,
    wedgeprops=dict(edgecolor='white', linewidth=1.5),
    textprops=dict(fontsize=11))
for at in autotexts:
    at.set_fontsize(10); at.set_fontweight('bold')
ax.set_title("Threat Level Distribution — CICIDS-2017 Wednesday Test Set",
             fontsize=12, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig8_threat_level_pie.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved fig8_threat_level_pie.png")

# ── FIG 9: PROTOCOL DISTRIBUTION PIE (white bg, academic style) ─────────
def port_to_protocol(port):
    try: p = int(port)
    except: return "Other"
    if p == 80:  return "HTTP"
    if p == 443: return "HTTPS"
    if p == 53:  return "DNS"
    if p == 22:  return "SSH"
    if p == 21:  return "FTP"
    if 0 < p < 1024: return "TCP (Well-known)"
    return "TCP (Ephemeral)"

if 'Destination Port' in X_test.columns:
    protocols = X_test['Destination Port'].apply(port_to_protocol)
else:
    protocols = pd.Series(["TCP (Ephemeral)"] * len(X_test))

proto_counts = protocols.value_counts()
proto_colors = plt.cm.Set3.colors[:len(proto_counts)]

fig, ax = plt.subplots(figsize=(7, 6))
wedges, texts, autotexts = ax.pie(
    proto_counts.values, labels=proto_counts.index,
    colors=proto_colors, autopct='%1.1f%%', startangle=90,
    wedgeprops=dict(edgecolor='white', linewidth=1.5),
    textprops=dict(fontsize=10))
for at in autotexts:
    at.set_fontsize(9); at.set_fontweight('bold')
ax.set_title("Protocol Distribution — CICIDS-2017 Wednesday Test Set",
             fontsize=12, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig9_protocol_distribution.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved fig9_protocol_distribution.png")

print(f"\nAll 9 charts saved in: {os.path.abspath(OUTPUT_DIR)}/")

