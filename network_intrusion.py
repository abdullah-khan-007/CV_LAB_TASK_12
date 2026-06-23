"""
═══════════════════════════════════════════════════════════════════════════════
  Intrusion Detection in Network Security
  Techniques: Auto-Scaling (StandardScaler) + Feature Weighting (Random Forest)
  Dataset   : Synthetic Network Logs (Packet Size, Duration, Login Success, Ports)
  Outputs   : Cyber-themed visualizations of feature importance and threat detection
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc

warnings.filterwarnings('ignore')

# ─── Output directory ─────────────────────────────────────────────────────────
OUTPUT_DIR = 'cybersecurity_outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── Cyber-themed colour palette ──────────────────────────────────────────────
BG     = '#0a0a0f'  # Very dark, almost black
CARD   = '#11121a'  # Slightly lighter dark for panels
EDGE   = '#2d3345'  # Border color
FG     = '#c8d1e0'  # Text color
MUTED  = '#617285'  # Muted text
CYAN   = '#00f0ff'  # Cyber cyan (Normal Traffic)
RED    = '#ff003c'  # Hacker red (Intrusion/Malicious)
PURP   = '#b026ff'  # Accent purple
YELL   = '#ffe600'  # Accent yellow

plt.rcParams.update({
    'figure.facecolor' : BG,
    'axes.facecolor'   : CARD,
    'axes.edgecolor'   : EDGE,
    'axes.labelcolor'  : FG,
    'text.color'       : FG,
    'xtick.color'      : MUTED,
    'ytick.color'      : MUTED,
    'grid.color'       : EDGE,
    'grid.alpha'       : 0.5,
    'font.family'      : 'Consolas', # Monospaced font for cyber feel
    'axes.grid'        : True,
    'axes.spines.top'  : False,
    'axes.spines.right': False,
})

def save(name: str) -> str:
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor=plt.gcf().get_facecolor())
    print(f"  [SAVED] {path}")
    plt.close('all')
    return path

# ══════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("  CYBERSECURITY NETWORK INTRUSION DETECTION PIPELINE")
print("  Auto-Scaling + Feature Weighting")
print("=" * 70)

# ─── STEP 1 · Generate Synthetic Network Logs ─────────────────────────────────
print("\n[STEP 1]  Generating synthetic network logs …")
np.random.seed(1337) # l33t hacker seed
N_LOGS = 5000
INTRUSION_RATE = 0.15

n_attacks = int(N_LOGS * INTRUSION_RATE)
n_normal  = N_LOGS - n_attacks

# Normal Traffic
# High packet sizes, variable duration, high login success, common ports (80, 443)
pkt_norm = np.random.normal(1500, 500, n_normal)
dur_norm = np.random.exponential(50, n_normal)
log_norm = np.random.uniform(0.8, 1.0, n_normal)
prt_norm = np.random.uniform(0, 0.1, n_normal) # Low rate of unusual ports

# Intrusion Traffic (e.g. Brute Force, Port Scan)
# Small repetitive packets, high duration (scanning), low login success, unusual ports
pkt_attk = np.random.normal(120, 30, n_attacks)
dur_attk = np.random.exponential(800, n_attacks)
log_attk = np.random.uniform(0.0, 0.2, n_attacks)
prt_attk = np.random.uniform(0.6, 1.0, n_attacks) # High rate of unusual ports

X_raw = np.vstack([
    np.column_stack((pkt_norm, dur_norm, log_norm, prt_norm)),
    np.column_stack((pkt_attk, dur_attk, log_attk, prt_attk))
])
y = np.array([0] * n_normal + [1] * n_attacks)

# Clip bounds to realistic values
X_raw[:, 0] = np.clip(X_raw[:, 0], 40, 65535) # Packets > 40 bytes
X_raw[:, 1] = np.clip(X_raw[:, 1], 0.1, None) # Duration > 0
X_raw[:, 2] = np.clip(X_raw[:, 2], 0, 1.0)    # Login rate 0-1
X_raw[:, 3] = np.clip(X_raw[:, 3], 0, 1.0)    # Unusual port frequency 0-1

FEATURES = ['Packet_Size_Bytes', 'Duration_ms', 'Login_Success_Rate', 'Unusual_Port_Freq']
df = pd.DataFrame(X_raw, columns=FEATURES)
df['Is_Intrusion'] = y

# Shuffle dataset
df = df.sample(frac=1, random_state=1337).reset_index(drop=True)
X = df[FEATURES].values
y = df['Is_Intrusion'].values

print(f"  [INFO]  Simulated Logs : {N_LOGS:,}")
print(f"  [INFO]  Normal Traffic : {n_normal:,}")
print(f"  [INFO]  Intrusions     : {n_attacks:,}")

# ─── STEP 2 · Base Pipeline (No Scaling/Weighting) ────────────────────────────
print("\n[STEP 2]  Evaluating baseline model (Unscaled, Unweighted SVM) …")
# We use SVM because distance/margin-based classifiers are extremely vulnerable 
# to scale mismatch and irrelevant features.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

svm_base = SVC(kernel='rbf', probability=True, random_state=42)
svm_base.fit(X_train, y_train)
y_pred_base = svm_base.predict(X_test)
acc_base = accuracy_score(y_test, y_pred_base)
print(f"  [INFO]  Baseline Accuracy: {acc_base*100:.2f}%")
print("  [INFO]  (Notice how 'Packet_Size' dominates the unscaled SVM margin)")

# ─── STEP 3 · Auto-Scaling (StandardScaler) ───────────────────────────────────
print("\n[STEP 3]  Applying Auto-Scaling (StandardScaler) …")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

svm_scaled = SVC(kernel='rbf', probability=True, random_state=42)
svm_scaled.fit(X_train_scaled, y_train)
y_pred_scaled = svm_scaled.predict(X_test_scaled)
acc_scaled = accuracy_score(y_test, y_pred_scaled)
print(f"  [INFO]  Scaled Accuracy: {acc_scaled*100:.2f}%")

# ─── STEP 4 · Feature Weighting (Random Forest) ───────────────────────────────
print("\n[STEP 4]  Extracting Threat Signatures (RF Feature Importance) …")
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train_scaled, y_train)

importances = rf.feature_importances_
print("  [INFO]  Feature Weights (Importance):")
for feat, imp in zip(FEATURES, importances):
    print(f"          - {feat:<20} : {imp:.4f}")

# Apply weights to scaled data (Feature Weighting)
# We multiply the scaled features by their RF importance. This forces the SVM
# to pay extreme attention to the features the RF deemed critical for intrusions.
X_train_weighted = X_train_scaled * importances
X_test_weighted  = X_test_scaled * importances

svm_final = SVC(kernel='rbf', probability=True, random_state=42)
svm_final.fit(X_train_weighted, y_train)
y_pred_final = svm_final.predict(X_test_weighted)
y_prob_final = svm_final.predict_proba(X_test_weighted)[:, 1]
acc_final = accuracy_score(y_test, y_pred_final)

print(f"\n  [INFO]  Final Model Accuracy (Scaled + Weighted): {acc_final*100:.2f}%")

# ─── STEP 5 · Figure 1: Scale Mismatch & Feature Distributions ────────────────
print("\n[STEP 5]  Plotting raw network telemetry …")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.patch.set_facecolor(BG)

# Subplot A: The Scale Problem
ax1 = axes[0]
ax1.set_facecolor(CARD)
df[FEATURES].plot(kind='box', ax=ax1, color=dict(boxes=CYAN, whiskers=MUTED, medians=RED, caps=MUTED))
ax1.set_yscale('log')
ax1.set_title("Network Log Telemetry (Log Scale)\nThe Scale Mismatch Problem", color=FG, pad=15, fontweight='bold')
ax1.tick_params(colors=FG, rotation=15)
ax1.set_ylabel("Measured Value (Log)", color=FG)

# Subplot B: True Threat Indicators
ax2 = axes[1]
ax2.set_facecolor(CARD)
sns.kdeplot(data=df, x='Unusual_Port_Freq', hue='Is_Intrusion', palette={0: CYAN, 1: RED},
            fill=True, alpha=0.5, ax=ax2, linewidth=2, warn_singular=False)
ax2.set_title("Threat Signature: Unusual Port Access", color=FG, pad=15, fontweight='bold')
ax2.tick_params(colors=FG)
ax2.set_xlabel("Unusual Port Request Frequency", color=FG)
ax2.set_ylabel("Density", color=FG)
handles, labels = ax2.get_legend_handles_labels()
if handles:
    ax2.legend(handles=handles, labels=["Normal Traffic", "Intrusion"], facecolor=CARD, edgecolor=EDGE, labelcolor=FG)

plt.tight_layout()
save('01_telemetry_analysis.png')

# ─── STEP 6 · Figure 2: Random Forest Feature Importance ──────────────────────
print("\n[STEP 6]  Plotting Feature Weights …")
fig, ax = plt.subplots(figsize=(9, 6))
fig.patch.set_facecolor(BG)
ax.set_facecolor(CARD)

indices = np.argsort(importances)
colors = [PURP if i == np.argmax(importances) else CYAN for i in range(len(importances))]

bars = ax.barh(range(len(importances)), importances[indices], color=colors, edgecolor=EDGE, alpha=0.9)
ax.set_yticks(range(len(importances)))
ax.set_yticklabels([FEATURES[i] for i in indices], color=FG, fontweight='bold')
ax.set_xlabel("Relative Threat Importance (Random Forest Weight)", color=FG)
ax.set_title("Threat Intelligence: Feature Weighting", color=FG, pad=15, fontweight='bold')
ax.tick_params(colors=FG)

# Add value labels
for i, bar in enumerate(bars):
    ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
            f"{importances[indices[i]]:.3f}", 
            va='center', color=FG, fontweight='bold')

plt.tight_layout()
save('02_feature_weights.png')

# ─── STEP 7 · Figure 3: SOC Operations Dashboard ──────────────────────────────
print("\n[STEP 7]  Building SOC (Security Operations Center) Dashboard …")
fig = plt.figure(figsize=(18, 10))
fig.patch.set_facecolor(BG)
fig.suptitle("SOC AI INTRUSION DETECTION SYSTEM\nPipeline Optimization: Auto-Scaling & Feature Weighting",
             fontsize=16, fontweight='bold', color=CYAN, y=0.98, fontfamily='Consolas')

gs = gridspec.GridSpec(2, 3, height_ratios=[1, 1.2], hspace=0.4, wspace=0.3)

# Metrics
rec = recall_score(y_test, y_pred_final)
prec = precision_score(y_test, y_pred_final)
f1 = f1_score(y_test, y_pred_final)

kpis = [
    ('System Accuracy', f'{acc_final*100:.2f}%', CYAN),
    ('Threat Recall', f'{rec*100:.2f}%', RED),
    ('Threat Precision', f'{prec*100:.2f}%', YELL)
]

for i, (title, val, color) in enumerate(kpis):
    ax_k = fig.add_subplot(gs[0, i])
    ax_k.set_facecolor(CARD)
    ax_k.axis('off')
    # Cyber border
    for spine in ax_k.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor(color)
        spine.set_linewidth(2)
    ax_k.text(0.5, 0.65, val, ha='center', va='center', fontsize=36, fontweight='bold', color=color, transform=ax_k.transAxes)
    ax_k.text(0.5, 0.25, title.upper(), ha='center', va='center', fontsize=12, color=MUTED, transform=ax_k.transAxes, fontfamily='Consolas')

# Improvement Bar Chart
ax_prog = fig.add_subplot(gs[1, 0])
ax_prog.set_facecolor(CARD)
models = ['Raw SVM', '+ Auto-Scale', '+ Feature Wgt']
accs = [acc_base*100, acc_scaled*100, acc_final*100]
ax_prog.plot(models, accs, marker='o', markersize=10, linewidth=3, color=CYAN, markerfacecolor=BG, markeredgewidth=2)
ax_prog.fill_between(models, accs, alpha=0.1, color=CYAN)
ax_prog.set_ylim(min(accs)-5, 105)
ax_prog.set_ylabel("Detection Accuracy (%)", color=FG)
ax_prog.set_title("Pipeline Evolution", color=FG, fontweight='bold')
ax_prog.tick_params(colors=FG)
for i, acc in enumerate(accs):
    ax_prog.text(i, acc + 1.5, f"{acc:.1f}%", ha='center', color=FG, fontweight='bold')

# Confusion Matrix
ax_cm = fig.add_subplot(gs[1, 1])
ax_cm.set_facecolor(CARD)
cm = confusion_matrix(y_test, y_pred_final)
# Cyber heatmap (black to red)
sns.heatmap(cm, annot=True, fmt='d', cmap=sns.dark_palette(RED, as_cmap=True),
            ax=ax_cm, cbar=False, xticklabels=['Normal', 'Intrusion'], yticklabels=['Normal', 'Intrusion'],
            annot_kws={'size': 18, 'weight': 'bold', 'color': FG}, linecolor=EDGE, linewidths=1)
ax_cm.set_ylabel('True Traffic Class', color=FG)
ax_cm.set_xlabel('AI Predicted Class', color=FG)
ax_cm.set_title("Threat Classification Matrix", color=FG, fontweight='bold')
ax_cm.tick_params(colors=FG)

# ROC Curve
ax_roc = fig.add_subplot(gs[1, 2])
ax_roc.set_facecolor(CARD)
fpr, tpr, _ = roc_curve(y_test, y_prob_final)
roc_auc = auc(fpr, tpr)
ax_roc.plot(fpr, tpr, color=RED, linewidth=2, label=f'AUC: {roc_auc:.4f}')
ax_roc.plot([0,1], [0,1], color=MUTED, linestyle='--')
ax_roc.fill_between(fpr, tpr, alpha=0.1, color=RED)
ax_roc.set_xlabel("False Positive Rate", color=FG)
ax_roc.set_ylabel("True Positive Rate", color=FG)
ax_roc.set_title("ROC Curve: Threat Separation", color=FG, fontweight='bold')
ax_roc.legend(facecolor=CARD, edgecolor=EDGE, labelcolor=FG)
ax_roc.tick_params(colors=FG)

save('03_soc_dashboard.png')

print(f"\n{'='*70}")
print(f"  [DONE]  Cybersecurity AI outputs saved to: {OUTPUT_DIR}/")
print(f"{'='*70}")
