# 🛡️ Intrusion Detection in Network Security
### SOC AI Pipeline: Auto-Scaling + Feature Weighting

<p align="center">
  <img src="cybersecurity_outputs/03_soc_dashboard.png" alt="SOC Dashboard" width="900"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Domain-Cybersecurity-red" />
  <img src="https://img.shields.io/badge/Algorithm-SVM%20%2B%20Random%20Forest-green" />
  <img src="https://img.shields.io/badge/Technique-Feature%20Weighting-blue" />
</p>

---

## 📖 Case Study Overview

A cybersecurity firm analyzes millions of log records to detect network intrusions based on attributes like **packet size**, **connection duration**, **login success rate**, and **unusual port access**. 

**The Problem:** 
1. **Scale Mismatch:** Packet sizes range in the thousands of bytes, while login success rates are fractions between 0 and 1. Distance-based algorithms (like SVMs) will naturally prioritize packet size purely because the numbers are bigger, ignoring critical indicators like login failures.
2. **Feature Importance:** Not all features are equally indicative of an attack. A slightly larger packet size might be normal variance, but a sudden spike in unusual port access is a massive red flag.

**The Solution:**
Apply **Auto-Scaling (StandardScaler)** to ensure fair numeric comparisons, and apply **Feature Weighting (via Random Forest Importance)** to force the model to prioritize highly influential variables.

---

## 🛠️ The ML Pipeline

1. **Simulate Telemetry:** Generate 5,000 synthetic network logs (85% Normal, 15% Intrusion).
2. **Auto-Scale:** Apply `StandardScaler` to bring all features to a mean of 0 and standard deviation of 1.
3. **Extract Intelligence:** Train a `RandomForestClassifier` to determine which features actually predict intrusions.
4. **Feature Weighting:** Multiply the scaled features by their Random Forest importance scores.
5. **Threat Detection:** Train the final `Support Vector Machine (SVM)` on the scaled and weighted data.

---

## 🖼️ Cyber Output Visualizations

### 1. Telemetry Analysis
![Telemetry Analysis](cybersecurity_outputs/01_telemetry_analysis.png)
*Left: The scale mismatch problem (plotted in log scale to even fit on screen). Right: The true threat signature distribution (Unusual Port Access).*

### 2. Threat Intelligence (Feature Weights)
![Feature Weights](cybersecurity_outputs/02_feature_weights.png)
*Random Forest reveals that Login Success Rate and Unusual Port Frequencies are the strongest predictors of an attack, heavily out-weighting connection duration.*

### 3. SOC Operations Dashboard
![SOC Dashboard](cybersecurity_outputs/03_soc_dashboard.png)
*The final Security Operations Center view showing 100% Threat Recall.*

---

## 📁 Project Structure

```
network_intrusion_project/
├── network_intrusion.py           # Main Python pipeline
├── requirements.txt               # Dependencies
├── README.md                      # This file
└── cybersecurity_outputs/         # Generated cyber-themed graphics
    ├── 01_telemetry_analysis.png
    ├── 02_feature_weights.png
    └── 03_soc_dashboard.png
```

---

## 🚀 Getting Started

### Installation

```bash
git clone https://github.com/your-username/soc-intrusion-detection.git
cd soc-intrusion-detection
pip install -r requirements.txt
```

### Run

```bash
python network_intrusion.py
```

The script will automatically simulate the logs, run the entire scaling/weighting pipeline, and output the high-resolution dashboard PNGs.

---

<p align="center">Built with Python · scikit-learn · Matplotlib</p>
