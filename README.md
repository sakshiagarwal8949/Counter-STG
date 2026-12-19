# Counter-STG

Counter-STG (Counterfactual Spatio-Temporal Graph Network) is a deep learning project for detecting anomalies, tracing root causes, and simulating virtual repairs in Industrial IoT / Cyber-Physical Systems (CPS). It is implemented and evaluated in a single end-to-end notebook (`counter_stg_colab.ipynb`) using the **SWaT (Secure Water Treatment)** 31-sensor benchmark.

## Why this project?

In a real industrial plant like a water treatment facility, sensors are physically connected to each other. If one sensor gets attacked or drifts out of range, the disturbance spreads downstream and triggers alarms across several other sensors as well. Standard anomaly detection models only flag *which readings look abnormal*—they do not tell an operator *which sensor actually started the problem*, nor what a healthy reading would have looked like.

Counter-STG builds on the **DyC-STG** (Dynamic Causal Spatio-Temporal Graph Network) detector by adding a lightweight causal layer on top. Instead of stopping at observation, it asks a "what-if" question using Pearl's `do()` intervention operator: *if we restored this sensor to a normal value, how much would the overall anomaly risk drop?*

## What the pipeline does

1. **Dynamic Spatio-Temporal Anomaly Detection (`DyC-STG`)**
   - Splits the 31-sensor time series into overlapping sliding windows (`window = 150`, `stride = 15`).
   - Builds a sparse dynamic correlation graph per window (`top-K = 8` neighbors plus self-loops) so each sensor only exchanges information with strongly related sensors instead of borrowing noise from the entire plant.
   - Uses sensor and node-identity embeddings, sinusoidal positional encoding, two Sparse Graph Attention (`GAT`) layers, a bidirectional temporal transformer, a causal masked transformer, and a gated fusion layer to score anomalies at every timestep for every sensor.
   - Handles class imbalance (~8% anomaly labels) with a weighted `BCEWithLogitsLoss` (`pos_weight = 3.50`) and per-sensor F1 threshold calibration fitted only on the validation set.

2. **Causal Root Cause Analysis (`SCM` + `do()` + `ITE`)**
   - Uses a Structural Causal Model (`SCMLayer`) to predict expected sensor values from graph parents and the previous timestep, separating the structural expectation from exogenous noise (`u = x - x_hat`).
   - Applies the `do()` operator to each candidate sensor one by one—cutting its incoming graph edges (keeping the self-loop) and replacing its signal with a moving average baseline.
   - Runs a GRU-based `CounterfactualGenerator` to produce a repaired trajectory and ranks sensors by their Individual Treatment Effect (`ITE`): the drop in anomaly risk minus a small penalty for unnecessary edits.

3. **Counterfactual Virtual Repair**
   - Takes the top-ranked root cause candidates (`top-K = 5`) and tests replacing the attacked sensor's trajectory with its counterfactual healthy version, keeping the replacement that gives the lowest anomaly risk under the frozen detector.

4. **Adversarial Robustness Testing**
   - Evaluates diagnosis and repair against four synthetic attack patterns: **spike**, **drift**, **bias**, and **coordinated** multi-sensor attacks.

## System Architecture

![Counter-STG System Architecture](assets/system_architecture.png)

## Project Flow: Observation to Intervention

![Development Methodology: Observation to Intervention](assets/project_flow.png)

## Dataset Overview

The experiments use a 31-sensor subset of the **SWaT (Secure Water Treatment)** dataset covering flow meters (`FIT`), level indicators (`LIT`), pressure sensors (`PIT`, `DPIT`), water quality analyzers (`AIT`), valves (`MV`), and pump states.

| Property | Value |
| :--- | :--- |
| Total rows | 14,996 |
| Columns | 63 (31 sensors + 31 labels + timestamp) |
| Window size / stride | 150 / 15 |
| Total windows | 990 |
| Split (Train / Val / Test) | 70% / 15% / 15% (693 / 148 / 149 windows) |
| Overall anomaly ratio | ~8.01% (test split ~10.29%) |
| Scaling | `StandardScaler` fitted strictly on the training split |

| Sensor Composition | Sensor Behavior Under Attack |
| :---: | :---: |
| ![SWaT Sensor Composition](assets/sensor_composition.png) | ![Normalized Behaviour of Most Affected Sensors](assets/dataset_sensor_behavior.png) |

Affected sensors (such as `AIT 502`, `PIT 502`, `FIT 601`, and `LIT 301`) show clear deviations inside the shaded attack regions, while staying relatively steady during normal operation.

## Results

The numbers below come directly from the saved execution outputs in `counter_stg_colab.ipynb`.

### 1. Anomaly Detection (SWaT Test Set)

Training stopped early after 10 epochs (patience = 8), selecting the best checkpoint from Epoch 2 with validation F1 = **0.8847**.

| Metric | Global Threshold (0.50) | Validation-Calibrated Thresholds |
| :--- | :---: | :---: |
| Accuracy | 95.16% | **97.35%** |
| Precision | 73.76% | **91.45%** |
| Recall | **82.21%** | 81.95% |
| F1-Score | 77.76% | **86.44%** |
| AUC-ROC | 92.78% | **92.78%** |

Per-sensor threshold calibration on the validation split noticeably cuts false alarms (precision jumps from 73.76% to 91.45%) while keeping recall almost unchanged.

![Anomaly Detection Performance: DyC-STG vs Counter-STG](assets/detection_performance.png)

### 2. Root Cause Analysis (Ground-Truth Metadata)

Evaluated across 148 test samples using ground-truth root cause labels from the metadata file:

| Metric | Score |
| :--- | :---: |
| HR@1 | 27.03% |
| HR@3 | 41.22% |
| HR@5 | 43.24% |
| HR@10 | 43.92% |
| MRR | **0.3600** |

### 3. Virtual Repair

Replacing the anomalous sensor trajectory with its counterfactual estimate consistently lowers the detector's estimated anomaly risk.

- **Notebook test batch (`counter_stg_colab.ipynb`)**: anomaly-region risk dropped from **0.8359** to **0.7562** (**↓ 0.0797**).
- **Presentation chart run** (shown below): mean anomaly risk dropped from **0.8359** to **0.7069** (**↓ 0.1290**).

| Mean Anomaly Risk Reduction | Example Repaired Trajectory (`AIT 503`) |
| :---: | :---: |
| ![Counterfactual Repair Reduces Anomaly Risk](assets/risk_reduction.png) | ![Counterfactual Repair Example: AIT 503](assets/repair_trajectory_example.png) |

### 4. Adversarial Robustness Benchmark

Tested across four attack types in `counter_stg_colab.ipynb`:

| Attack Type | Baseline Risk | Repaired Risk | Risk Reduction | HR@1 | HR@3 | HR@5 | MRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Spike | 0.1930 | 0.1292 | **↓ 0.0638** | 23.75% | 37.50% | 38.75% | 0.3282 |
| Drift | 0.1088 | 0.0883 | **↓ 0.0205** | 17.50% | 28.75% | 31.25% | 0.2569 |
| Bias | 0.2051 | 0.1575 | **↓ 0.0476** | 20.00% | 30.00% | 33.75% | 0.2824 |
| Coordinated | 0.1977 | 0.1312 | **↓ 0.0665** | 16.25% | 35.00% | 37.50% | 0.2774 |

*Note: the presentation charts and table below come from an earlier slide deck run and show slightly different rounded values (for example, spike ↓ 0.059 and drift ↓ 0.043).*

![Repair Performance Across Adversarial Attacks](assets/adversarial_repair_risk.png)

![Adversarial Benchmark Table](assets/adversarial_benchmark_table.png)

### 5. Model Size and Runtime

The causal extension adds almost no memory overhead compared to the base detector, though running interventions across all 31 candidate nodes takes more inference time:

| Metric | Value |
| :--- | :---: |
| DyC-STG model size | 0.88 MB |
| Counter-STG total size | 0.96 MB (+0.08 MB) |
| Baseline detection latency | ~0.041 s / window |
| Full RCA + repair latency | ~1.190 s / window |
| Runtime overhead ratio | ~28.8× |

## Key Observations & Limitations

- Sparse dynamic graphs and per-sensor threshold calibration both played a big role in keeping false positives low without losing detection quality.
- Virtual repair reduced anomaly risk across every tested attack type. Sudden **spike** and **coordinated** attacks showed the largest risk drops, while slow **drift** attacks were harder to catch and correct.
- Because the RCA step runs counterfactual simulations across candidate nodes, execution time grows noticeably compared to plain detection. Optimizing that search (for instance, screening only high-risk candidate nodes first) is a clear next step.
- Future work includes ablation studies for each module, multi-sensor interventions, edge-friendly optimization, and evaluation on additional CPS benchmarks such as WADI, BATADAL, and HAI.

## Repository Contents

```text
.
├── counter_stg_colab.ipynb                 # Full training, evaluation, RCA, and virtual repair notebook
├── README.md                               # Project summary, observations, and results
└── assets/
    ├── Counter-STG_Technical_Slides.pdf    # Technical presentation slides (no personal details)
    ├── system_architecture.png             # End-to-end architecture diagram
    ├── project_flow.png                    # Observation-to-intervention methodology diagram
    ├── sensor_composition.png              # SWaT 31-sensor composition chart
    ├── dataset_sensor_behavior.png         # Normalized behavior of affected sensors
    ├── detection_performance.png           # Detection metrics comparison chart
    ├── risk_reduction.png                  # Mean anomaly risk before vs. after repair
    ├── adversarial_repair_risk.png         # Repair performance across attack types
    ├── repair_trajectory_example.png       # AIT 503 counterfactual repair trace
    └── adversarial_benchmark_table.png     # Summary table from presentation run
```

## How to Run

1. Open `counter_stg_colab.ipynb` in Google Colab (T4 GPU recommended) or Kaggle Notebooks.
2. Upload the SWaT 31-node CSV files (`swat_a4_a5_strong_31node_model_ready.csv` and `swat_a4_a5_strong_31node_metadata.csv`) and update `DATA_PATH` and `ROOT_METADATA_PATH` in the second code cell if needed.
3. Run the cells sequentially:
   - **Phase 1**: Load data, create sliding windows, scale features, and build the dynamic correlation graph.
   - **Phase 2**: Train `DyCSTG`, calibrate per-sensor thresholds on validation data, and evaluate on the test split.
   - **Phase 3**: Train `SCMLayer` and `CounterfactualGenerator` with synthetic faults (while keeping the detector frozen), run `do()`-based RCA, and evaluate virtual repair.
   - **Phase 4**: Run the adversarial attack benchmark and model size/latency profiling.

## Tech Stack

- **Language**: Python
- **Deep Learning**: PyTorch (CUDA GPU)
- **Data & Evaluation**: NumPy, Pandas, Scikit-learn
- **Visualization**: Matplotlib, Seaborn
