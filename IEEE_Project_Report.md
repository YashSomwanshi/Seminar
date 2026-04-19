# A Multimodal Machine Learning approach for Joint Diagnosis: Integrating Stroke Prediction and Brain Tumor Classification

**Abstract**— Early and accurate detection of chronic and acute neurological conditions is paramount for effective clinical intervention. This paper presents a multimodal machine learning and deep learning framework designed to concurrently analyze tabular patient data for stroke prediction and Magnetic Resonance Imaging (MRI) for brain tumor classification. The system rigorously evaluates five distinct data preprocessing pipelines, five machine learning (ML) architectures optimized via GridSearchCV for structured tabular data, and five deep learning (DL) architectures configured for multi-class image analysis. Furthermore, we investigate late-stage multimodal fusion techniques (Feature Concatenation, Weighted Averaging, and Meta-Classifier stacking) to consolidate predictions into a unified diagnostic score. Experimental results demonstrate that tree-based gradient boosting classifiers (e.g., XGBoost) excel on the tabular modality (90.2% Accuracy, 93.6% CV Score), while custom shallow Convolutional Neural Networks (CNN) heavily outpace inflexible Transfer Learning architectures in the constrained image classification tasks. The comprehensive benchmark explores all 125 pipeline combinations, identifying that the integration of XGBoost and Simple CNN architectures produces the global optimum integrated configuration.

---

## I. INTRODUCTION
The integration of distinct data modalities is transforming computer-aided diagnostic systems. Healthcare datasets inherently exhibit extreme multimodality, ranging from structured Electronic Health Records (EHR) to high-dimensional medical imaging. Typically, these modalities are analyzed in isolation, leading to fragmented clinical decision support. In this work, we present an end-to-end multimodal pipeline to concurrently perform chronic stroke risk prediction (via patient tabular data) and acute brain tumor categorical classification (via MRI data). 

The core objective of this project is to perform a large-scale comparative analysis across various hyperparameter and architectural choices in a machine-learning pipeline. By defining a $5 \times 5 \times 5$ hyperparameter space involving different preprocessing methods, tabular classifiers, and image classifiers, we systematically catalog the bounds of performance, culminating in the late integration of modalities through sophisticated fusion models.

## II. METHODOLOGY

The pipeline consists of three central pillars: Data Preprocessing, Unimodal Processing (Tabular ML and Image DL models), and Multimodal Integration.

### A. Dataset Description and Imbalance Handling
The integrated framework operates on two distinct health datasets:
1. **Tabular Data:** The Healthcare Stroke Dataset captures standard patient metrics (`age`, `avg_glucose_level`, `bmi`, `gender`, `work_type`, `smoking_status`, `ever_married`, etc.). The dataset exhibits severe target imbalance, with the positive stroke class representing only ~5% of records. Synthetic Minority Over-sampling Technique (SMOTE) was forcibly injected alongside a 5-Fold Cross Validation pipeline to synthesize minority samples dynamically during the training loop.
2. **Image Data:** A Brain MRI dataset comprising four distinctive classes: `glioma`, `meningioma`, `notumor`, and `pituitary` tumors.

### B. Preprocessing Techniques
Variations in preprocessing hold significant weight over final model efficacy. We deployed five targeted preprocessing techniques for each modality.

**Tabular (CSV) Preprocessing:**
1. **Missing Value Handling:** Median baseline imputation for numerical absences (`bmi`) and localized string handling.
2. **Outlier Mitigation:** Application of the Interquartile Range (IQR) method to strictly cap extreme domain boundaries. 
3. **Label Encoding:** Ordinal constraints bound to binary demographic categories.
4. **One-Hot Encoding:** Feature expansion for multi-category nominal metrics (`smoking_status`, `work_type`).
5. **Feature Scaling & Selection:** Pipeline ingestion of `StandardScaler`/`MinMaxScaler` coupled organically with ANOVA F-value `SelectKBest` (k=10) and Principal Component Analysis (PCA).

**Image Preprocessing:**
1. **Resizing:** Spatial constraint scaling to standard ImageNet dimensions ($224 \times 224 \times 3$).
2. **Normalization:** Intensity scaling dividing tensor floats over constant 255.0 to confine the interval strictly to $[0, 1]$.
3. **Data Augmentation:** Execution of dynamic ImageDataGenerators implementing uniform rotation (20°), width/height shifts (0.1), zoom (15%), and horizontal flipping.
4. **Channel Alteration:** Color space reduction comparing multi-spectral RGB against static 3D Grayscale matrix cloning.
5. **Histogram Equalization:** Enhancing specific radiographic contrast structures using Contrast Limited Adaptive Histogram Equalization (CLAHE) targeting the LAB color space luminance channel.

### C. Tabular Machine Learning Models & Optimization
Five classical models were utilized, optimized across intensive GridSearchCV hyperparameter bounds:
1. **Logistic Regression:** Regularized with varying L2 penalties (`C: [0.01, ..., 10]`) over `lbfgs` and `liblinear` backend solvers.
2. **Support Vector Machine (SVM):** Utilizing probability projection and max-margin spacing across linear and unbounded Radial Basis Function (`rbf`) kernels.
3. **K-Nearest Neighbors (KNN):** Distance-based clustering spanning 3 to 9 neighboring evaluations employing Manhattan and Euclidean scaling bounds.
4. **Random Forest:** Ensemble bagging exploring depth boundaries (5, 10, None) and leaf threshold complexities up to 200 concurrent unpruned trees.
5. **XGBoost:** Gradient boosted framework resolving log-loss metrics across specific learning rates (`[0.01, 0.1, 0.2]`) and strict sub-sampling tree evaluations (`0.8, 1.0`).

### D. Image Deep Learning Models
Five discrete neural networks were evaluated, trained with `Adam` optimization, `val_loss` adaptive learning rate reduction, and Early Stopping patience mapping:
1. **Simple CNN:** 3 sequential Convolutional Blocks (32, 64, 128 filters) compressed via Max Pooling, finalizing in a 256-node flat Dense array.
2. **CNN + BatchNorm + Dropout:** Substantial regularization integrating 4 deeper Conv blocks bounded extensively by Batch Normalization nodes and aggressive dropout cascades up to 50%.
3. **MobileNetV2 Transfer:** Pre-trained on ImageNet utilizing frozen base layers, finalizing predictions globally via Average Pooling mapped directly into a dense dropout classifier block.
4. **ResNet50 Transfer:** Monolithic deep residual connections traversing frozen skip-layers to isolate low-level medical image features.
5. **Custom Deep CNN:** A hyper-specialized parameter-efficient structure mapping 5 consecutive repeating Convolutional blocks (32 to 512 filter layers), replacing flatten layers exclusively with GlobalAveragePooling2D array structures.

### E. Multimodal Fusion Techniques
To generate unified diagnostic confidence, late-fusion aggregates bounded probabilities across the two differing data modalities:
- **Feature Concatenation:** Appending the softmax arrays of the 4-class DL outputs alongside the sigmoid ML probability score, piping the expanded multi-dimensional matrix into a final Logistic Regression aggregator.
- **Weighted Averaging:** Statically scaling predictions utilizing uniform distributions (`dl_weight=0.6, ml_weight=0.4`), forcing the ML binary stroke confidence logic to expand and influence class-distributed tumor risks probabilistically.
- **Meta-Classifier Stacking:** Training a high-level Logistic model strictly generalized around finding conditional dependence relationships embedded between the two stacked isolated model probability matrices across testing folds.

## III. EXPERIMENTAL SETUP
The system encapsulates $125$ experimental pipeline permutation outputs ($5 \times 5 \times 5$ combinations spanning Preprocessing $\times$ ML Framework $\times$ DL Framework).
- ML models utilize 5-Fold Cross Validation evaluated sequentially via accuracy, ROC-AUC, and log-loss thresholds on a strict 80/20 train-test ratio.
- DL Image classifiers run on minimal 3 epoch exposures optimized over 32 batch-size iterations.
- Base configurations rely upon strict global pseudo-random uniform states (`RANDOM_SEED=42`) driving absolute deterministic matrix replication bounds across `TensorFlow` and `Scikit-Learn`.

## IV. RESULTS AND ANALYSIS

A substantial variance in modality execution characteristics was documented across the evaluation matrix.

### A. Modality Unimodal Performance
On tabular inference, gradient ensemble frameworks profoundly outperformed classical statistical bounds largely due to the innate handling capabilities of the generated local SMOTE spaces. **XGBoost** reached the global maximum tabular metric mapping (Accuracy: 90.21%, CV Score: 93.61%, ROC-AUC: 0.7783), followed closely by the Random Forest classifier (Accuracy: 87.57%). Linear constraints such as Logistic Regression and SVM boundary projections suffered dramatically, establishing maximum scaling limits near ~71.8%.

In imaging domains, the basic **Simple CNN** unexpectedly yielded maximum baseline stability with 68.75% validation accuracy, surpassing both the pre-activated Transfer architectures (MobileNetV2 bounding at 62.50%) and the highly convoluted ResNet50 Transfer framework (43.75%). The 5-block Custom Deep CNN severely underperformed globally (25.0%). We deduce these monolithic networks faced extreme chronological under-fitting induced by early timeline restrictions ($E=3$) juxtaposed against intense internal parameterized depth requirements.

### B. High-Performing Combinations and Fusion Efficacy
The primary joint metric optimum was synthesized explicitly by combining predictions mapped from **Simple CNN** arrays coupled dynamically with **XGBoost** stroke evaluations, achieving an integrated Combined System Score boundary mapping of **79.48%**. 

Late Stage fusion aggregations exhibited hard convergence limits explicitly near 68.75% uniform scoring across both Concatenation, Averaging, and Stacking Meta-classification thresholds. Analysis dictates that numerical integration within these scopes was artificially tethered by constrained image probabilistic ceilings forcefully overpowering the tabular domain variance models.

### Output Summary Table (Top 5 Architectural Combinations)

| Image Model | Tabular Model | DL Acc | ML Acc | ML ROC-AUC | Combined Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Simple CNN | XGBoost | 0.6875 | 0.9021 | 0.7783 | **0.7948** |
| Simple CNN | Random Forest | 0.6875 | 0.8757 | 0.7919 | 0.7816 |
| MobileNetV2 | XGBoost | 0.6250 | 0.9021 | 0.7783 | 0.7635 |
| Simple CNN | KNN | 0.6875 | 0.8219 | 0.6509 | 0.7547 |
| MobileNetV2 | Random Forest| 0.6250 | 0.8757 | 0.7919 | 0.7503 |

## V. CONCLUSION
This literature blueprints the execution constraints and convergence stability mappings of 125 unique Machine Learning and Deep Learning archetypes functioning uniformly inside interconnected diagnostic topologies. Our testing concludes definitively that tabular prediction architectures tracking chronic variables are exceedingly well optimized via tree-based ensembles (XGBoost) achieving ~93.6% internal Validation bounds due to synthetic SMOTE normalization. Oppositely, rapid radiological image inference bounds greatly favor shallow custom filters (Simple CNN architectures) explicitly outperforming high-parameter ImageNet configurations (ResNet50) when bound beneath low epoch constraints.

Integrating complex modalities definitively illustrates profound clinical potential but explicitly mandates rigid inter-model calibration metrics natively scaling bounding arrays uniformly to inhibit architectural dimensionality suppression.
