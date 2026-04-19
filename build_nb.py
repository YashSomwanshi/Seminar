import nbformat as nbf
import os

files_to_read = [
    "config.py",
    "preprocessing.py",
    "dl_models.py",
    "ml_models.py",
    "fusion.py",
    "experiments.py",
    "evaluation.py",
]

# Read the contents of each file
file_contents = {}
for f in files_to_read:
    with open(f, "r", encoding="utf-8") as file:
        file_contents[f] = file.read()

nb = nbf.v4.new_notebook()

# 1. Imports and Installs
cell_installs = """!pip install tensorflow scikit-learn xgboost opencv-python matplotlib seaborn pandas numpy imbalanced-learn fpdf"""

# Ensure PDF results cell has the required PDF imports
cell_pdf = """from fpdf import FPDF
import os

def generate_comprehensive_pdf(dl_results, ml_results, fusion_results, experiment_df, best_results):
    pdf = FPDF()
    pdf.add_page()
    
    # Title
    pdf.set_font("Arial", size=18, style='B')
    pdf.cell(200, 10, txt="Multimodal Deep Learning System Report", ln=True, align='C')
    pdf.set_font("Arial", size=14)
    pdf.cell(200, 10, txt="Early Detection of Chronic Diseases", ln=True, align='C')
    pdf.ln(10)
    
    # Section 1: Preprocessing & Data Info
    pdf.set_font("Arial", size=14, style='B')
    pdf.cell(200, 10, txt="1. Implementation Overview", ln=True)
    pdf.set_font("Arial", size=11)
    pdf.multi_cell(0, 7, txt="Applied 5 preprocessing techniques on CSV data (missing values, IQR outliers, label encoding, one-hot, SelectKBest) and 5 techniques on Image data (Resizing, Normalization, Augmentation, Grayscale, CLAHE Histogram EQ).")
    pdf.ln(5)
    
    # Section 2: DL Models
    pdf.set_font("Arial", size=14, style='B')
    pdf.cell(200, 10, txt="2. Deep Learning Models (Brain MRI Classification)", ln=True)
    pdf.set_font("Arial", size=11)
    for k, v in dl_results.items():
        pdf.cell(200, 7, txt=f"- {k}: {v['val_accuracy']:.4f} Acc | {v['val_loss']:.4f} Loss", ln=True)
    pdf.ln(5)
    
    # Section 3: ML Models
    pdf.set_font("Arial", size=14, style='B')
    pdf.cell(200, 10, txt="3. Machine Learning Models (Stroke Prediction CSV)", ln=True)
    pdf.set_font("Arial", size=11)
    for k, v in ml_results.items():
        pdf.cell(200, 7, txt=f"- {k}: {v['accuracy']:.4f} Acc | {v['roc_auc']:.4f} ROC-AUC", ln=True)
    pdf.ln(5)
    
    # Section 4: Fusion Results
    pdf.set_font("Arial", size=14, style='B')
    pdf.cell(200, 10, txt="4. Multimodal Fusion Techniques", ln=True)
    pdf.set_font("Arial", size=11)
    for k, v in fusion_results.items():
        pdf.cell(200, 7, txt=f"- {k}: {v['accuracy']:.4f} Acc", ln=True)
    pdf.ln(5)
    
    # Graphs 
    pdf.add_page()
    pdf.set_font("Arial", size=14, style='B')
    pdf.cell(200, 10, txt="5. Evaluation Matrix & Graphs", ln=True)
    pdf.ln(5)
    if os.path.exists("results/accuracy_comparison.png"):
        pdf.image("results/accuracy_comparison.png", w=180)
        pdf.ln(5)
        
    pdf.add_page()
    if os.path.exists("results/experiment_heatmap.png"):
        pdf.image("results/experiment_heatmap.png", w=180)
        pdf.ln(5)

    pdf.add_page()
    if os.path.exists("results/roc_curves_ml.png"):
        pdf.image("results/roc_curves_ml.png", w=180)
        pdf.ln(5)

    report_path = os.path.join("results", "Final_Multimodal_Report.pdf")
    pdf.output(report_path)
    print(f"\\n✅ Comprehensive PDF generated: {report_path}")

# Run the full pipeline function to get results and generate PDF
dl_res, ml_res, fus_res, exp_df, b_res = main()
generate_comprehensive_pdf(dl_res, ml_res, fus_res, exp_df, b_res)
"""

# Orchestrate the notebook blocks
cells = [
    nbf.v4.new_markdown_cell("# Multimodal Deep Learning & ML Complete Pipeline\\nThis notebook covers 5 DL models, 5 ML models, 3 Multimodal Fusions, Experiment Matrices, and evaluation plots, finally exporting a PDF summary report."),
    nbf.v4.new_code_cell(cell_installs)
]

for filename, content in file_contents.items():
    cells.append(nbf.v4.new_markdown_cell(f"### Running module: `{filename}`"))
    cells.append(nbf.v4.new_code_cell(content))

# Manually insert main logic to orchestrate these functions in the notebook
cell_main_logic = """
# Run Main Execution Logic to trigger all components defined above
def main():
    import time
    start_time = time.time()
    
    print("--------------------------------\\n1. PREPROCESSING\\n--------------------------------")
    X_train_csv, X_test_csv, y_train_csv, y_test_csv = preprocess_csv_full()
    X_train_img, X_test_img, y_train_img, y_test_img, class_names = preprocess_images_split(apply_histogram_eq=True)
    
    print("\\n--------------------------------\\n2. DEEP LEARNING (5 MODELS)\\n--------------------------------")
    dl_results = train_all_dl_models(X_train_img, y_train_img, X_test_img, y_test_img)
    
    print("\\n--------------------------------\\n3. MACHINE LEARNING (5 MODELS)\\n--------------------------------")
    ml_results = train_all_ml_models(X_train_csv, y_train_csv, X_test_csv, y_test_csv, use_smote=True)
    
    print("\\n--------------------------------\\n4. MULTIMODAL FUSION\\n--------------------------------")
    best_dl_name = max(dl_results, key=lambda k: dl_results[k]['val_accuracy'])
    best_dl = dl_results[best_dl_name]
    best_ml_name = max(ml_results, key=lambda k: ml_results[k]['accuracy'])
    best_ml = ml_results[best_ml_name]

    dl_train_proba = best_dl['model'].predict(X_train_img, verbose=0)
    dl_test_proba = best_dl['pred_proba']
    ml_test_proba = best_ml['pred_proba']
    
    if hasattr(best_ml['best_model'], 'predict_proba'):
        ml_train_proba = best_ml['best_model'].predict_proba(X_train_csv)[:, 1]
    else:
        ml_train_proba = best_ml['best_model'].decision_function(X_train_csv)
        
    dl_train_labels = np.argmax(y_train_img, axis=1)
    dl_test_labels = np.argmax(y_test_img, axis=1)

    fusion_results = run_all_fusions(
        best_dl, best_ml, 
        dl_train_proba, dl_test_proba, 
        ml_train_proba, ml_test_proba, 
        dl_train_labels, dl_test_labels
    )
    
    print("\\n--------------------------------\\n5. EXPERIMENT MATRIX\\n--------------------------------")
    experiment_df = create_experiment_matrix(dl_results, ml_results, fusion_results)
    
    print("\\n--------------------------------\\n6. SYSTEM EVALUATION & PLOTS\\n--------------------------------")
    run_all_evaluations(dl_results, ml_results, y_test_csv, experiment_df)
    
    best_results = identify_best_models(experiment_df, dl_results, ml_results, fusion_results)
    print(f"\\nTotal execution time: {(time.time() - start_time) / 60:.2f} minutes")
    
    return dl_results, ml_results, fusion_results, experiment_df, best_results
"""

cells.append(nbf.v4.new_markdown_cell("### Running Pipeline execution"))
cells.append(nbf.v4.new_code_cell(cell_main_logic))

cells.append(nbf.v4.new_markdown_cell("### Generating Final Output PDF"))
cells.append(nbf.v4.new_code_cell(cell_pdf))

nb['cells'] = cells

with open('multimodal_pipeline.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
    
print("Comprehensive Notebook 'multimodal_pipeline.ipynb' created successfully!")
