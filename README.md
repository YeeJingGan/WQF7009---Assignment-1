# WQF7009 Explainable AI Assignments

| Assignment | Topic | Files |
|---|---|---|
| 1 | SHAP for a stroke prediction model | `01_`–`03_` notebooks, `docs/assignment1/Task5_SHAP_Explanation.pptx` |
| 2 | LRP and Grad-CAM for brain tumour MRI | `04_`–`05_` notebooks, `docs/assignment2/WQF7009 XAI Assignment 2 Slides - Gan Yee Jing 25102061.pptx` |
| 3 | Pneumonia chest X-ray: 3 models + 2 XAI methods | `06_`–`08_` notebooks |

# Assignment 3
XAI on chest X-ray data: pneumonia classification

| File | Content |
|---|---|
| `06_xray_eda.ipynb` | Task 1: loading, input/target, EDA (class balance, size, intensity, patients, duplicates), patient-grouped train/val split, preprocessing |
| `07_xray_models.ipynb` | Task 2: M1 logistic regression (pixels), M2 SVM (HOG features), M3 VGG16 (pretrained, block 5 fine-tuned); F1 comparison on the test set |
| `08_xray_xai.ipynb` | Tasks 3–6: Grad-CAM and LIME on M3 for the same five test cases, region checks, deletion test, LIME stability, method comparison |
| `data/xray_split.csv` | Split used by all models (path, split, label, patient) |

Run the notebooks in order (06 → 07 → 08) from the repo root. On CPU, `07_` takes about 2 hours the first time (VGG16), then loads saved models from `models/`; `08_` takes about 50 minutes (LIME).

Download the [Kaggle dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) and unzip it so `data/chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}` exists (gitignored).

## Folder layout

| Folder | Content |
|---|---|
| root | Notebooks (`01_`–`08_`), `requirements.txt` |
| `docs/assignmentN/` | Brief, rubric, report template, report and slides for each assignment (gitignored) |
| `figures/`, `models/`, `data/` | Notebook outputs and inputs |
| `shared/` | Course code (gitignored) |

# Assignment 2
XAI on MRI Data: explaining a brain tumour classifier with LRP and Grad-CAM

## Files

| File | Content |
|---|---|
| `04_mri_eda.ipynb` | Tasks 1–2: downloads the dataset to `data/brain_mri`; EDA (class balance, image size, intensity, CT-like images, duplicates and train/test leakage) |
| `05_mri_lrp_gradcam.ipynb` | Task 3: VGG16 from `05_lrp.py` fine-tuned on the MRI data, test evaluation (new vs seen scans), LRP, Grad-CAM, case figures, explanation metrics, discussion |
| `docs/assignment2/WQF7009 XAI Assignment 2 Slides - Gan Yee Jing 25102061.pptx` | Task 4: data scientist → doctor and doctor → patient slides |
| `figures/` | Figures saved by both notebooks |
| `shared/` | Course code from deepfindr/xai-series, including `05_lrp.py` (gitignored) |

## How to run
1. `pip install -r requirements.txt` (CPU PyTorch is enough).
2. Run `04_mri_eda.ipynb` from the repo root. If `data/brain_mri` is missing, it clones [SartajBhuvaji/Brain-Tumor-Classification-DataSet](https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet) and copies its `Training/` and `Testing/` folders to `data/brain_mri/training` and `data/brain_mri/testing`, the paths `05_lrp.py` reads.
3. Run `05_mri_lrp_gradcam.ipynb`. The first run trains the model (~35 min on CPU) and saves it to `models/`; later runs load it.

The dataset (`data/brain_mri/`) and model weights (`models/`) are not committed.

# Assignment 1
Using SHAP for Stroke Prediction Model

## Instructions

### Task 1: Exploratory Data Analysis
1. Download the GitHub codes.
2. Perform the Exploratory Data Analysis by running `00_data_exploration.py`.

### Task 2: Create SHAP Explainer
Create a SHAP explainer for the stroke prediction model.

### Task 3: Visualize Local Explainer using Force Plot
Visualize the local explanation using a SHAP force plot.

### Task 4: Visualize Global Explainer using Summary Plot
Visualize the global explanation using a SHAP summary plot.

### Task 5: Prepare Three Slides Explaining the Model using SHAP
Explain the model from the perspective of each audience:
1. As a Data Scientist
2. As a Doctor
3. As a Patient

### Task 6: Deep SHAP or Kernel SHAP
Create a Deep SHAP or Kernel SHAP explainer and explain a chosen black-box model that is different from the one used in Task 2.
