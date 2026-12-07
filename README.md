# TobGrade AI — VS Code Website

A Streamlit app that **runs actual predictions** on cured tobacco leaf images using your **already-trained MobileNetV2** from Google Colab. It supports the classes `L1L`, `L2L`, `L3L` and shows an image preview, prediction probabilities, session history, and real recorded model metrics.

## 1. Open the project

1. Extract `TobGrade_VSCode_Ready.zip`.
2. Open **VS Code → File → Open Folder → TobGrade_VSCode_Ready**.
3. Have **Python 3.11 (64-bit)** installed on Windows. In VS Code, open **Terminal → New Terminal**.

## 2. Install packages (only once)

Use the Windows PowerShell terminal:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If Python 3.11 is installed under the `python` command rather than `py -3.11`, replace the first line with `python -m venv .venv`. TensorFlow installation can download a large package; a working internet connection is required for installation.

## 3. Add the trained model from Google Drive

In your Google Drive open:

`My Drive → Final Tob Grade → TobGrade_Deployment`

Download **both**:

- `best_model.keras` — trained MobileNetV2 model from Colab
- `classes.json` — original class order from Colab, expected `["L1L", "L2L", "L3L"]`

Place both files in this project's **`models`** folder, so that the actual paths are:

```
TobGrade_VSCode_Ready/
    app.py
    tobgrade_core.py
    requirements.txt
    .streamlit/config.toml
    models/
        best_model.keras
        classes.json
```

**You do not need to download or copy the 7,464 training images to VS Code.** The model already learned from them during Colab training.

## 4. Run website

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL shown by Streamlit, usually `http://localhost:8501`.

Or after installation double-click `RUN_TOBGRADE.bat`.

## 5. How to use

- **Home:** Project overview and grade explanations
- **Classify Leaf:** Upload a real leaf photo (JPG/PNG) → click **Analyze Leaf** → get prediction from the `.keras` model
- **Prediction History:** Shows predictions made in the current session; supports CSV export
- **Model Dashboard:** Displays your real Colab results
- **About:** Explains the ML architecture and setup

If either model file is missing, image upload/preview still works but **Analyze Leaf stays disabled**. The app **never fabricates predictions**.

## Technical notes

- Your Colab MobileNetV2 was built with input shape **224×224×3**, including a Keras layer `Rescaling(1./127.5, offset=-1)` within the model. The website applies the **same TensorFlow bilinear resize** as training and **does not rescale externally**. Adding `/255` preprocessing in the website would produce incorrect results.
- Classes are loaded in the exact `classes.json` order to prevent mapping wrong meanings onto predictions.
- Current model: **55.29% final test accuracy** (413/747), **56.03% validation accuracy**, **0.54 macro F1**. For L2L the final test recall was only 42.5%. This is an **educational prototype**, not a reliable commercial grading tool.
- Dataset: [Harvard Dataverse — Virginia Flue-Cured Tobacco Leaf Images](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/TTPLFT). The grading classes are from the source research and are **not automatically identical to the Philippine grading system**.
- Prediction history is only in session memory; images are not permanently saved by the application.

## Troubleshooting

- **Model not available**: check filenames `best_model.keras` and `classes.json` under `models/`.
- **No module named tensorflow/streamlit**: run the installation command above using `.venv\Scripts\python.exe`.
- **`py -3.11` not found**: install Python 3.11 or use an existing compatible Python, then create a fresh virtual environment.
- **Wrong model output shape**: only use the trained 3-class TobGrade MobileNetV2 `.keras` model and its matching `classes.json`.
- **App running but photo result missing**: select an image and click **Analyze Leaf**. Results are only shown when the model successfully executes.

## Important

`best_model.keras` is **not included in this ZIP** because it lives in **your Google Drive**, not in this chat. Copy it from your own training artifacts as instructed above.
