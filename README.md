# EcoSort: Deep Learning-Based Waste Classification

**CS4045 Deep Learning for Perception · Option A (Image Classification)**

EcoSort predicts the category of a waste item from a photo (**cardboard, glass, metal, paper, plastic, trash**) and returns a confidence score. It compares a **baseline CNN trained from scratch** with a **pretrained MobileNetV2 (transfer learning)** on the TrashNet dataset.

> **Intended use:** educational prototype for waste-classification assistance. It does **not** know local recycling rules, and its output is assistance, not a guaranteed recycling decision.

## Results (held-out test set, 378 images)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Baseline CNN (from scratch) | 76.7% | 0.757 |
| MobileNetV2 (frozen backbone) | 82.0% | 0.809 |
| **MobileNetV2 (fine-tuned)** | **83.9%** | **0.832** |

Main findings: the pretrained model is better and trains faster (2.7 min vs 16.6 min); most errors are between visually similar materials (plastic/glass, cardboard/paper); both models are weak under heavy noise, blur and changed backgrounds. Full details are in the report.

## Repository contents

| File / folder | Purpose |
|---|---|
| `EcoSort_Colab_final.ipynb` | The whole pipeline: data, cleaning, split, both models, evaluation, Grad-CAM, robustness tests, demo |
| `app.py` | Optional local web demo (Streamlit) |
| `requirements.txt` | Packages for the local demo |
| `model/` | Trained models (`baseline_cnn.keras`, `mobilenetv2_finetuned.keras`), produced by the notebook |
| `figures/` | All plots used in the report |
| `EcoSort Deep Learning-Based Waste Classification for Smart Waste Sorting.pdf` | Project report |

When run in Colab, the notebook writes its outputs to a folder called `ecosort_outputs/` (with `models/` and `figures/` inside).

## Quick start: run in Google Colab

1. Open `EcoSort_Colab_final.ipynb` in Google Colab (upload it, or open it from Google Drive).
2. `Runtime → Change runtime type → T4 GPU`.
3. `Runtime → Run all`. A full run takes about 20 to 40 minutes.
4. Results appear under `/content/ecosort_outputs/`. A zip of this folder is created at the end.

Tips:
- Set `USE_DRIVE = True` in the Configuration cell to save outputs to Google Drive so they survive a runtime reset.
- If Colab restarts, re-run the notebook from the top (all variables are lost). The saved models in `ecosort_outputs/models/` can be reloaded with `keras.models.load_model(...)`.
- All settings (seed, image size, split, epochs, duplicate threshold) are in one Configuration cell.

## Dataset preparation

- **Source:** TrashNet (Thung and Yang), from the Hugging Face repository `garythung/trashnet` (original: https://github.com/garythung/trashnet).
- **Important:** `load_dataset("garythung/trashnet")` fails on this repository because it is stored as zip files. The Hugging Face page lists 5,054 rows, which is 2 x 2,527: each image is stored twice (a full-size archive and a resized archive). The notebook downloads only `dataset-resized.zip` (about 43 MB, 2,527 unique photos, 512 x 384 pixels) with `huggingface_hub`.
- **Cleaning:** 0 corrupted files; 7 duplicate/near-duplicate photos removed (exact MD5 plus 256-bit difference hash, threshold 8 bits), leaving 2,520 images. Duplicates are removed **before** splitting to avoid test-set leakage.
- **Split:** stratified 70/15/15 with seed 42 (1,764 train / 378 validation / 378 test). A leakage check confirms no identical image is shared between sets.
- **Class imbalance:** `trash` is about 5% of the data; balanced class weights are computed from training labels, and macro-averaged metrics are reported.
- **Licence and attribution:** check the licence on the original GitHub repository and the Hugging Face page, and cite the dataset (see Citations).

## Models

| | Baseline CNN | MobileNetV2 |
|---|---|---|
| Idea | Small VGG-style CNN trained from scratch | ImageNet-pretrained backbone + new 6-class head |
| Parameters | 1.18 M | 2.27 M |
| Training | Adam 1e-3, 60 epochs | Phase 1 frozen (lr 1e-3, 13 epochs), phase 2 fine-tune last 30 layers (lr 1e-5, 20 epochs), BatchNorm kept frozen |
| Input | 224 x 224, same augmentation and split for both | same |

Augmentation (training only, inside the model): flips, rotation, zoom, translation, brightness, contrast. Early stopping and learning-rate reduction use validation loss. The fine-tuned vs frozen MobileNetV2 variant is chosen by **validation** macro-F1, never the test set.

## Evaluation

Accuracy, macro precision/recall/F1, weighted F1, per-class precision/recall/F1, confusion matrices, bootstrap confidence intervals, misclassified-image gallery, Grad-CAM, synthetic robustness tests (lighting, noise, blur, rotation, zoom, background replacement), calibration (ECE) and a confidence-threshold table.

### Optional: real supplementary test photos

To test generalization on conditions different from TrashNet:

1. Take about 15 to 30 photos per class on varied backgrounds, lighting and angles. Use only your own photos, and record how, when and where you collected them.
2. Zip them as `cardboard/ glass/ metal/ paper/ plastic/ trash/` (folder names must match the class names).
3. In the notebook set `UPLOAD_SUPP_ZIP = True` (or set `SUPP_DIR`) and run the supplementary cell.
4. These photos are used **only for testing, never for training**, and are reported separately from the TrashNet test results.

## Demo

### Option A: Gradio inside Colab (quickest)

After the models are saved, add a new cell:

```python
!pip -q install gradio
import gradio as gr, numpy as np
from PIL import Image, ImageOps
from tensorflow import keras

CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
model = keras.models.load_model("/content/ecosort_outputs/models/mobilenetv2_finetuned.keras")

def classify(img):
    arr = np.asarray(ImageOps.exif_transpose(Image.fromarray(img)).convert("RGB").resize((224, 224), Image.BILINEAR), dtype="float32")
    p = model.predict(arr[None], verbose=0)[0]
    return {c: float(v) for c, v in zip(CLASS_NAMES, p)}

gr.Interface(fn=classify, inputs=gr.Image(type="numpy"),
             outputs=gr.Label(num_top_classes=3),
             title="EcoSort: waste category assistant (educational prototype)").launch(share=True, debug=True)
```

This depends on an active Colab session. The shared link stops working when the session ends.

### Option B: Streamlit on your own laptop (more reliable for a presentation)

1. The trained model is already in `model/mobilenetv2_finetuned.keras`, which is where `app.py` loads it from.
2. Create a virtual environment with a Python version supported by TensorFlow, then install:
   ```bash
   pip install -r requirements.txt
   ```
3. Run:
   ```bash
   streamlit run app.py
   ```
4. Open the local address printed in the terminal (usually http://localhost:8501), upload a photo or use the camera.

The model file is loaded directly by the app, so no separate backend server is needed. Use the same TensorFlow/Keras versions as Colab (see Environment below); a `.keras` file saved by a newer Keras may not load in an older one.

## Environment

Python 3 on Google Colab, TensorFlow 2.21.0, Keras 3.13.2, scikit-learn, NumPy, pandas, matplotlib, seaborn, Pillow, SciPy, `huggingface_hub`. Fixed seed 42; GPU operations are not perfectly deterministic, so small run-to-run differences are possible.

## Limitations

- Small dataset (2,520 images) photographed on a plain white background; real-world accuracy is likely lower than the test score.
- Only 21 `trash` test images, so its metrics are unstable. Results use one split and one seed.
- Some labels are ambiguous or wrong; the duplicate threshold can occasionally remove a non-duplicate.
- The baseline CNN was still improving when its 60 epochs ended.
- Both models are weak under heavy noise and blur; the synthetic background test is only a proxy.
- Categories are materials, not local recycling rules.

## Team

- Haya Amir Kazi
- Ghina Durrani
- Maira Qazi

## Citations and acknowledgements

- G. Thung and M. Yang, "Classification of Trash for Recyclability Status," Stanford CS229 project report, 2016 (TrashNet).
- M. Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks," CVPR 2018.
- J. Deng et al., "ImageNet: A large-scale hierarchical image database," CVPR 2009.
- R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization," ICCV 2017.
- TensorFlow/Keras, scikit-learn, Hugging Face Hub.
- **AI assistance:** AI was used to help draft the notebook code, report and presentation. The group reviewed the results and is responsible for the content, as required by the course policy on AI-assisted work.
