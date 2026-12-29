# RealWaste Classification and Explainability

Classifies waste images into the 9 RealWaste classes and compares three models: a custom CNN trained from scratch, MobileNetV3-Large and EfficientNet-B0 (both pretrained on ImageNet).

## Results

RealWaste test set (716 images, 9 classes):

| Model | Accuracy | Macro F1 |
|---|---|---|
| Baseline CNN | 58.1% | 0.587 |
| MobileNetV3-Large | 91.6% | 0.923 |
| EfficientNet-B0 | 92.5% | 0.930 |

Generalization test, without retraining, on the 5 shared classes (cardboard, glass, metal, paper, plastic):

| Model | RealWaste accuracy (466) | External accuracy (5,565) | RealWaste macro F1 | External macro F1 |
|---|---|---|---|---|
| Baseline CNN | 58.4% | 25.2% | 0.642 | 0.189 |
| MobileNetV3-Large | 91.6% | 55.9% | 0.933 | 0.561 |
| EfficientNet-B0 | 92.1% | 61.3% | 0.938 | 0.615 |

Background removal test, without retraining, on the 716 RealWaste test images (accuracy):

| Model | Original | White background | Gray background |
|---|---|---|---|
| Baseline CNN | 58.1% | 9.9% | 14.7% |
| MobileNetV3-Large | 91.6% | 47.6% | 47.9% |
| EfficientNet-B0 | 92.5% | 52.1% | 10.2% |

All results come from one training seed (42).

## Project layout

| Path | Contents |
|---|---|
| `src/` | Data preparation, training, evaluation and explainability code |
| `app/` | Streamlit app |
| `configs/experiment.yaml` | Training settings |
| `artifacts/models/` | Trained checkpoints, metrics and confusion matrices |
| `artifacts/splits/` | Train, validation and test split |
| `artifacts/xai/` | Explainability examples |
| `artifacts/external_test/` | Generalization test results |
| `artifacts/background_test/` | Background removal test results |
| `RealWaste Presentation.pptx` | Presentation |
| `RealWaste Paper.pdf` | Paper |
| `RealWaste_Notebook.ipynb` | Notebook with all the main results |

## Setup

```bash
pip install -r requirements.txt
```

The datasets are not included. Download them and place them as follows:

- [RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste) in `data/raw/RealWaste/<class>/`
- [Garbage Classification (12 classes)](https://www.kaggle.com/datasets/mostafaabla/garbage-classification) in `Extra Data/garbage_classification/<class>/`

## Run

```bash
# Notebook
pip install notebook
jupyter notebook RealWaste_Notebook.ipynb

# App
streamlit run app/streamlit_app.py

# Generalization test
python -m src.eval.evaluate_external

# Background removal test (downloads U2-Net, about 176 MB, on the first run)
pip install onnxruntime
python -m src.eval.evaluate_background
```
