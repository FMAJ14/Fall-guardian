# Digital Guardian – dashboard for the self-trained model

Uses `model/fall_cnn.onnx`, our own CNN trained from scratch (no YOLO or other pretrained model).

## Run

```bash
pip install -r requirements.txt
python run.py
```

Open http://localhost:8001

## How it works

camera → model gives P(fall) for the whole frame → smoothing → P(fall) stays
above 60% for 5 s → alarm → clip saved, alert sent, shown on the dashboard.
It clears after 2 s of "no fall", once P(fall) has dropped below 40%.

## Differences from the YOLO dashboard

The model judges the whole picture, so there are no skeletons, person IDs,
people count, priority, ignore zones or bystander check. Privacy mode pixelates.

`clips.mode: both` in config.yaml saves real camera footage as well as the
pixelated version. Use `privacy` to save only pixelated footage.

## Model training

- `FallGuardian_train_model.ipynb` – training notebook (Google Colab, free GPU)
- `add_normal_images.py` – adds normal (no fall) images so the model doesn't learn "always fall"
- `training_curves.png`, `confusion_matrix.png` – training progress and test results
