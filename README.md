# Digital Guardian — dashboard for the self-trained model

Uses `model/fall_cnn.onnx` (a copy of the model in CPIT499).

## Run

```bash
cd ~/Desktop/Test
source .venv/bin/activate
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
