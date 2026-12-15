# Fall Guardian v4 – Own trained CNN Model

Detects people who have fallen using our own CNN model, trained from scratch (no YOLO or other pretrained model).

## Files
- `FallGuardian3.0.py` – the app: reads the camera, runs the model, raises an alarm if someone stays fallen for 5 seconds, and logs events to a CSV file.
- `FallGuardian_train_model.ipynb` – the training notebook (run on Google Colab with a free GPU).
- `fall_cnn.onnx` – the trained model.
- `fall_cnn.json` – model settings and test results.

## Run
pip install -r requirements.txt
python FallGuardian3.0.py
