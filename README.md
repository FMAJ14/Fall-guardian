# Digital Guardian v3 — Multi-Camera Fall Detection (Prototype)

Real-time detection of people who have fallen and are not getting up, for
every person in view of every connected camera, with a web control room for
security staff.

```
 Cameras ──▶ Camera workers (one per camera) ──▶ Hub ──▶ SQLite event store
 (webcam,     pose (YOLO11-Pose) + tracking            ├─▶ Alerts (console, Telegram)
  iPhone,     fall engine: posture, fall movement,     └─▶ Web dashboard
  RTSP CCTV,  stillness, bystanders, ignore zones           live views · alarms ·
  video file) skeleton-only clips + keypoints               clips · history
```

## What's new in v3

| Area | Feature |
|---|---|
| **Detection** | **Fall-movement cue** — the hips dropping sharply within ~1 s. A fall followed by stillness alarms after **5 s**; someone found already lying (fall off-camera) alarms after **15 s**. |
| | **Bystander cue** — people gathering around someone on the floor confirms the alarm faster and raises it to **HIGH** priority. |
| | **Ignore zones** per camera (benches, play areas, prayer areas) — drawn with `tools/draw_zones.py`. |
| | **Hidden-hips fallback** — still works when the lower body is blocked (counters, shelves). |
| | **ID-switch recovery** — keeps a person's timer/alarm when the tracker changes their ID while lying or getting up. |
| **Multi-camera** | All cameras run at the same time; automatic reconnect with backoff; each camera has its own thresholds. |
| **Alerts** | Console + Telegram (with a skeleton snapshot); **escalation** if nobody acknowledges within 2 min; **camera offline / back online** alerts; "person got up" notices. |
| **Dashboard** | Live camera grid, flashing alarm banner + sound, alarm cards with Acknowledge / Real fall / False alarm, clip player (10 s before → 10 s after), event history with response times, per-camera privacy toggle, works on a phone. |
| **Privacy** | Saved clips and snapshots are **always skeleton-only**, whatever the live view shows. |
| **Data** | SQLite event store (`data/guardian.db`), clips in `data/events/<id>/`. |
| **Learning loop** | Every staff decision ("real fall" / "false alarm") becomes a labeled keypoint sequence → `tools/export_training_data.py`. |
| **Evaluation** | `tools/evaluate.py` — precision, recall, F1, false alarms per hour, detection latency on labeled videos. |
| **Tests** | 15 unit tests on synthetic skeletons (`python -m pytest tests`). |

---

## Quick start

```bash
cd digital_guardian_v3
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run.py
```

Open **http://localhost:8000**. The model (~6 MB) downloads on the first run.
Other devices on the same Wi-Fi (e.g. a guard's phone) can open the
"on your network" address printed at startup.

**macOS:** the first time, allow camera access for Terminal / your IDE
(System Settings → Privacy & Security → Camera), then restart it.

Click **🔇 Sound off** once on the dashboard to enable the alarm sound
(browsers block sound until you interact with the page).

### Demo script

1. Stand in front of the camera — you appear as a green skeleton with an ID.
2. Fall (safely, onto a mat) and stay still → the box turns orange with a
   countdown (`3.2/5s`) → red **FALL**, banner, sound, alert.
3. On the dashboard: **Acknowledge** → **View clip** → **Real fall — handled**.
4. Lie down slowly instead → takes the longer 15 s path (no fall movement).
5. Lie down but keep moving (stretching) → never alarms.
6. Have a friend stand next to you while you lie still → **HIGH** priority.
7. Unplug the external camera → "Camera offline" alarm; plug it back → "back online".

---

## Configuration — `config.yaml`

Everything is in one file; the comments explain each setting. The main parts:

```yaml
cameras:
  - id: cam1
    name: Built-in camera
    location: Lab — desk
    source: 0                  # webcam index · rtsp://… · http://… · video file
    mirror: true
    privacy: true
    ignore_zones: []
    detection:                 # optional per-camera overrides
      confirm_without_drop_sec: 20
```

* **Second webcam / iPhone (Continuity Camera):** add a camera with `source: 1`.
* **IP / CCTV camera:** `source: rtsp://user:pass@IP:554/stream1` (path varies by brand).
* **Demo footage:** `source: videos/clip.mp4` plus `loop: true` — plays in real time.

### Ignore zones

```bash
python tools/draw_zones.py 0          # or an RTSP URL, or an image
```
Click the corners of each area, `n` for the next zone, `q` to finish — it
prints YAML to paste under that camera. Zones show as grey areas on the live view.

### Telegram alerts (free, ~3 minutes)

1. In Telegram, message **@BotFather** → `/newbot` → copy the **token**.
2. Send any message to your new bot, then open
   `https://api.telegram.org/bot<TOKEN>/getUpdates` and copy `"chat":{"id": …}`.
   (For a group: add the bot to the group, send a message there, use that chat id.)
3. Set them as environment variables (keeps secrets out of the config) and enable:
   ```bash
   export TELEGRAM_BOT_TOKEN=123456:ABC...      # Windows: set TELEGRAM_BOT_TOKEN=...
   export TELEGRAM_CHAT_ID=987654321
   ```
   ```yaml
   alerts:
     telegram:
       enabled: true
   ```

---

## How detection works

For each tracked person, every frame:

| Cue | Measured as | Why |
|---|---|---|
| Posture | torso tilt > 60°, plus box wider than tall **or** head at hip height | lying down |
| Fall movement | hips drop ≥ 30 % of body height within 1 s | the fall itself |
| Stillness | joints move < 0.3 body-heights / second | not getting up |
| Bystanders | upright people within 1.5 body-lengths | someone's attending to them |
| Ignore zone | the person's ground point is inside a zone | benches, play areas |

All measurements are relative to the person's own size and measured per
second, so they work for near and far people and at any frame rate.

Alarm = posture **and** stillness held continuously for 5 s (with fall
movement or bystanders) or 15 s (without). Any break resets the timer. The
alarm clears after the person has been upright for 1.5 s, but the **event stays
open until staff close it** — someone who got up after a fall may still need help.

---

## Evaluation (for your report)

Download a public dataset — e.g. the **UR Fall Detection Dataset** (University
of Rzeszów; file names like `fall-01-cam0.mp4`, `adl-01-cam0.mp4`, labels are
taken from the names automatically) or **Le2i**. Then:

```bash
python tools/evaluate.py --videos path/to/urfall
python tools/evaluate.py --videos path/to/videos --labels labels.csv   # video,label,fall_time
```

Dataset fall clips are short and often end a few seconds after the fall,
before the live confirmation time. Either evaluate with shorter confirmation
times (`--set confirm_with_drop_sec=2 --set confirm_without_drop_sec=4`) or hold
the last frame (`--pad-end-sec 10`, which assumes the person stays down) —
state which one you used in the report. Results go to `eval_results.csv` and
`eval_summary.json`.

Good report material: a table of precision / recall / false alarms per hour
for **v2 thresholds vs v3** (fall-movement cue on/off — set
`confirm_with_drop_sec` equal to `confirm_without_drop_sec` to switch it off).

## Training data

```bash
python tools/export_training_data.py      # → training_data.npz
```
Collects every alarm that staff closed as "Real fall" or "False alarm":
`X (N, 64, 17, 3)` body-normalized keypoint sequences from 8 s before to 8 s
after the alarm, `y` = 1 real fall / 0 false alarm. This is the input for the
planned learned classifier (LSTM / 1D-CNN / ST-GCN), which would replace the
hand-tuned thresholds.

---

## Project layout

```
run.py                     start everything
config.yaml                all settings
guardian/
  detector.py              fall engine — pure NumPy, no camera/UI (unit-tested)
  pose.py                  YOLO11-Pose + ByteTrack wrapper
  camera_worker.py         one thread per camera: capture → pose → detect → stream
  clips.py                 skeleton-only clips + keypoint sequences per event
  hub.py                   shared state, camera health monitor, escalation
  storage.py               SQLite event store (the only file that knows SQL)
  alerts.py                console + Telegram delivery thread
  render.py                skeleton / status drawing
  server.py                Flask API + MJPEG streams
  web/dashboard.html       control-room UI
tools/
  draw_zones.py            draw ignore zones
  evaluate.py              accuracy metrics on labeled videos
  export_training_data.py  feedback → training set
tests/test_detector.py     15 unit tests
data/                      created at runtime: guardian.db, events/<id>/
```

## Scaling path (beyond the prototype)

The prototype runs everything in one process (one thread per camera), which
is fine for a few cameras on a laptop. The code is split so each step to a
real deployment touches one place:

| Step | Change |
|---|---|
| More cameras | Run `CameraWorker` as separate processes or on edge devices (e.g. NVIDIA Jetson near the cameras); replace the in-memory calls in `hub.py` with MQTT / Redis messages. |
| Faster inference | Export the model to ONNX / TensorRT; batch frames from several cameras on one GPU. |
| Database | Swap `storage.py` for PostgreSQL — nothing else uses SQL. |
| Accuracy | Train the classifier on `export_training_data.py` output + public datasets. |
| Users | Add login and roles to the dashboard (guard / supervisor / admin) and an audit log. |
| Alerts | Add SMS / WhatsApp Business / radio-system channels in `alerts.py`. |

## Known limitations

* Thresholds are hand-tuned; tune per camera angle on real footage.
* Cameras looking almost straight down make the torso angle unreliable.
* A person falling **toward** the camera looks shorter, not wider.
* Crowds cause ID switches and occlusion (partly handled).
* Children lying on the floor, people resting on the floor, cleaners kneeling
  for a long time → use ignore zones, staff feedback, and later the classifier.
* Legal: in Saudi Arabia, camera monitoring falls under the **PDPL** — signage,
  purpose limitation and retention rules apply. Privacy mode + skeleton-only
  storage are designed to help with this.
