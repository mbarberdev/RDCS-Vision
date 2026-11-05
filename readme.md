rdcs vision camera only drone lab vision test.
no flight control or hardware actuation.
below is all the setup steps for Thu, Nov 5th's drone lab test

Below is AI setup boilerplate.



## Setup on the Apple Silicon Mac

Install native Apple Silicon Python 3.11. If Homebrew is already installed:

```bash
brew install python@3.11
```

Then:

```bash
git clone https://github.com/mbarberdev/rdcs-vision.git
cd rdcs-vision
bash setup.sh
source .venv/bin/activate
python vision.py --help
```

Internet is needed to install dependencies and download pretrained weights.
The dependency pins are a conservative baseline; installation and MPS behavior
must be checked on the actual Mac.

## Connect the iPhone

Continuity Camera generally requires compatible macOS/iOS versions, the same
Apple Account with two-factor authentication, and Wi-Fi/Bluetooth enabled.
Enable Continuity Camera on the iPhone. Keep it nearby, mounted, and locked.
A USB connection may require trusting the Mac.

A classmate's Mac and your iPhone may use different Apple Accounts, so do not
assume Continuity Camera will work. Prepare a USB webcam or prerecorded video
as a fallback. A USB cable alone does not make every iPhone a generic webcam.

Grant camera access to the application launching Python—Terminal, iTerm, or
your editor—under System Settings → Privacy & Security → Camera. Restart that
application after changing permission.

Close other camera applications before testing. OpenCV discovery probes numeric
indices; it does not reliably return camera names. Indices can change when
devices reconnect. Some macOS/OpenCV combinations do not expose Continuity
Camera even when FaceTime can see it.

```bash
python vision.py --list-cameras
```

Try the reported indices and visually confirm the correct camera.

## Pipeline sanity check

```bash
python vision.py --source 0 --model yolo11n.pt --seconds 30 --record
```

The pretrained COCO model can check detection using a person, chair, or bottle.
COCO does not contain a drone class. This is not a drone accuracy test.

Weights download on first use. Run once with internet before the lab.

## Custom drone model

Copy trusted, compatible custom weights to models/best.pt:

```bash
python vision.py --source 0 --model models/best.pt --track --record
```

Check the custom model's class names and training dataset. ByteTrack associates
detections across frames; it does not add drone recognition. IDs can change
after occlusion, reconnects, or CPU fallback.

## Useful options

```bash
# Force CPU
python vision.py --device cpu --record

# Prefer MPS, with CPU fallback
python vision.py --device mps --record

# Lower inference resolution
python vision.py --imgsz 416 --record

# Test a local video without a preview window
python vision.py --source test.mp4 --no-preview --record
```

Press q in the preview or Ctrl+C to stop.

## Outputs and timing

Each run creates runs/<UTC timestamp>/ containing:

- frames.csv: one row per processed frame, including frames with no detections.
- detections.csv: bounding boxes, classes, confidence, and optional tracking IDs.
- metadata.json: arguments, timing, device, and exit status.
- raw.mp4 and annotated.mp4 when --record is enabled.

Raw means the decoded frame before drawing, not original sensor data.
The loop records only frames it reads and processes; camera buffering or dropped
frames are not measured.

UTC and monotonic timestamps are sampled immediately after OpenCV returns a
frame. They are host receipt timestamps, not sensor exposure timestamps.
Camera source_position_ms may be unavailable or meaningless for live capture.

Processed FPS includes capture, inference, drawing, recording, and display.
Inference timing includes synchronization on MPS. The first frame includes
model startup overhead.

MP4 files use constant --fps playback timing. They do not preserve variable
capture intervals; use frames.csv for actual measured timing. Requested camera
resolution/FPS may be ignored by the camera backend.

## Before the lab

1. Install dependencies and download the pretrained model.
2. Verify a webcam or prerecorded-video sanity run.
3. Copy custom best.pt weights if available.
4. Confirm the iPhone connection and camera permissions on the actual Mac.
5. Record a short run and inspect both videos and CSV files.

Ultralytics code and pretrained weights have licensing conditions. Review
their license before redistribution or use outside the lab.