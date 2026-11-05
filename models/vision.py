# PRE JETSON TESTING
#If you are reading this you are not testing on a Jetson!!

import argparse
import csv
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def open_capture(source):
    # AVFoundation is the native macOS camera backend.
    if isinstance(source, int) and platform.system() == "Darwin":
        return cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION)
    return cv2.VideoCapture(source)


def discover(limit):
    for index in range(limit):
        cap = open_capture(index)
        try:
            ok, frame = cap.read() if cap.isOpened() else (False, None)
            if ok:
                h, w = frame.shape[:2]
                print(f"Camera {index}: {w}x{h}")
        finally:
            cap.release()


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list-cameras", action="store_true")
    parser.add_argument("--scan-limit", type=int, default=5)
    parser.add_argument("--source", default="0", help="Camera index or video path")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    parser.add_argument("--track", action="store_true")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=float, default=30,
                        help="Requested camera FPS and constant recording FPS")
    parser.add_argument("--seconds", type=float, default=0,
                        help="0 means run until q or Ctrl+C")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--output", default="runs")
    args = parser.parse_args()

    if args.list_cameras:
        discover(args.scan_limit)
        return
    if args.fps <= 0:
        parser.error("--fps must be positive")

    available = torch.backends.mps.is_available()
    device = "mps" if available and args.device != "cpu" else "cpu"
    if args.device == "mps" and not available:
        print("MPS unavailable; using CPU.")

    source = int(args.source) if args.source.isdecimal() else args.source
    cap = open_capture(source)
    if not cap.isOpened():
        raise RuntimeError("Cannot open source. Check index and camera permission.")
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, args.fps)

    run = Path(args.output) / datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    run.mkdir(parents=True)
    model = YOLO(args.model)
    writers = []
    start = time.perf_counter()
    count = 0
    status = "running"

    metadata = {
        "arguments": vars(args), "started_utc": utc_now(),
        "initial_device": device,
        "camera_reported_fps": cap.get(cv2.CAP_PROP_FPS),
        "timestamp_semantics": "Host time immediately after successful read; "
                               "not sensor exposure time.",
        "recording_semantics": "Constant FPS; consult frames.csv for real timing.",
    }

    try:
        with (run / "frames.csv").open("w", newline="") as ff, \
             (run / "detections.csv").open("w", newline="") as df:
            frames = csv.writer(ff)
            detections = csv.writer(df)
            frames.writerow([
                "frame", "received_utc", "received_monotonic_ns",
                "source_position_ms", "read_ms", "inference_ms",
                "elapsed_s", "processed_fps", "detections", "device"
            ])
            detections.writerow([
                "frame", "received_utc", "class_id", "class_name",
                "confidence", "track_id", "x1", "y1", "x2", "y2"
            ])

            while True:
                read_start = time.perf_counter()
                ok, frame = cap.read()
                received_ns = time.monotonic_ns()
                received_utc = utc_now()
                read_ms = (time.perf_counter() - read_start) * 1000
                if not ok:
                    status = "read_failed" if isinstance(source, int) else "eof"
                    break

                kwargs = dict(
                    source=frame, device=device, conf=args.conf,
                    imgsz=args.imgsz, verbose=False,
                )
                infer_start = time.perf_counter()
                try:
                    sync(device)
                    if args.track:
                        result = model.track(
                            **kwargs, persist=True, tracker="bytetrack.yaml"
                        )[0]
                    else:
                        result = model.predict(**kwargs)[0]
                    sync(device)
                except (RuntimeError, NotImplementedError) as exc:
                    if device != "mps":
                        raise
                    print(f"MPS failed; restarting model on CPU: {exc}")
                    device = "cpu"
                    # Reload also resets tracking state after fallback.
                    model = YOLO(args.model)
                    kwargs["device"] = device
                    result = (
                        model.track(**kwargs, persist=True,
                                    tracker="bytetrack.yaml")[0]
                        if args.track else model.predict(**kwargs)[0]
                    )
                inference_ms = (time.perf_counter() - infer_start) * 1000

                annotated = result.plot()
                boxes = result.boxes
                if boxes is not None:
                    coordinates = boxes.xyxy.cpu().tolist()
                    classes = boxes.cls.cpu().tolist()
                    scores = boxes.conf.cpu().tolist()
                    ids = (boxes.id.cpu().tolist() if boxes.id is not None
                           else [""] * len(coordinates))
                    for xyxy, cls, score, track_id in zip(
                        coordinates, classes, scores, ids
                    ):
                        detections.writerow([
                            count, received_utc, int(cls),
                            result.names[int(cls)], score, track_id, *xyxy
                        ])

                if args.record:
                    if not writers:
                        h, w = frame.shape[:2]
                        for name in ("raw", "annotated"):
                            writer = cv2.VideoWriter(
                                str(run / f"{name}.mp4"),
                                cv2.VideoWriter_fourcc(*"mp4v"),
                                args.fps, (w, h),
                            )
                            if not writer.isOpened():
                                writer.release()
                                raise RuntimeError(f"Cannot create {name}.mp4")
                            writers.append(writer)
                    writers[0].write(frame)
                    writers[1].write(annotated)

                count += 1
                elapsed = time.perf_counter() - start
                frames.writerow([
                    count - 1, received_utc, received_ns,
                    cap.get(cv2.CAP_PROP_POS_MSEC), read_ms, inference_ms,
                    elapsed, count / elapsed,
                    len(boxes) if boxes is not None else 0, device
                ])
                ff.flush()
                df.flush()

                if not args.no_preview:
                    cv2.imshow("RDCS Vision — q to quit", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        status = "user_quit"
                        break
                if args.seconds > 0 and elapsed >= args.seconds:
                    status = "duration_reached"
                    break
    except KeyboardInterrupt:
        status = "interrupted"
    except Exception:
        status = "error"
        raise
    finally:
        cap.release()
        for writer in writers:
            writer.release()
        cv2.destroyAllWindows()
        elapsed = time.perf_counter() - start
        metadata.update(
            finished_utc=utc_now(), status=status, frames=count,
            elapsed_s=elapsed, processed_fps=count / elapsed,
            final_device=device,
        )
        (run / "metadata.json").write_text(json.dumps(metadata, indent=2))
        print(f"Saved {run}; {count} frames, {count / elapsed:.2f} processed FPS")


if __name__ == "__main__":
    main()