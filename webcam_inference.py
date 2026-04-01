import time
import collections
import numpy as np
import cv2
import torch
import threading
import os
from datetime import datetime

from model import FallResNet3DKeypoints


def try_import_mediapipe():
    try:
        import mediapipe as mp
        return mp
    except Exception:
        return None


mp = try_import_mediapipe()


def extract_keypoints_from_landmarks(landmarks, num_kp=34):
    """Convert mediapipe landmarks to a flat (num_kp,) array of x,y pairs (normalized).
    If landmarks is None, return zeros.
    """
    if not landmarks:
        return np.zeros((num_kp,), dtype=np.float32)

    lm = landmarks.landmark
    flat = []
    # take as many landmark x,y pairs as will fit
    count = min(len(lm), num_kp // 2)
    for i in range(count):
        flat.append(lm[i].x)
        flat.append(lm[i].y)

    flat = np.array(flat, dtype=np.float32)
    if flat.size < num_kp:
        pad = np.zeros((num_kp - flat.size,), dtype=np.float32)
        flat = np.concatenate([flat, pad])
    return flat


def preprocess_frames_for_model(frames, target_hw=(112, 112)):
    """Resize and normalize frames to match training preprocessing.
    Input: list of BGR frames (H,W,3). Output: torch tensor (1, C, T, H, W)
    """
    processed = []
    for f in frames:
        f_resized = cv2.resize(f, target_hw)
        f_rgb = cv2.cvtColor(f_resized, cv2.COLOR_BGR2RGB)
        processed.append(f_rgb.astype(np.float32) / 255.0)

    arr = np.array(processed, dtype=np.float32)  # (T, H, W, C)
    tensor = torch.tensor(arr).permute(0, 3, 1, 2)  # (T, C, H, W)
    tensor = tensor.unsqueeze(0).permute(0, 2, 1, 3, 4).contiguous()  # (1, C, T, H, W)
    return tensor


def run_inference_async(model, device, frames_snapshot, kps_snapshot, result_holder, lock):
    """Background inference: preprocess, run model, store result in result_holder dict."""
    try:
        inp = preprocess_frames_for_model(frames_snapshot).to(device)
        kp_t = torch.tensor(np.array(kps_snapshot, dtype=np.float32)).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(inp, kp_t)
            pred = int(torch.argmax(out, dim=1).item())
        with lock:
            result_holder['pred'] = pred
            result_holder['time'] = time.time()
    except Exception as e:
        with lock:
            result_holder['error'] = str(e)


def save_clip(frames, save_dir='detected_clips', prefix='fall', fps=15):
    """Save list of BGR frames to mp4 file in save_dir."""
    os.makedirs(save_dir, exist_ok=True)
    if len(frames) == 0:
        return None
    h, w = frames[0].shape[:2]
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"{prefix}_{timestamp}.mp4"
    path = os.path.join(save_dir, filename)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(path, fourcc, float(fps), (w, h))
    for f in frames:
        try:
            writer.write(f)
        except Exception:
            pass
    writer.release()
    return path


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = FallResNet3DKeypoints(num_classes=2, kp_dim=34, pretrained=False).to(device)
    try:
        ckpt = torch.load("best_model.pth", map_location=device)
        model.load_state_dict(ckpt)
    except Exception as e:
        print("Failed to load model 'best_model.pth':", e)
        return
    model.eval()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        return

    num_frames = 30
    frame_buffer = collections.deque(maxlen=num_frames)
    kp_buffer = collections.deque(maxlen=num_frames)

    # Shared prediction result
    result_holder = {'pred': None, 'time': None}
    result_lock = threading.Lock()
    inference_lock = threading.Lock()  # used as a busy flag via acquire/release

    # MediaPipe Pose setup (tracking mode) to speed up per-frame keypoint extraction
    if mp is not None:
        mp_pose = mp.solutions.pose
        pose = mp_pose.Pose(static_image_mode=False, model_complexity=0,
                            min_detection_confidence=0.4, min_tracking_confidence=0.4)
    else:
        pose = None

    print("Webcam started - press 'q' to quit")
    last_fps_t = time.time()
    frames_count = 0
    fps = 0.0

    bg_thread = None
    # for saving clips
    save_dir = 'detected_clips'
    save_cooldown = 10.0  # seconds between saves
    last_saved_time = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frames_count += 1
            if time.time() - last_fps_t >= 1.0:
                fps = frames_count / (time.time() - last_fps_t)
                frames_count = 0
                last_fps_t = time.time()

            # quick keypoint extraction using tracking-mode Pose (fast)
            if pose is not None:
                rgb_small = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = pose.process(rgb_small)
                kp_arr = extract_keypoints_from_landmarks(res.pose_landmarks, num_kp=34)
            else:
                kp_arr = np.zeros((34,), dtype=np.float32)

            # store for sliding-window inference
            frame_buffer.append(frame.copy())
            kp_buffer.append(kp_arr)

            # If we have enough frames and no inference currently running, start background inference
            if len(frame_buffer) == num_frames:
                if inference_lock.acquire(blocking=False):
                    # snapshot data
                    frames_snapshot = list(frame_buffer)
                    kps_snapshot = list(kp_buffer)
                    # start background inference
                    bg_thread = threading.Thread(target=lambda: (run_inference_async(model, device, frames_snapshot, kps_snapshot, result_holder, result_lock), inference_lock.release()))
                    bg_thread.daemon = True
                    bg_thread.start()

            # display latest prediction (if available)
            with result_lock:
                pred = result_holder.get('pred')
                err = result_holder.get('error')

            if pred is not None:
                label = "FALL DETECTED" if pred == 1 else "Normal"
                color = (0, 0, 255) if pred == 1 else (0, 255, 0)
                cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
                # when fall detected, save the recent buffer as a clip (with cooldown)
                if pred == 1:
                    now = time.time()
                    if now - last_saved_time >= save_cooldown:
                        pre_fall_frames = list(frame_buffer)
                        save_fps = max(5, int(fps)) if fps > 0 else 10

                        # record a few seconds *after* the fall (e.g., 3 seconds = ~45 frames)
                        post_fall_frames = []
                        extra_frames = int(save_fps * 3)  # capture 3 extra seconds
                        for _ in range(extra_frames):
                            ret2, f2 = cap.read()
                            if not ret2:
                                break
                            post_fall_frames.append(f2)
                            cv2.waitKey(int(1000 / save_fps))  # wait to maintain FPS
                        # snapshot to save
                        frames_to_save = pre_fall_frames + post_fall_frames

                        save_thread = threading.Thread(
                            target=save_clip,
                            args=(frames_to_save, save_dir, 'fall', save_fps)
                        )
                        save_thread.daemon = True
                        save_thread.start()
                        last_saved_time = now
            elif err is not None:
                cv2.putText(frame, "Inference error", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

            cv2.putText(frame, f"FPS: {fps:.1f}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow("Fall Detection (webcam)", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        if mp is not None:
            pose.close()


if __name__ == '__main__':
    main()
