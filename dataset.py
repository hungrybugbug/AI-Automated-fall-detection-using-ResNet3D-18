import os
import cv2
import torch
from torch.utils.data import Dataset
import numpy as np

class FallDataset(Dataset):
    def __init__(self, video_dir, keypoints_dir=None, num_frames=30, transform=None):
        self.video_dir = video_dir
        self.keypoints_dir = keypoints_dir
        self.num_frames = num_frames
        self.transform = transform

        self.video_files = []
        self.labels = []

        self._parse_videos()

    def _parse_videos(self):
        # Expecting subfolders: "Fall" and "No_Fall"
        for label_name in ["Fall", "No_Fall"]:
            folder_path = os.path.join(self.video_dir, label_name, "Raw_Video")
            if not os.path.exists(folder_path):
                continue
            label = 1 if label_name == "Fall" else 0
            for file in os.listdir(folder_path):
                if file.endswith((".mp4", ".avi")):
                    self.video_files.append(os.path.join(folder_path, file))
                    self.labels.append(label)

    def __len__(self):
        return len(self.video_files)

    def __getitem__(self, idx):
        video_path = self.video_files[idx]
        label = self.labels[idx]

        # Load video frames
        frames = self._load_video_frames(video_path)
        frames = frames.unsqueeze(0) if frames.ndim == 4 else frames  # ensure batch-like shape (T,C,H,W)

        # Load keypoints
        keypoints = self._load_keypoints(video_path)

        return frames, keypoints, torch.tensor(label, dtype=torch.long)

    def _load_video_frames(self, video_path):
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        skip = max(total_frames // self.num_frames, 1)

        frames = []
        for i in range(self.num_frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i * skip)
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (112, 112))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame / 255.0)
        cap.release()

        frames = np.array(frames, dtype=np.float32)
        # Pad if fewer frames
        if len(frames) < self.num_frames:
            pad = np.zeros((self.num_frames - len(frames), 112, 112, 3), dtype=np.float32)
            frames = np.concatenate([frames, pad], axis=0)

        frames = torch.tensor(frames).permute(0, 3, 1, 2)  # (T,C,H,W)
        if self.transform:
            frames = self.transform(frames)
        return frames

    def _load_keypoints(self, video_path):
        if self.keypoints_dir is None:
            # Use zero vector if no keypoints
            return torch.zeros(self.num_frames, 34)  # example: 17 keypoints * 2
        video_name = os.path.basename(video_path).replace(".mp4", ".npy")
        kp_file = os.path.join(self.keypoints_dir, video_name)
        if os.path.exists(kp_file):
            kp = np.load(kp_file)
            kp = kp.reshape(self.num_frames, -1)
            kp = torch.tensor(kp, dtype=torch.float32)
            return kp
        else:
            return torch.zeros(self.num_frames, 34)
