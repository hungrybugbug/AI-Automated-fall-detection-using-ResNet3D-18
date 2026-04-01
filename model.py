import torch
import torch.nn as nn
import torchvision.models.video as video_models

class FallResNet3DKeypoints(nn.Module):
    def __init__(self, num_classes=2, kp_dim=34, pretrained=True):
        super(FallResNet3DKeypoints, self).__init__()
        # 3D CNN
        self.cnn3d = video_models.r3d_18(weights='KINETICS400_V1' if pretrained else None)
        self.cnn3d.fc = nn.Identity()  # remove original fc

        # Keypoint MLP
        self.kp_mlp = nn.Sequential(
            nn.Linear(kp_dim * 30, 128),  # flatten all frames
            nn.ReLU(),
            nn.Linear(128, 64)
        )

        # Final classifier
        self.fc = nn.Linear(512 + 64, num_classes)

    def forward(self, x, kp):
        """
        x: (B, C, T, H, W)
        kp: (B, T, kp_dim)
        """
        # 3D CNN features
        cnn_feat = self.cnn3d(x)  # (B, 512)

        # Keypoints features
        kp = kp.flatten(start_dim=1)  # (B, T*kp_dim)
        kp_feat = self.kp_mlp(kp)  # (B, 64)

        # Fuse
        combined = torch.cat([cnn_feat, kp_feat], dim=1)
        out = self.fc(combined)
        return out
