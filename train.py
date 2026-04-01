import torch
from torch.utils.data import DataLoader, random_split
from dataset import FallDataset
from model import FallResNet3DKeypoints
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import accuracy_score
from tqdm import tqdm
import sys


def main():
    # ==========================
    # ✅ Ensure CUDA is available
    # ==========================
    if not torch.cuda.is_available():
        print("❌ CUDA not available! Please check your GPU setup.")
        sys.exit(1)

    device = torch.device("cuda")
    print(f"✅ Using device: {torch.cuda.get_device_name(device)}")

    # ==========================
    # 📂 Dataset paths
    # ==========================
    base_dir = "D:\\FYP module1\\fall detection project\\data\\Videos\\new videos"

    dataset = FallDataset(video_dir=base_dir, keypoints_dir=base_dir, num_frames=30)
    print("✅ Total videos found:", len(dataset))

    if len(dataset) == 0:
        print("❌ No videos found in dataset. Please check your directory paths.")
        sys.exit(1)

    # Split dataset
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    # DataLoaders
    train_loader = DataLoader(train_set, batch_size=4, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=4, shuffle=False, num_workers=0, pin_memory=True)

    # ==========================
    # ⚙️ Model, Loss, Optimizer
    # ==========================
    model = FallResNet3DKeypoints(num_classes=2, kp_dim=34, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
    scaler = torch.amp.GradScaler("cuda")


    best_acc = 0.0
    epochs = 5

    # ==========================
    # 🚀 Training Loop
    # ==========================
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False)

        for frames, kp, labels in loop:
            frames, kp, labels = (
                frames.to(device, non_blocking=True),
                kp.to(device, non_blocking=True),
                labels.to(device, non_blocking=True),
            )

            # 🧩 Fix dimension issues dynamically
            if frames.dim() == 6:
                frames = frames.squeeze(1)
            elif frames.dim() == 4:
                frames = frames.unsqueeze(1)

            # Ensure correct order (B, C, T, H, W)
            frames = frames.permute(0, 2, 1, 3, 4).contiguous()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                outputs = model(frames, kp)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        print(f"Epoch [{epoch+1}/{epochs}] Training Loss: {total_loss / len(train_loader):.4f}")

        # ==========================
        # 🔍 Validation
        # ==========================
        model.eval()
        y_true, y_pred = [], []

        with torch.no_grad():
            val_loop = tqdm(val_loader, desc=f"Validating Epoch {epoch+1}", leave=False)
            for frames, kp, labels in val_loop:
                frames, kp, labels = (
                    frames.to(device, non_blocking=True),
                    kp.to(device, non_blocking=True),
                    labels.to(device, non_blocking=True),
                )

                if frames.dim() == 6:
                    frames = frames.squeeze(1)
                elif frames.dim() == 4:
                    frames = frames.unsqueeze(1)

                frames = frames.permute(0, 2, 1, 3, 4).contiguous()

                outputs = model(frames, kp)
                preds = torch.argmax(outputs, dim=1)

                y_true.extend(labels.cpu().numpy())
                y_pred.extend(preds.cpu().numpy())

        acc = accuracy_score(y_true, y_pred)
        print(f"✅ Validation Accuracy: {acc:.4f}")

        # ==========================
        # 💾 Save best model
        # ==========================
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), "best_model.pth")
            print("💾 Best model saved!")

    print(f"\n🏁 Training completed! Best Accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()
