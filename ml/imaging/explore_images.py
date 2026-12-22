import os
import random
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("docs/figures", exist_ok=True)
EXT = (".jpg", ".jpeg", ".png")


def count_images(root):
    for split in sorted(os.listdir(root)):
        split_path = os.path.join(root, split)
        if not os.path.isdir(split_path) or split.startswith("__"):
            continue
        for cls in sorted(os.listdir(split_path)):
            cls_path = os.path.join(split_path, cls)
            if os.path.isdir(cls_path):
                n = len([f for f in os.listdir(cls_path) if f.lower().endswith(EXT)])
                print(f"  {split:10s} {cls:15s} {n}")


def sample_grid(root, split, filename, title):
    split_path = os.path.join(root, split)
    classes = sorted(c for c in os.listdir(split_path)
                     if os.path.isdir(os.path.join(split_path, c)))
    fig, axes = plt.subplots(len(classes), 3, figsize=(9, 3 * len(classes)))
    random.seed(1)
    for r, cls in enumerate(classes):
        files = [f for f in os.listdir(os.path.join(split_path, cls)) if f.lower().endswith(EXT)]
        for c, f in enumerate(random.sample(files, 3)):
            img = Image.open(os.path.join(split_path, cls, f))
            axes[r][c].imshow(img, cmap="gray")
            axes[r][c].set_title(f"{cls} {img.size}", fontsize=8)
            axes[r][c].axis("off")
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(f"docs/figures/{filename}", dpi=120)
    plt.close()


chest = "ml/data/raw/chest_xray/chest_xray"
brain = "ml/data/raw/brain_mri"

print("Chest X-ray image counts:")
count_images(chest)
print()
print("Brain MRI image counts:")
count_images(brain)

sample_grid(chest, "train", "chest_xray_samples.png", "Chest X-ray samples")
sample_grid(brain, "Training", "brain_mri_samples.png", "Brain MRI samples")
print()
print("Sample images saved in docs/figures")