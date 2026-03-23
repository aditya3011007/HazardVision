from pathlib import Path
import random
import shutil


RANDOM_SEED = 42
VAL_RATIO = 0.15

RAW_ROOT = Path("ml/data/raw/weapon2_rf")
OUT_ROOT = Path("ml/data/processed/weapon2")

TRAIN_IMAGES = RAW_ROOT / "train" / "images"
TRAIN_LABELS = RAW_ROOT / "train" / "labels"

TEST_IMAGES = RAW_ROOT / "test" / "images"
TEST_LABELS = RAW_ROOT / "test" / "labels"


def reset_output():
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)

    for split in ["train", "val", "test"]:
        (OUT_ROOT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT_ROOT / split / "labels").mkdir(parents=True, exist_ok=True)


def get_image_files(images_dir: Path):
    valid_exts = {".jpg", ".jpeg", ".png"}
    return sorted([p for p in images_dir.iterdir() if p.suffix.lower() in valid_exts])


def copy_pair(image_path: Path, out_images_dir: Path, out_labels_dir: Path):
    label_path = TRAIN_LABELS / f"{image_path.stem}.txt"
    if not label_path.exists():
        print(f"Skipping {image_path.name} because label is missing")
        return

    shutil.copy2(image_path, out_images_dir / image_path.name)
    shutil.copy2(label_path, out_labels_dir / label_path.name)


def copy_test_pair(image_path: Path, out_images_dir: Path, out_labels_dir: Path):
    label_path = TEST_LABELS / f"{image_path.stem}.txt"
    if not label_path.exists():
        print(f"Skipping {image_path.name} because test label is missing")
        return

    shutil.copy2(image_path, out_images_dir / image_path.name)
    shutil.copy2(label_path, out_labels_dir / label_path.name)


def main():
    random.seed(RANDOM_SEED)
    reset_output()

    train_images = get_image_files(TRAIN_IMAGES)
    random.shuffle(train_images)

    val_count = int(len(train_images) * VAL_RATIO)
    val_images = train_images[:val_count]
    new_train_images = train_images[val_count:]

    print(f"Original train images: {len(train_images)}")
    print(f"New train images: {len(new_train_images)}")
    print(f"Validation images: {len(val_images)}")

    for image_path in new_train_images:
        copy_pair(
            image_path,
            OUT_ROOT / "train" / "images",
            OUT_ROOT / "train" / "labels"
        )

    for image_path in val_images:
        copy_pair(
            image_path,
            OUT_ROOT / "val" / "images",
            OUT_ROOT / "val" / "labels"
        )

    test_images = get_image_files(TEST_IMAGES)
    print(f"Test images: {len(test_images)}")

    for image_path in test_images:
        copy_test_pair(
            image_path,
            OUT_ROOT / "test" / "images",
            OUT_ROOT / "test" / "labels"
        )

    yaml_content = f"""path: {OUT_ROOT.resolve()}
train: train/images
val: val/images
test: test/images

names:
  0: guns
  1: knife
"""

    with open(OUT_ROOT / "data.yaml", "w", encoding="utf-8") as f:
        f.write(yaml_content)

    print(f"\nPrepared dataset at: {OUT_ROOT.resolve()}")
    print(f"Created YAML at: {(OUT_ROOT / 'data.yaml').resolve()}")


if __name__ == "__main__":
    main()