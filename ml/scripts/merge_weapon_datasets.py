from pathlib import Path
import shutil

MERGED_ROOT = Path("ml/data/merged_weapon")

DATASETS = [
    {
        "name": "weapon2",
        "root": Path("ml/data/processed/weapon2"),
        "splits": {"train": "train", "val": "val", "test": "test"},
        "class_map": {0: 0, 1: 1},
    },
    {
        "name": "detect_weapon_1",
        "root": Path("ml/data/raw/Detect-weapon-1"),
        "splits": {"train": "train", "val": "valid", "test": "test"},
        "class_map": {0: 0, 1: 1},
    },
]


def reset_merged_dirs():
    if MERGED_ROOT.exists():
        shutil.rmtree(MERGED_ROOT)

    for split in ["train", "val", "test"]:
        (MERGED_ROOT / split / "images").mkdir(parents=True, exist_ok=True)
        (MERGED_ROOT / split / "labels").mkdir(parents=True, exist_ok=True)


def rewrite_label_file(src_label: Path, dst_label: Path, class_map: dict):
    new_lines = []

    with open(src_label, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue

            old_class = int(parts[0])
            if old_class not in class_map:
                continue

            new_class = class_map[old_class]
            new_line = " ".join([str(new_class)] + parts[1:])
            new_lines.append(new_line)

    if new_lines:
        with open(dst_label, "w") as f:
            f.write("\n".join(new_lines) + "\n")


def copy_split(dataset_cfg, split_name):
    src_split = dataset_cfg["splits"][split_name]
    src_images = dataset_cfg["root"] / src_split / "images"
    src_labels = dataset_cfg["root"] / src_split / "labels"

    dst_images = MERGED_ROOT / split_name / "images"
    dst_labels = MERGED_ROOT / split_name / "labels"

    image_files = list(src_images.glob("*.jpg")) + list(src_images.glob("*.jpeg")) + list(src_images.glob("*.png"))

    copied = 0

    for image_path in image_files:
        label_path = src_labels / f"{image_path.stem}.txt"
        if not label_path.exists():
            continue

        new_stem = f"{dataset_cfg['name']}_{image_path.stem}"
        dst_image_path = dst_images / f"{new_stem}{image_path.suffix}"
        dst_label_path = dst_labels / f"{new_stem}.txt"

        shutil.copy2(image_path, dst_image_path)
        rewrite_label_file(label_path, dst_label_path, dataset_cfg["class_map"])

        if dst_label_path.exists():
            copied += 1

    print(f"{dataset_cfg['name']} {split_name}: copied {copied} samples")


def write_yaml():
    yaml_text = f"""path: {MERGED_ROOT.resolve()}
train: train/images
val: val/images
test: test/images

names:
  0: guns
  1: knife
"""
    with open(MERGED_ROOT / "data.yaml", "w") as f:
        f.write(yaml_text)


def main():
    reset_merged_dirs()

    for dataset_cfg in DATASETS:
        for split in ["train", "val", "test"]:
            copy_split(dataset_cfg, split)

    write_yaml()
    print(f"\nMerged dataset created at: {MERGED_ROOT.resolve()}")


if __name__ == "__main__":
    main()