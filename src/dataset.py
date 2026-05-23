import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PROJECT  = os.getenv("PROJECT_NAME")
DATA_DIR = Path("data/raw")


def validate_dataset(version: int = 3) -> Path:
    location = DATA_DIR / f"{PROJECT}-{version}"

    if not location.exists():
        raise FileNotFoundError(
            f"Dataset not found at {location}\n"
            f"Please download from Roboflow and place it there manually."
        )

    yaml_path = location / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"data.yaml missing in {location}")

    print(f"Location  : {location}")
    print(f"data.yaml : {yaml_path}\n")

    total = 0
    for split in ["train", "valid", "test"]:
        imgs = list((location / split / "images").glob("*.*")) if (location / split / "images").exists() else []
        lbls = list((location / split / "labels").glob("*.txt")) if (location / split / "labels").exists() else []
        print(f"{split:6s} — {len(imgs):4d} images  {len(lbls):4d} labels")
        total += len(imgs)

    print(f"\nTotal images: {total} ✓")
    return location


if __name__ == "__main__":
    validate_dataset(version=3)