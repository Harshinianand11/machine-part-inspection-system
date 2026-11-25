import random
import shutil
from pathlib import Path


# =====================================================
# CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_DIR = (
    PROJECT_ROOT
    / "data"
    / "extracted"
    / "frames"
    / "inspection_v2"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "extracted" / "split_dataset"

SPLIT_RATIOS = {
    "training_frames": 0.70,
    "validation_frames": 0.15,
    "test_frames": 0.15,
}

# Number of consecutive frames per temporal group
GROUP_SIZE = 6

RANDOM_SEED = 42

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# =====================================================


def get_images(directory: Path):

    images = [
        file
        for file in directory.iterdir()
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    ]

    # Filenames contain sequential frame numbers,
    # so lexicographical sorting maintains chronological order.
    images.sort(key=lambda file: file.name)

    return images


def create_temporal_groups(images, group_size):

    """
    Group consecutive frames together.

    Example:
        Frames 0-5   -> Group 1
        Frames 6-11  -> Group 2
        Frames 12-17 -> Group 3

    This reduces leakage from near-identical frames.
    """

    groups = []

    for i in range(0, len(images), group_size):

        group = images[i:i + group_size]

        groups.append(group)

    return groups


def allocate_groups(groups, ratios, seed):

    """
    Randomize temporal groups and allocate them
    approximately according to split ratios.
    """

    rng = random.Random(seed)

    shuffled_groups = groups.copy()

    rng.shuffle(shuffled_groups)

    split_names = list(ratios.keys())

    split_groups = {
        name: []
        for name in split_names
    }

    split_counts = {
        name: 0
        for name in split_names
    }

    total_images = sum(len(group) for group in groups)

    targets = {
        name: total_images * ratio
        for name, ratio in ratios.items()
    }

    # Allocate larger groups first.
    # Randomized order breaks ties.
    shuffled_groups.sort(
        key=lambda group: len(group),
        reverse=True
    )

    for group in shuffled_groups:

        group_size = len(group)

        # Choose split with the largest normalized deficit.
        best_split = max(
            split_names,
            key=lambda name: (
                targets[name] - split_counts[name]
            ) / targets[name]
        )

        split_groups[best_split].append(group)

        split_counts[best_split] += group_size

    return split_groups, split_counts


def copy_split(groups, split_name):

    destination = OUTPUT_DIR / split_name / "qc"

    destination.mkdir(
        parents=True,
        exist_ok=True
    )

    copied_count = 0

    for group in groups:

        for image in group:

            destination_path = destination / image.name

            shutil.copy2(
                image,
                destination_path
            )

            copied_count += 1

    return destination, copied_count


def main():

    print("\n========== DATASET SPLITTER ==========\n")

    # -------------------------------------------------
    # 1. Validate source directory
    # -------------------------------------------------

    if not SOURCE_DIR.exists():

        print(f"ERROR: Source directory not found:\n{SOURCE_DIR}")

        return

    images = get_images(SOURCE_DIR)

    if not images:

        print("ERROR: No images found.")

        return

    print(f"Total images found: {len(images)}")

    # -------------------------------------------------
    # 2. Validate output directories
    # -------------------------------------------------

    for split_name in SPLIT_RATIOS:

        destination = OUTPUT_DIR / split_name / "qc"

        if destination.exists() and any(destination.iterdir()):

            print("\nERROR: Destination directory is not empty.")
            print(f"Directory: {destination}")
            print("Move or delete existing images before proceeding.")

            return

    # -------------------------------------------------
    # 3. Create temporal groups
    # -------------------------------------------------

    groups = create_temporal_groups(
        images,
        GROUP_SIZE
    )

    print(f"Temporal groups created: {len(groups)}")
    print(f"Frames per group: {GROUP_SIZE}")

    # -------------------------------------------------
    # 4. Allocate groups
    # -------------------------------------------------

    split_groups, split_counts = allocate_groups(
        groups,
        SPLIT_RATIOS,
        RANDOM_SEED
    )

    # -------------------------------------------------
    # 5. Copy images into split directories
    # -------------------------------------------------

    print("\nCopying images...\n")

    for split_name, assigned_groups in split_groups.items():

        destination, copied_count = copy_split(
            assigned_groups,
            split_name
        )

        print(f"{split_name}: {copied_count} images")
        print(f"Location: {destination}\n")

    # -------------------------------------------------
    # 6. Summary
    # -------------------------------------------------

    print("========== SPLIT SUMMARY ==========\n")

    total_copied = 0

    for split_name, ratio in SPLIT_RATIOS.items():

        count = split_counts[split_name]

        percentage = (
            count / len(images)
        ) * 100

        total_copied += count

        print(
            f"{split_name:<20}: "
            f"{count:>4} images "
            f"({percentage:.2f}%)"
        )

    print("----------------------------------")
    print(f"Total copied: {total_copied}")
    print(f"Original images: {len(images)}")
    print(f"Random seed: {RANDOM_SEED}")
    print("\nDataset splitting completed successfully!")


if __name__ == "__main__":
    main()