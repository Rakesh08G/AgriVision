"""Image preprocessing and perturbation transforms for training and robustness testing."""

from torchvision import transforms

from ml.config import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE


def get_train_transforms() -> transforms.Compose:
    """Return data-augmented transforms simulating mild field variations."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_eval_transforms() -> transforms.Compose:
    """Return clean deterministic evaluation transforms."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_perturbation_transforms() -> dict[str, transforms.Compose]:
    """Return stress-test transforms to measure generalization under non-ideal capture."""
    base_norm = [transforms.ToTensor(), transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
    return {
        "clean": get_eval_transforms(),
        "low_light": transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ColorJitter(brightness=(0.45, 0.45), contrast=(0.8, 0.8)),
            *base_norm,
        ]),
        "overexposed": transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ColorJitter(brightness=(1.55, 1.55), contrast=(0.85, 0.85)),
            *base_norm,
        ]),
        "gaussian_blur": transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.GaussianBlur(kernel_size=5, sigma=(1.8, 1.8)),
            *base_norm,
        ]),
        "color_shift": transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.35, hue=0.06),
            *base_norm,
        ]),
    }
