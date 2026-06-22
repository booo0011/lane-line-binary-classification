"""Image transforms for training and validation.

Three pipelines mirror the notebook exactly:
  - Train:  Resize(256) → RandomCrop(224) → ColorJitter(0.2) → ToTensor → Normalize
  - Val:    Resize(224) → ToTensor → Normalize
  - Final Enhanced Train: Resize(256) → RandomCrop(224) → ColorJitter(0.3) →
                           RandomHorizontalFlip(0.5) → ToTensor → Normalize
"""

from torchvision import transforms as T

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_train_transform(img_size=(224, 224)):
    """Baseline training transform.  Resize to 256×256, then random-crop to 224×224."""
    return T.Compose([
        T.ToPILImage(),
        T.Resize((256, 256)),
        T.RandomCrop(img_size),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_val_transform(img_size=(224, 224)):
    """Validation / test transform — no augmentation."""
    return T.Compose([
        T.ToPILImage(),
        T.Resize(img_size),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_enhanced_transform(img_size=(224, 224)):
    """Final Enhanced training transform with stronger augmentations."""
    return T.Compose([
        T.ToPILImage(),
        T.Resize((256, 256)),
        T.RandomCrop(img_size),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
        T.RandomHorizontalFlip(p=0.5),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
