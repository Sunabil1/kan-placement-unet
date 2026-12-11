import os
import cv2
import numpy as np
import torch
import albumentations as A


class Dataset(torch.utils.data.Dataset):
    def __init__(self, img_ids, img_dir, mask_dir, img_ext, mask_ext, num_classes,
                 transform=None, augment=False):
        self.img_ids = img_ids
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_ext = img_ext
        self.mask_ext = mask_ext
        self.num_classes = int(num_classes)

        # Detect mask layout and suffix
        sample_id = img_ids[0] if len(img_ids) > 0 else None
        self.subfolder_mode = False
        self.mask_suffix = ''
        self.split_subdir = None

        if sample_id is not None:
            for sub in ('train', 'val', 'test'):
                img_p = os.path.join(self.img_dir, sub, sample_id + self.img_ext)
                msk_p = os.path.join(self.mask_dir, sub, sample_id + self.mask_ext)
                if os.path.exists(img_p) and os.path.exists(msk_p):
                    self.split_subdir = sub
                    break

        if sample_id is not None:
            direct = os.path.join(self.mask_dir, sample_id + self.mask_ext)
            if os.path.exists(direct):
                self.mask_suffix = ''
            else:
                direct_mask = os.path.join(self.mask_dir, sample_id + '_mask' + self.mask_ext)
                if os.path.exists(direct_mask):
                    self.mask_suffix = '_mask'
                else:
                    sub = os.path.join(self.mask_dir, '0', sample_id + self.mask_ext)
                    if os.path.exists(sub):
                        self.subfolder_mode = True
                        self.mask_suffix = ''
                    else:
                        sub_mask = os.path.join(self.mask_dir, '0', sample_id + '_mask' + self.mask_ext)
                        if os.path.exists(sub_mask):
                            self.subfolder_mode = True
                            self.mask_suffix = '_mask'

        # Augmentation pipeline (no ToTensorV2 – we'll convert manually)
        if augment and transform is None:
            self.transform = self._default_augmentation()
        else:
            self.transform = transform
        if self.transform is None:
            self.transform = self._base_transform()

    def _default_augmentation(self):
        return A.Compose([
            A.Resize(512, 512),
            A.RandomRotate90(p=0.5),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.ElasticTransform(alpha=1, sigma=50, p=0.3),
            A.GridDistortion(p=0.2),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, p=0.3),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    def _base_transform(self):
        return A.Compose([
            A.Resize(512, 512),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]

        # Load image (BGR -> RGB)
        img_dir_use = os.path.join(self.img_dir, self.split_subdir) if self.split_subdir else self.img_dir
        img_path = os.path.join(img_dir_use, img_id + self.img_ext)
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   # shape (H, W, 3)

        # Load mask (grayscale)
        if self.subfolder_mode:
            mask = None
            for c in range(self.num_classes):
                mpath = os.path.join(self.mask_dir, str(c), img_id + self.mask_suffix + self.mask_ext)
                if os.path.exists(mpath):
                    m = cv2.imread(mpath, cv2.IMREAD_GRAYSCALE)
                    if m is not None:
                        if mask is None:
                            mask = m
                        else:
                            mask = np.stack([mask, m], axis=-1)
            if mask is None:
                raise FileNotFoundError(f"Mask not found for {img_id} in subfolders")
        else:
            mdir = os.path.join(self.mask_dir, self.split_subdir) if self.split_subdir else self.mask_dir
            mpath = os.path.join(mdir, img_id + self.mask_suffix + self.mask_ext)
            if not os.path.exists(mpath):
                alt_suffix = '_mask' if self.mask_suffix == '' else ''
                mpath_alt = os.path.join(mdir, img_id + alt_suffix + self.mask_ext)
                if os.path.exists(mpath_alt):
                    mpath = mpath_alt
                else:
                    raise FileNotFoundError(f"Mask not found: {mpath} or {mpath_alt}")
            mask = cv2.imread(mpath, cv2.IMREAD_GRAYSCALE)   # shape (H, W)
            if mask is None:
                raise FileNotFoundError(f"Mask not found: {mpath}")

        # Apply transforms (albumentations, returns numpy arrays)
        augmented = self.transform(image=img, mask=mask)
        img = augmented['image']   # HWC float32, normalised
        mask = augmented['mask']   # HW or HWC (if multi-class)

        # Convert to torch tensors with correct layout
        # Image: HWC -> CHW
        img = torch.from_numpy(img).permute(2, 0, 1).float()   # (3, H, W)

        # Mask: ensure (1, H, W) for binary
        if mask.ndim == 2:
            mask = torch.from_numpy(mask).float().unsqueeze(0)   # (1, H, W)
        else:
            # multi-class: HWC -> CHW
            mask = torch.from_numpy(mask).permute(2, 0, 1).float()

        # Binarise (binary threshold)
        mask = (mask > 0.5).float()

        return img, mask, {'img_id': img_id}


def get_dataloaders(dataset_name='busi', batch_size=4, num_workers=0,
                    data_dir='Dataset', augment_train=True):
    from torch.utils.data import DataLoader

    base_dir = os.path.join(data_dir, dataset_name)

    train_img_dir = os.path.join(base_dir, 'images', 'train')
    train_mask_dir = os.path.join(base_dir, 'masks', 'train')
    val_img_dir = os.path.join(base_dir, 'images', 'val')
    val_mask_dir = os.path.join(base_dir, 'masks', 'val')

    train_img_dir_used = train_mask_dir_used = val_img_dir_used = val_mask_dir_used = None
    train_ids = val_ids = test_ids = []

    if os.path.exists(train_img_dir) and os.path.exists(val_img_dir):
        train_ids = [f.split('.')[0] for f in os.listdir(train_img_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
        val_ids = [f.split('.')[0] for f in os.listdir(val_img_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]

        test_img_dir = os.path.join(base_dir, 'images', 'test')
        if os.path.exists(test_img_dir):
            test_ids = [f.split('.')[0] for f in os.listdir(test_img_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
            test_img_dir_used = test_img_dir
            test_mask_dir_used = os.path.join(base_dir, 'masks', 'test')
        else:
            test_ids = val_ids
            test_img_dir_used = val_img_dir
            test_mask_dir_used = val_mask_dir

        train_img_dir_used = train_img_dir
        train_mask_dir_used = train_mask_dir
        val_img_dir_used = val_img_dir
        val_mask_dir_used = val_mask_dir
    else:
        all_img_dir = os.path.join(base_dir, 'images')
        all_mask_dir = os.path.join(base_dir, 'masks')
        if not os.path.exists(all_img_dir):
            raise FileNotFoundError(f"Dataset directory {all_img_dir} not found.")
        all_ids = [f.split('.')[0] for f in os.listdir(all_img_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
        if not all_ids:
            raise FileNotFoundError(f"No images found in {all_img_dir}")
        split = int(0.8 * len(all_ids))
        train_ids = all_ids[:split]
        val_ids = all_ids[split:]
        test_ids = val_ids
        train_img_dir_used = all_img_dir
        train_mask_dir_used = all_mask_dir
        val_img_dir_used = all_img_dir
        val_mask_dir_used = all_mask_dir
        test_img_dir_used = all_img_dir
        test_mask_dir_used = all_mask_dir

    # Determine image extension
    ext = '.png'
    if train_ids:
        sample_path = os.path.join(train_img_dir_used, train_ids[0] + ext)
        if not os.path.exists(sample_path):
            ext = '.jpg'
            if not os.path.exists(os.path.join(train_img_dir_used, train_ids[0] + ext)):
                ext = '.jpeg'

    train_dataset = Dataset(
        img_ids=train_ids,
        img_dir=train_img_dir_used,
        mask_dir=train_mask_dir_used,
        img_ext=ext,
        mask_ext='.png',
        num_classes=1,
        augment=augment_train
    )

    val_dataset = Dataset(
        img_ids=val_ids,
        img_dir=val_img_dir_used,
        mask_dir=val_mask_dir_used,
        img_ext=ext,
        mask_ext='.png',
        num_classes=1,
        augment=False
    )

    test_dataset = Dataset(
        img_ids=test_ids,
        img_dir=test_img_dir_used,
        mask_dir=test_mask_dir_used,
        img_ext=ext,
        mask_ext='.png',
        num_classes=1,
        augment=False
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    try:
        train_loader, val_loader, test_loader = get_dataloaders('busi', batch_size=2, augment_train=True)
        for images, masks, meta in train_loader:
            print(images.shape, masks.shape)
            break
        print("Dataset test passed.")
    except Exception as e:
        print(f"Error: {e}")