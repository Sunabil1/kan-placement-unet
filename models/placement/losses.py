import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from LovaszSoftmax.pytorch.lovasz_losses import lovasz_hinge
except ImportError:
    pass

__all__ = ['BCEDiceLoss', 'LovaszHingeLoss', 'CrossEntropyLossWithDice']


# original
class BCEDiceLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input, target):
        bce = F.binary_cross_entropy_with_logits(input, target)
        smooth = 1e-5
        input = torch.sigmoid(input)
        num = target.size(0)
        input = input.view(num, -1)
        target = target.view(num, -1)
        intersection = (input * target)
        dice = (2. * intersection.sum(1) + smooth) / (input.sum(1) + target.sum(1) + smooth)
        dice = 1 - dice.sum() / num
        return 0.5 * bce + dice


# class CrossEntropyLossWithDice(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.ce_loss = nn.CrossEntropyLoss()  # For multi-class segmentation

#     def forward(self, input, target):
#         # Squeeze the target to remove the extra channel dimension
#         target = target.squeeze(1)  # Converts target shape from [batch_size, 1, height, width] to [batch_size, height, width]

#         # CrossEntropyLoss expects input of shape [batch_size, num_classes, height, width]
#         # and target of shape [batch_size, height, width] containing class indices (0-4).
#         ce = self.ce_loss(input, target)  # Apply CrossEntropyLoss

#         # Apply softmax to the input tensor (to get probabilities)
#         input = F.softmax(input, dim=1)  # Apply softmax along the class dimension

#         # Reshape input and target to calculate the Dice coefficient
#         num_classes = input.size(1)
#         input = input.view(input.size(0), num_classes, -1)  # Reshape to [batch_size, num_classes, height * width]
#         target = target.view(target.size(0), -1)  # Reshape to [batch_size, height * width]

#         # Compute Dice coefficient for each class
#         intersection = (input * target.unsqueeze(1).float()).sum(2)  # Intersection along the flattened dimensions

#         # DEBUGGING: Check the intersection shape
#         # print(f"Intersection shape: {intersection.shape}")  # Should be [batch_size, num_classes]

#         # Fixing the sum operation for target
#         target_sum = target.float().sum(1)  # Sum across the pixels
#         target_sum = target_sum.unsqueeze(1)  # Add class dimension to match [batch_size, 1]

#         # Repeat the sum for each class (to match the input's class dimension)
#         target_sum = target_sum.expand(-1, num_classes)  # This makes target_sum shape [batch_size, num_classes]

#         dice = (2. * intersection + 1e-5) / (input.sum(2) + target_sum + 1e-5)

#         dice = 1 - dice.mean()  # Mean Dice loss across all classes

#         return ce + dice  # Combine CrossEntropyLoss and Dice loss

# class BCEDiceLoss(nn.Module):
#     """
#     Multi-channel BCE+Dice.
#     Expects:
#       - logits: (B, C, H, W)
#       - target: (B, C, H, W) one-hot in {0,1}
#     You can ignore background by passing ignore_channels=[0].
#     Optionally pass class_weights (length = #kept channels) to balance classes.
#     """
#     def __init__(self, ignore_channels=None, class_weights=None, smooth=1e-5, eps=1e-7):
#         super().__init__()
#         self.ignore_channels = set(ignore_channels or [])
#         self.class_weights = None
#         if class_weights is not None:
#             self.class_weights = torch.tensor(class_weights, dtype=torch.float32)
#         self.smooth = smooth
#         self.eps = eps

#     def forward(self, logits, target):
#         # select channels to include
#         C = logits.shape[1]
#         include = [c for c in range(C) if c not in self.ignore_channels]
#         logits = logits[:, include, ...]
#         target = target[:, include, ...].detach()  # target is one-hot

#         # optional per-class weights broadcast to (1,C,1,1)
#         weight = None
#         if self.class_weights is not None:
#             cw = self.class_weights.to(logits.device)
#             if cw.numel() != len(include):
#                 raise ValueError("class_weights length must match #included channels")
#             weight = cw.view(1, -1, 1, 1)

#         # BCE with logits (multi-label per channel)
#         bce = F.binary_cross_entropy_with_logits(logits, target, weight=weight)

#         # Dice (per-channel)
#         probs = torch.sigmoid(logits)
#         dims = (0, 2, 3)  # sum over batch and spatial; keep channel axis
#         intersection = (probs * target).sum(dims)
#         denom = probs.sum(dims) + target.sum(dims)
#         dice_per_c = (2.0 * intersection + self.smooth) / (denom + self.smooth + self.eps)
#         dice_loss = 1.0 - dice_per_c.mean()

#         return 0.5 * bce + dice_loss

class LovaszHingeLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input, target):
        input = input.squeeze(1)
        target = target.squeeze(1)
        loss = lovasz_hinge(input, target, per_image=True)

        return loss
