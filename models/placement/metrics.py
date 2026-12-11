import numpy as np
import torch
import torch.nn.functional as F

from medpy.metric.binary import jc, dc, hd, hd95, recall, specificity, precision

#original
def iou_score(output, target):
    smooth = 1e-5

    if torch.is_tensor(output):
        output = torch.sigmoid(output).data.cpu().numpy()
    if torch.is_tensor(target):
        target = target.data.cpu().numpy()
    output_ = output > 0.5
    target_ = target > 0.5
    intersection = (output_ & target_).sum()
    union = (output_ | target_).sum()
    iou = (intersection + smooth) / (union + smooth)
    dice = (2* iou) / (iou+1)

    try:
        hd95_ = hd95(output_, target_)
    except:
        hd95_ = 0
    
    return iou, dice, hd95_


def dice_coef(output, target):
    smooth = 1e-5

    output = torch.sigmoid(output).view(-1).data.cpu().numpy()
    target = target.view(-1).data.cpu().numpy()
    intersection = (output * target).sum()

    return (2. * intersection + smooth) / \
        (output.sum() + target.sum() + smooth)

def indicators(output, target):
    if torch.is_tensor(output):
        output = torch.sigmoid(output).data.cpu().numpy()
    if torch.is_tensor(target):
        target = target.data.cpu().numpy()
    output_ = output > 0.5
    target_ = target > 0.5

    iou_ = jc(output_, target_)
    dice_ = dc(output_, target_)
    hd_ = hd(output_, target_)
    hd95_ = hd95(output_, target_)
    recall_ = recall(output_, target_)
    specificity_ = specificity(output_, target_)
    precision_ = precision(output_, target_)

    return iou_, dice_, hd_, hd95_, recall_, specificity_, precision_

# Modified IoU score for multi-class segmentation
# def iou_score(output, target, num_classes=5):
#     smooth = 1e-5

#     # Apply softmax to get probabilities for each class
#     output = F.softmax(output, dim=1)  # Shape: [batch_size, num_classes, height, width]

#     # Move target to the same device as output
#     target = target.to(output.device)  # Ensure target is on the same device as output

#     # One-hot encode the target to make it compatible with the output
#     target_one_hot = torch.eye(num_classes, device=output.device)[target]  # Shape: [batch_size, height, width, num_classes]
#     target_one_hot = target_one_hot.permute(0, 3, 1, 2)  # Shape: [batch_size, num_classes, height, width]

#     # Compute intersection and union per class
#     intersection = (output * target_one_hot).sum(dim=(2, 3))  # Sum over spatial dimensions
#     union = output.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))  # Sum over spatial dimensions

#     # Calculate IoU per class
#     iou = (intersection + smooth) / (union + smooth)

#     # Calculate mean IoU across all classes
#     mean_iou = iou.mean()

#     # Calculate Dice score
#     dice = (2. * intersection + smooth) / (output.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3)) + smooth)

#     # Calculate mean Dice score across all classes
#     mean_dice = dice.mean()

#     return mean_iou, mean_dice, iou, dice


# # Modified Dice coefficient calculation for multi-class segmentation
# def dice_coef(output, target, num_classes=5):
#     smooth = 1e-5

#     # Apply softmax to get probabilities for each class
#     output = F.softmax(output, dim=1)  # Shape: [batch_size, num_classes, height, width]

#     # Move target to the same device as output
#     target = target.to(output.device)  # Ensure target is on the same device as output

#     # One-hot encode the target to make it compatible with the output
#     target_one_hot = torch.eye(num_classes, device=output.device)[target]  # Shape: [batch_size, height, width, num_classes]
#     target_one_hot = target_one_hot.permute(0, 3, 1, 2)  # Shape: [batch_size, num_classes, height, width]

#     # Compute intersection and Dice per class
#     intersection = (output * target_one_hot).sum(dim=(2, 3))  # Sum over spatial dimensions
#     dice = (2. * intersection + smooth) / (output.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3)) + smooth)

#     # Calculate mean Dice score across all classes
#     mean_dice = dice.mean()

#     return mean_dice


# # Modified indicators function for multi-class segmentation
# def indicators(output, target, num_classes=5):
#     # Move target to the same device as output
#     target = target.to(output.device)  # Ensure target is on the same device as output

#     # Apply softmax to the output to get probabilities
#     output = F.softmax(output, dim=1)  # Shape: [batch_size, num_classes, height, width]

#     # One-hot encode the target to make it compatible with the output
#     target_one_hot = torch.eye(num_classes, device=output.device)[target]  # Shape: [batch_size, height, width, num_classes]
#     target_one_hot = target_one_hot.permute(0, 3, 1, 2)  # Shape: [batch_size, num_classes, height, width]

#     # Compute IoU and Dice for each class
#     iou, dice, iou_per_class, dice_per_class = iou_score(output, target, num_classes)

#     # Optionally compute other metrics (e.g., HD95, recall, specificity, precision) for each class here

#     return iou_per_class, dice_per_class, iou, dice

# EPS = 1e-6

# def iou_score(output, target):
#     """
#     Mean IoU over nuclei classes ONLY (channels 1..C-1).
#     - output: logits tensor of shape (B, C, H, W)
#     - target: class indices tensor of shape (B, H, W) in {0,1,2,...,C-1}
#     Returns:
#       float: mean IoU across nuclei channels (averaged over classes present)
#     Notes:
#       - Background (channel 0) is ignored.
#     """
#     # Apply argmax to get predictions from logits (for multi-class classification)
#     _, pred = torch.max(output, dim=1)  # (B, H, W) of predicted class indices

#     # Convert tensors to numpy arrays for computation
#     pred_np = pred.detach().cpu().numpy()  # (B, H, W), predicted class indices
#     tgt_np = target.detach().cpu().numpy()  # (B, H, W), true class indices

#     # Ignore background (class 0)
#     B, H, W = pred_np.shape
#     classes = range(1, output.shape[1])  # skip background class (0)

#     per_class_ious = []
#     for c in classes:
#         p = pred_np == c  # predicted class is 'c'
#         t = tgt_np == c  # true class is 'c'
#         inter = np.logical_and(p, t).sum()  # intersection
#         union = np.logical_or(p, t).sum()  # union
#         if union > 0:
#             per_class_ious.append((inter + EPS) / (union + EPS))

#     if len(per_class_ious) == 0:
#         return 0.0

#     return float(np.mean(per_class_ious))  # return the average IoU across classes
