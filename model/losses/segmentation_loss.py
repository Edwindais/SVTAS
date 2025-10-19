'''
Author: Thyssen Wen
Date: 2022-04-27 20:01:21
LastEditors  : Thyssen Wen
LastEditTime : 2022-07-19 10:30:24
Description: MS-TCN loss model
FilePath     : /ETESVS/model/losses/segmentation_loss.py
'''
import os
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from ..builder import LOSSES

@LOSSES.register()
class SegmentationLoss(nn.Module):
    def __init__(self,
                 num_classes,
                 loss_weight=1.0,
                 sample_rate=1,
                 smooth_weight=0.5,
                 ignore_index=-100,
                 class_weight=None):
        super().__init__()
        self.smooth_weight = smooth_weight
        self.ignore_index = ignore_index
        self.num_classes = num_classes
        self.sample_rate = sample_rate
        self.elps = 1e-10
        self.loss_weight = loss_weight
        if class_weight is not None:
            class_weight = torch.tensor(class_weight, dtype=torch.float32)
            self.ce = nn.CrossEntropyLoss(weight=class_weight, ignore_index=self.ignore_index, reduction='none')
        else:
            self.ce = nn.CrossEntropyLoss(ignore_index=self.ignore_index, reduction='none')
        self.mse = nn.MSELoss(reduction='none')
    
    def forward(self, model_output, input_data):
        # score shape [stage_num N C T]
        # masks shape [N T]
        head_score = model_output
        masks, labels, precise_sliding_num = input_data["masks"], input_data["labels"], input_data['precise_sliding_num']
        
        _, b, _, t = head_score.shape

        if os.getenv('SVTAS_DEBUG_MASK', '0') != '0':
            try:
                masks_float = masks.float() if torch.is_tensor(masks) else torch.as_tensor(masks, dtype=torch.float32)
                mask_sum = float(masks_float.sum().item())
                mask_mean = float((masks_float.mean().item()))
                print(f"[LOSS-MASK] sum={mask_sum:.4f} mean={mask_mean:.6f} shape={tuple(masks_float.shape)}")
            except Exception as exc:
                print(f"[LOSS-MASK] logging failed: {exc}")

        loss = 0.
        for p in head_score:
            seg_cls_loss = self.ce(p.transpose(2, 1).contiguous().view(-1, self.num_classes), labels.view(-1))
            loss += torch.sum(torch.sum(torch.reshape(seg_cls_loss, shape=[b, t]), dim=-1) / (precise_sliding_num + self.elps)) / (torch.sum(labels != -100) + self.elps)
            loss += self.smooth_weight * torch.mean(
                (torch.mean(torch.reshape(torch.clamp(
                    self.mse(F.log_softmax(p[:, :, 1:], dim=1), F.log_softmax(p.detach()[:, :, :-1], dim=1))
                    , min=0, max=16) * masks[:, 1:].unsqueeze(1), [b, -1]), dim=-1) / (precise_sliding_num + self.elps)))
        
        loss_dict={}
        loss_dict["loss"] = loss * self.loss_weight
        return loss_dict