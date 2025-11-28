import torch
import torch.nn as nn

class MisclassificationLoss:
    def __init__(self, mode='untargeted'):
        assert mode in ['untargeted', 'targeted'], "mode must be 'untargeted' or 'targeted'"
        self.CrossEntropy = nn.CrossEntropyLoss()
        self.mode = mode

    def __call__(self, pred, true_labels, target_labels=None):
        if self.mode == 'targeted':
            if target_labels is None:
                raise ValueError("Target labels must be provided for targeted attack.")
            loss = self.CrossEntropy(pred, target_labels)
        else:  # untargeted (use standard CE loss)
            if target_labels is not None:
                raise ValueError("Do not pass target_labels in untargeted mode.")
            loss = self.CrossEntropy(pred, true_labels)
        return loss
    
class LpLoss:
    def __init__(self, p=2):
        self.p = p

    def __call__(self, perturbation, original_phase):
        return torch.norm(perturbation - original_phase, p=self.p)

