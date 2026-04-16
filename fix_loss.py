import re

with open('M2TR/utils/loss.py', 'r') as f:
    content = f.read()

replacement = """@LOSS_REGISTRY.register()
class ICCLoss(BaseWeightedLoss):
    def __init__(self, loss_cfg):
        super().__init__(loss_weight=loss_cfg.get('LOSS_WEIGHT', 1.0))
        self.ce = CrossEntropyLoss(loss_cfg)

    def _forward(self, outputs, samples, **kwargs):
        # 1. First run basic CrossEntropy so the classifier has gradients
        ce_loss = self.ce._forward(outputs, samples, **kwargs)

        # 2. Extract features to compute Contrastive Loss
        feature = outputs['features']
        label = samples['bin_label'].long().squeeze(-1)
        C = feature.size(1)
        label_bool = label.unsqueeze(1).repeat(1, C).type(torch.BoolTensor).to(feature.device)
        res_label_bool = torch.where(label_bool, False, True)

        pos_feature = torch.masked_select(feature, label_bool).view(-1, C)
        neg_feature = torch.masked_select(feature, res_label_bool).view(-1, C)

        num_p = pos_feature.size(0)
        num_n = neg_feature.size(0)

        # Contrastive loss initialization
        loss_pos = torch.tensor(0.0).to(feature.device)
        loss_neg = torch.tensor(0.0).to(feature.device)

        if num_p > 0:
            pos_center = torch.mean(pos_feature, dim=0, keepdim=True)
            dis_pos = F.cosine_similarity(pos_feature, pos_center.repeat(num_p, 1), eps=1e-6)
            loss_pos = 1.0 - dis_pos.mean() # Maximize similarity -> Minimze (1-sim)
        else:
            pos_center = None

        if num_n > 0 and pos_center is not None:
            dis_neg = F.cosine_similarity(neg_feature, pos_center.repeat(num_n, 1), eps=1e-6)
            loss_neg = torch.mean(torch.clamp(dis_neg + 0.1, min=0.0)) # Push neg away from pos_center

        icc_loss = loss_pos + loss_neg

        # Mix the losses
        return ce_loss.mean() + 0.1 * icc_loss
"""

new_content = re.sub(r'@LOSS_REGISTRY\.register\(\)\nclass ICCLoss\(BaseWeightedLoss\):.*?return loss', replacement, content, flags=re.DOTALL)

with open('M2TR/utils/loss.py', 'w') as f:
    f.write(new_content)
