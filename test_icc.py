import torch
import torch.nn.functional as F

def fix_iccloss(feature, label):
    C = feature.size(1)
    label = label.unsqueeze(1).repeat(1, C).type(torch.BoolTensor).cuda()
    res_label = torch.where(label == 1, 0, 1).type(torch.BoolTensor).cuda()

    pos_feature = torch.masked_select(feature, label).view(-1, C)
    neg_feature = torch.masked_select(feature, res_label).view(-1, C)

    num_p = pos_feature.size(0)
    num_n = neg_feature.size(0)

    loss_pos = torch.tensor(0.0).cuda()
    loss_neg = torch.tensor(0.0).cuda()

    if num_p > 0:
        pos_center = torch.mean(pos_feature, dim=0, keepdim=True)
        pos_center1 = pos_center.repeat(num_p, 1)
        dis_pos = F.cosine_similarity(pos_feature, pos_center1, eps=1e-6)
        loss_pos = 1.0 - torch.mean(dis_pos)
    else:
        pos_center = None

    if num_n > 0 and pos_center is not None:
        pos_center2 = pos_center.repeat(num_n, 1)
        dis_neg = F.cosine_similarity(neg_feature, pos_center2, eps=1e-6)
        # we want to pull neg_feature away from pos_center, so maximize 1 - sim
        loss_neg = torch.mean(torch.clamp(dis_neg + 0.1, min=0.0))

    return loss_pos + loss_neg

feat = torch.randn(8, 1024).cuda()
lab = torch.ones(8).cuda()
print(fix_iccloss(feat, lab))
