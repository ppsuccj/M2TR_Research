import torch
import torch.nn.functional as F

def orig_loss(feature, label):
    C = feature.size(1)
    label = label.unsqueeze(1).repeat(1, C).type(torch.BoolTensor).cuda()
    res_label = torch.where(label == 1, 0, 1).type(torch.BoolTensor).cuda()

    pos_feature = torch.masked_select(feature, label).view(-1, C)
    neg_feature = torch.masked_select(feature, res_label).view(-1, C)
    
    if pos_feature.size(0) == 0 or neg_feature.size(0) == 0:
        return torch.tensor(0.0, requires_grad=True).cuda()

    pos_center = torch.mean(pos_feature, dim=0, keepdim=True)

    pos_center1 = pos_center.repeat(pos_feature.size(0), 1)
    pos_center2 = pos_center.repeat(neg_feature.size(0), 1)
    dis_pos = F.cosine_similarity(pos_feature, pos_center1, eps=1e-6).mean()
    dis_neg = F.cosine_similarity(neg_feature, pos_center2, eps=1e-6).mean()

    # The original loss returned dis_pos - dis_neg
    loss = dis_pos - dis_neg
    return loss
