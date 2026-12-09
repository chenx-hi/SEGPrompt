import torch
import torch.nn.functional as F


class GT_MI_NCE(torch.nn.Module):
    def __init__(self, temperature, layer_weight):
        super(GT_MI_NCE, self).__init__()

        self.temperature = temperature
        self.layer_weight = layer_weight

    def cosine_sim(self, z1: torch.Tensor, z2: torch.Tensor, hidden_norm: bool = True):
        if hidden_norm:
            z1 = F.normalize(z1)
            z2 = F.normalize(z2)
        f = lambda x: torch.exp(x / self.temperature)
        return f(torch.mm(z1, z2.t()))

    def get_pos(self, sim, index):
        pos_mi = torch.gather(sim, 1, index).sum(dim=1)
        return pos_mi

    def forward(self, tree_embed, tree_index):
        gt_loss = torch.tensor(0.0, dtype=torch.float32).to(tree_embed[0].device)
        for i in range(1, len(tree_embed)):
            cosine_sim = self.cosine_sim(tree_embed[0], tree_embed[i])
            pos_sim = self.get_pos(cosine_sim, tree_index[i-1])
            neg_sim = torch.sum(cosine_sim, dim=1)
            gt_loss += self.layer_weight[i] * -torch.log(pos_sim / (neg_sim + 1e-10)).mean()
        return gt_loss
