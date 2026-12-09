import torch
import torch.nn.functional as F
import numpy as np
from sklearn.decomposition import PCA
import copy

from modules.gt_mi import GT_MI_NCE


class Encoder(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super(Encoder, self).__init__()

        self.mlp = torch.nn.Linear(in_channels, hidden_channels)
        self.ln = torch.nn.LayerNorm(hidden_channels)
        self.bn = torch.nn.BatchNorm1d(hidden_channels)

    def forward(self, x):
        x = self.mlp(x)
        return self.ln(x)


class TextPrompt(torch.nn.Module):
    def __init__(self, channels, type):
        super(TextPrompt, self).__init__()
        self.weight = torch.nn.Parameter(torch.FloatTensor(1, channels), requires_grad=True)
        self.prompt_type = type
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.weight)

    def forward(self, graph_embedding):
        if self.prompt_type == 'add':
            weight = self.weight.repeat(graph_embedding.shape[0], 1)
            graph_embedding = weight + graph_embedding
        if self.prompt_type == 'mul':
            graph_embedding = self.weight * graph_embedding

        return graph_embedding


class PrePrompt(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, tree_height, layer_weight, temperature,
                 pretrain_num, prompt_type='mul'):
        super(PrePrompt, self).__init__()

        self.domain_prompts = torch.nn.ModuleList(TextPrompt(in_channels, prompt_type) for _ in range(pretrain_num))
        self.layer_prompts = torch.nn.ModuleList(TextPrompt(in_channels, prompt_type) for _ in range(tree_height))
        self.layer_encoders = torch.nn.ModuleList(Encoder(in_channels, hidden_channels) for _ in range(tree_height))

        self.gt_mi = GT_MI_NCE(temperature, layer_weight)

        self.tree_height = tree_height
        self.temperature = temperature

    def forward(self, pretrain_tree_feature, pretrain_tree_index):
        total_loss = torch.tensor(0.0, dtype=torch.float32).to(pretrain_tree_feature[0][0].device)
        for i, tree_feature in enumerate(pretrain_tree_feature):
            loss = self.gt_loss(tree_feature, pretrain_tree_index[i], i)
            total_loss += loss
        return total_loss

    def gt_loss(self, tree_feature, tree_index, data_index):
        tree_embed = []
        for i in range(self.tree_height):
            x = self.domain_prompts[data_index](tree_feature[i])  # domain-level prompt
            x = self.layer_prompts[i](x)  # layer-level prompt
            x = self.layer_encoders[i](x)  # layer encoding
            tree_embed.append(x)

        #g_loss = graph_loss(tree_embed[0], self.negetive_samples[data_index], temperature=self.temperature)
        gt_loss = self.gt_mi(tree_embed, tree_index)
        return gt_loss


def mygather(feature, index):
    input_size = index.size(0)
    index = index.flatten()
    index = index.reshape(len(index), 1)
    index = torch.broadcast_to(index, (len(index), feature.size(1)))
    res = torch.gather(feature, dim=0, index=index)
    return res.reshape(input_size, -1, feature.size(1))


def graph_loss(feature, tuples, temperature):
    h_tuples = mygather(feature, tuples)
    temp = torch.arange(0, len(tuples))
    temp = temp.reshape(-1, 1)
    temp = torch.broadcast_to(temp, (temp.size(0), tuples.size(1)))
    temp = temp.cuda()
    h_i = mygather(feature, temp)
    sim = F.cosine_similarity(h_i, h_tuples, dim=2)
    exp = torch.exp(sim)
    exp = exp / temperature
    exp = exp.permute(1, 0)
    numerator = exp[0].reshape(-1, 1)
    denominator = exp[1:exp.size(0)]
    denominator = denominator.permute(1, 0)
    denominator = denominator.sum(dim=1, keepdim=True)
    res = -1 * torch.log(numerator / denominator)
    return res.mean()

