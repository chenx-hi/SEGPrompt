import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import torch_scatter


class ConditionNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.1):
        """
        initialize Condition Net (CN)

        Args:
        - input_dim (int): input feature dim
        - hidden_dim (int): hidden dim of CN
        - output_dim (int): output dim
        - num_layers (int): CN layers
        - dropout (float): dropout ratio
        """
        super(ConditionNet, self).__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        self.input_fc = nn.Linear(input_dim, hidden_dim)
        self.hidden_fc = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers - 1)])
        self.output_fc = nn.Linear(hidden_dim, output_dim)
        self.dropout_layer = nn.Dropout(p=dropout)

    def forward(self, x):
        x = F.elu(self.input_fc(x))
        for layer in self.hidden_fc:
            x = F.elu(layer(x))
        output = self.output_fc(x)
        return output


class weighted_prompt(nn.Module):
    def __init__(self, pretrain_num):
        super(weighted_prompt, self).__init__()
        self.weight= nn.Parameter(torch.FloatTensor(1, pretrain_num), requires_grad=True)
        self.reset_parameters()

    def reset_parameters(self):
        self.weight.data.uniform_(0, 1)

    def forward(self, graph_embedding):
        # print("weight",self.weight)
        # graph_embedding=torch.mm(self.weight, graph_embedding)
        assert len(graph_embedding) == self.weight.shape[1], 'length must equal'
        normalized_weight = torch.softmax(self.weight, dim=1)
        
        ans = torch.zeros_like(graph_embedding[0])
        for i in range(len(graph_embedding)):
            ans += normalized_weight[0][i] * graph_embedding[i]
        return ans


class specific_token(nn.Module):
    def __init__(self, tokens, type_='mul'):
        super(specific_token, self).__init__()
        self.text_token = torch.cat(tokens, dim=0)
        self.prompt = weighted_prompt(len(tokens))
        self.type = type_

    def forward(self, seq):
        text_token = self.prompt(self.text_token)
        if self.type == 'add':
            text_token = text_token.repeat(seq.shape[0], 1)
            rets = text_token + seq
        if self.type == 'mul':
            rets = text_token * seq
        return rets


class DownPrompt(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, nb_classes, think_layer_num,
                 condition_layer_num, alpha=0.1, propagation_num=5, domain_prompts=None):
        super(DownPrompt, self).__init__()
        self.nb_classes = nb_classes
        self.n_layers = think_layer_num
        self.propagation_num = propagation_num
        self.alpha = alpha
        self.ave = torch.FloatTensor(nb_classes, in_dim).cuda()
        self.target_prompt = specific_token(domain_prompts)

        # Condition Net
        self.condition_layers = nn.ModuleList(
            [ConditionNet(in_dim, hid_dim, out_dim, condition_layer_num) for _ in range(think_layer_num)])
        self.condition_layers_num = condition_layer_num

    def adj_embed(self, x, g):
        if self.propagation_num == 0:
            output = x
        else:
            output = 0.05 * x
        for _ in range(self.propagation_num):
            x = torch.spmm(g, x)
            output = output + x / self.propagation_num
        return output

    def forward(self, tree_feature, tree_partitions, layer_adjs, layer_encoders, layer_prompt, idx, labels, train=1):
        prompt = torch.zeros_like(tree_feature[-1])

        for i in reversed(range(1, self.n_layers)):
            x = self.target_prompt(tree_feature[i])
            x = layer_prompt[i](x)
            x = x + self.alpha * (x * prompt)
            embed = layer_encoders[i](x)
            embed = torch.spmm(layer_adjs[i], embed)
            embed = torch.spmm(tree_partitions[i - 1], embed)
            prompt = self.condition_layers[i](embed)

        x = self.target_prompt(tree_feature[0])
        x = layer_prompt[0](x)
        embed = x + self.alpha * (x * prompt)
        embed = layer_encoders[0](embed)
        embed = self.adj_embed(embed, layer_adjs[0])

        rawret = embed[idx].cuda()  # rawret: idx_num x 256
        num = rawret.shape[0]

        if train == 1:
            self.ave = torch_scatter.scatter(src=rawret, index=labels, dim=0, reduce='mean')
        ret = torch.FloatTensor(num, self.nb_classes).cuda()

        rawret = torch.cat((rawret, self.ave), dim=0)
        rawret = torch.cosine_similarity(
            rawret.unsqueeze(1), rawret.unsqueeze(0), dim=-1
        )
        ret = rawret[:num,num:]
        ret = F.softmax(ret, dim=1)
        return ret



class DownPrompt_Graph(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, nb_classes, think_layer_num,
                 condition_layer_num, alpha=0.1, propagation_num=5, domain_prompts=None):
        super(DownPrompt_Graph, self).__init__()
        self.nb_classes = nb_classes
        self.n_layers = think_layer_num
        self.propagation_num = propagation_num
        self.alpha = alpha
        self.ave = torch.FloatTensor(nb_classes, in_dim).cuda()
        self.target_prompt = specific_token(domain_prompts)

        # Condition Net
        self.condition_layers = nn.ModuleList(
            [ConditionNet(in_dim, hid_dim, out_dim, condition_layer_num) for _ in range(think_layer_num)])
        self.condition_layers_num = condition_layer_num

    def adj_embed(self, x, g):
        if self.propagation_num == 0:
            output = x
        else:
            output = 0.05 * x
        for _ in range(self.propagation_num):
            x = torch.spmm(g, x)
            output = output + x / self.propagation_num
        return output

    def forward(self, tree_feature, tree_partitions, layer_adjs, layer_encoders, layer_prompt, idx, batch, labels, train=1):
        prompt = torch.zeros_like(tree_feature[-1])

        for i in reversed(range(1, self.n_layers)):
            x = self.target_prompt(tree_feature[i])
            x = layer_prompt[i](x)
            x = x + self.alpha * (x * prompt)
            embed = layer_encoders[i](x)
            embed = torch.spmm(layer_adjs[i], embed)
            embed = torch.spmm(tree_partitions[i - 1], embed)
            prompt = self.condition_layers[i](embed)

        x = self.target_prompt(tree_feature[0])
        x = layer_prompt[0](x)
        embed = x + self.alpha * (x * prompt)
        embed = layer_encoders[0](embed)
        embed = self.adj_embed(embed, layer_adjs[0])

        rawret = torch_scatter.scatter(src=embed[idx],index=batch,dim=0,reduce='mean')
        #embed[idx].cuda()  # rawret: idx_num x 256
        num = rawret.shape[0]

        if train == 1:
            self.ave = torch_scatter.scatter(src=rawret, index=labels, dim=0, reduce='mean')
        ret = torch.FloatTensor(num, self.nb_classes).cuda()

        rawret = torch.cat((rawret, self.ave), dim=0)
        rawret = torch.cosine_similarity(
            rawret.unsqueeze(1), rawret.unsqueeze(0), dim=-1
        )
        ret = rawret[:num,num:]
        ret = F.softmax(ret, dim=1)
        return ret

