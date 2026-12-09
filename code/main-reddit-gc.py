import os
import csv
import random

import nni
import numpy as np
from tqdm import tqdm
from sklearn.metrics import f1_score

import argparse
import torch
import torch.nn as nn
from torch_geometric.datasets import Planetoid, Amazon, WebKB, WikipediaNetwork
from torch_geometric.loader import DataLoader

import preprompt
from downprompt import DownPrompt_Graph
from preprompt import PrePrompt
from utils.dataset import load_graph, load_tree, pca_compression, prompt_pretrain_sample, load_partition
from utils.encodingtree import get_coarsened_adjs
from utils.process import sym_adj


def fix_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_tree_layer_weight(w, tree_height):
    if w >= 1:
        raise ValueError("w must be less than 1")
    n = torch.arange(tree_height, dtype=torch.float32)
    weights = w * (1 - w) ** n
    return weights

# --------------------
# model parameters
# --------------------

parser = argparse.ArgumentParser("SEGPrompt")
parser.add_argument('--dataset', type=str, default="Reddit", help='trager domain')  # downstream dataset
parser.add_argument('--pretrain_datasets', nargs='+', type=str,
                    help='pretrain datasets', default=['Cora', 'Citeseer', 'Pubmed', 'Photo', 'Computers'])
parser.add_argument('--k_shot', type=int, default=1, help='k shot')
parser.add_argument('--num_task', type=int, default=15, help='number of tasks')
parser.add_argument('--seed', type=int, default=1024, help='seed')
parser.add_argument('--gpu', type=int, default=0, help='gpu')
# pretrain
parser.add_argument('--unify_dim', type=int, default=50, help='unify_dim')
parser.add_argument('--tree_height', type=int, default=2, help='encoding tree height')
parser.add_argument('--hidden_channels', type=int, default=256, help='hidden channels')
parser.add_argument('--init_w', type=float, default=0.8, help='initial layer weight')
parser.add_argument('--temperature', type=float, default=0.07, help='temperature')
parser.add_argument('--pretrain_lr', type=float, default=0.005, help='pretrain learning rate')
parser.add_argument('--pretrain_wd', type=float, default=0.000005, help='pretrain weight decay')
parser.add_argument('--pretrain_epoch', type=int, default=250, help='pretrain epoch')
# downstream
parser.add_argument('--condition_hid_dim', type=int, default=256, help='condition hidden channels')
parser.add_argument('--condition_layer_num', type=int, default=2, help='condition layer num')
parser.add_argument('--propagation_num', type=int, default=2, help='condition layer num')
parser.add_argument('--alpha', type=float, default=0.1, help='downstream learning rate')
parser.add_argument('--downstream_lr', type=float, default=0.01, help='downstream learning rate')
parser.add_argument('--downstream_wd', type=float, default=5e-7, help='downstream weight decay')
parser.add_argument('--downstream_epoch', type=int, default=250, help='downstream epoch')

args = parser.parse_args()


print('-' * 100)
print(args)
print('-' * 100)

fix_seed(args.seed)
layer_weight = get_tree_layer_weight(args.init_w, args.tree_height)
patience = 20
pretrain_dataset_names = args.pretrain_datasets
target_dataset = args.dataset
unify_dim = args.unify_dim

pretrain_dataset_str = ''
for strs in pretrain_dataset_names:
    pretrain_dataset_str += '_'+strs

if torch.cuda.is_available() and args.gpu != -1:
    device = torch.device("cuda:" + str(args.gpu))
    torch.cuda.set_device(args.gpu)
else:
    device = torch.device("cpu")

current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)
data_dir = os.path.join(current_dir, 'data')
save_dir = os.path.join(current_dir, 'checkpoints')
os.makedirs(save_dir, exist_ok=True)
save_name = os.path.join(save_dir, f'model_graph_{target_dataset}.pkl')

# --------------------
# load datasets and encoding tree
# --------------------
print(pretrain_dataset_names)
num_pretrain_dataset_num = len(pretrain_dataset_names)
pretrain_loaders = [DataLoader(load_graph(dataset)) for dataset in pretrain_dataset_names]

pretrain_negative_samples = []
pretrain_tree_index = []
pretrain_tree_feature = []

for step, datas in enumerate(zip(*pretrain_loaders)):
    print('step', step)
    for pretrain_dataset_name, data in zip(pretrain_dataset_names, datas):
        print('PreTrain datasets: ', pretrain_dataset_name)
        tree_partitions, tree_index = load_tree(pretrain_dataset_name, data[0], args.tree_height)
        if not (os.path.exists(f'{data_dir}/{pretrain_dataset_name}/unify_feature_{unify_dim}.pt')):
            feature = torch.FloatTensor(pca_compression(data[0].x, k=unify_dim))
            torch.save(feature, f'{data_dir}/{pretrain_dataset_name}/unify_feature_{unify_dim}.pt')
        feature = torch.load(f'{data_dir}/{pretrain_dataset_name}/unify_feature_{unify_dim}.pt')
        tree_feature = [feature]
        for i in range(args.tree_height - 1):
            feature = torch.spmm(tree_partitions[i].transpose(0, 1), feature)
            tree_feature.append(feature)
        tree_feature = [feature.to(device) for feature in tree_feature]
        #tree_partitions = [part.to(device) for part in tree_partitions]
        tree_index = [index.to(device) for index in tree_index]
        pretrain_tree_feature.append(tree_feature)
        #pretrain_tree_partitions.append(tree_partitions)
        pretrain_tree_index.append(tree_index)
        #neg_samples = prompt_pretrain_sample(data[0].edge_index, 20)
        #pretrain_negative_samples.append(torch.tensor(neg_samples, dtype=torch.int64).to(device))

# --------------------
# pretrain
# --------------------
IF_PRETRAIN = 1 # pretrain or not
if IF_PRETRAIN:
    model = PrePrompt(in_channels=unify_dim, hidden_channels=args.hidden_channels, tree_height=args.tree_height,
                      layer_weight=layer_weight, temperature=args.temperature,
                      pretrain_num=num_pretrain_dataset_num, prompt_type='mul')
    model = model.cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.pretrain_lr, weight_decay=args.pretrain_wd)
    best = 1e9
    cnt_wait = 0

    for epoch in tqdm(range(args.pretrain_epoch)):
        model.train()
        optimizer.zero_grad()
        loss = model(pretrain_tree_feature, pretrain_tree_index)

        if loss < best:
            best = loss
            cnt_wait = 0
            torch.save(model.state_dict(), save_name)
        else:
            cnt_wait += 1
        if cnt_wait == patience:
            print('Early stopping!')
            break

        loss.backward()
        optimizer.step()
        print(f"Epoch {epoch + 1}/{args.pretrain_epoch}, Loss: {loss:.4f}")

# --------------------
# downstream tasks
# --------------------

print('#'*50)
print('Downastream dataset: ', target_dataset)
print(f'loading model from {save_name}')
print('-' * 100)

dataset_graph = load_graph(target_dataset)
tree_partitions, _ = load_partition(target_dataset, dataset_graph[0], 500)
batch = len(dataset_graph)
target_loaders = DataLoader(dataset_graph, batch_size=batch, shuffle=False)

if not (os.path.exists(f'{data_dir}/{target_dataset}/unify_feature_{unify_dim}.pt')):
    feature = torch.FloatTensor(pca_compression(dataset_graph[0].x, k=unify_dim))
    torch.save(feature, f'{data_dir}/{target_dataset}/unify_feature_{unify_dim}.pt')
feature = torch.load(f'{data_dir}/{target_dataset}/unify_feature_{unify_dim}.pt')
tree_feature = [feature]
tree_x = feature
for i in range(args.tree_height - 1):
    tree_x = torch.spmm(tree_partitions[i].transpose(0, 1), tree_x)
    tree_feature.append(tree_x)

original_adj = sym_adj(dataset_graph[0].edge_index, dataset_graph[0].num_nodes)
layer_adjs = get_coarsened_adjs(original_adj, tree_partitions)

tree_partitions = [partition.to(device) for partition in tree_partitions]
tree_feature = [feature.to(device) for feature in tree_feature]
layer_adjs = [adj.to(device) for adj in layer_adjs]


def adj_embed(x, g, propagation_num):
    if propagation_num == 0:
        output = x
    else:
        output = 0.05 * x
    for _ in range(propagation_num):
        x = torch.spmm(g, x)
        output = output + x / propagation_num
    return output

for i, tree_f in enumerate(tree_feature):
    if i==0:
        propagation_num = args.propagation_num
    else:
        propagation_num = 1
    tree_feature[i] = adj_embed(tree_f, layer_adjs[i], propagation_num)

accs = []
macrof = []
tot = torch.zeros(1)
tot = tot.cuda()
xent = nn.CrossEntropyLoss()

for step, data in enumerate(target_loaders):
    labels = np.array(data.y)
    nb_classes = len(np.unique(labels))     # labels
    num_nodes = data.x.shape[0]  # node num
    num_feature = data.x.shape[1]  # feature dim
    edge_index = data.edge_index  # edge
    layer_adjs = [adj.to(device) for adj in layer_adjs]

    model = PrePrompt(in_channels=unify_dim, hidden_channels=args.hidden_channels, tree_height=args.tree_height,
                      layer_weight=layer_weight, temperature=args.temperature,
                      pretrain_num=num_pretrain_dataset_num, prompt_type='mul')
    model.load_state_dict(torch.load(save_name))
    model = model.cuda()
    model.eval()
    domain_prompts = [layer.weight.detach() for layer in model.domain_prompts]

    # load testset
    idx_test = torch.load("data/fewshot_{}_graph/{}-shot/testset/index.pt".format(args.dataset.lower(), args.k_shot)).squeeze().type(torch.long).cuda()
    test_lbls = torch.load("data/fewshot_{}_graph/{}-shot/testset/labels.pt".format(args.dataset.lower(), args.k_shot)).squeeze().type(torch.long).squeeze().cuda()
    test_batch = torch.load("data/fewshot_{}_graph/{}-shot/testset/batch.pt".format(args.dataset.lower(), args.k_shot)).squeeze().type(torch.long).squeeze().cuda()
    print("shot num: ", args.k_shot)

    for i in tqdm(range(args.num_task)):
        idx_train = torch.load("data/fewshot_{}_graph/{}-shot/{}/index.pt".format(args.dataset.lower(), args.k_shot, i)).squeeze().type(torch.long).cuda()
        train_lbls = torch.load("data/fewshot_{}_graph/{}-shot/{}/labels.pt".format(args.dataset.lower(), args.k_shot, i)).squeeze().type(torch.long).squeeze().cuda()
        batch_train = torch.load("data/fewshot_{}_graph/{}-shot/{}/batch.pt".format(args.dataset.lower(), args.k_shot, i)).squeeze().type(torch.long).squeeze().cuda()
        # idx_train: 1 x (k x class_num)
        # train_labels: 1 x (k x class_num)
        print("task number:", i)
        # print("train node index:", idx_train)
        # print("train labels:", train_lbls)

        log = DownPrompt_Graph(in_dim=args.hidden_channels, hid_dim=args.condition_hid_dim, out_dim=unify_dim,
                         nb_classes=nb_classes, think_layer_num=args.tree_height, alpha=args.alpha,
                         condition_layer_num=args.condition_layer_num, propagation_num=0,
                         domain_prompts=domain_prompts)
        opt = torch.optim.Adam([{'params': log.parameters()}], lr=args.downstream_lr, weight_decay=args.downstream_wd)
        log = log.to(device)
        cnt_wait = 0
        best = 1e9

        for epoch in range(args.downstream_epoch):
            log.train()
            opt.zero_grad()
            logits = log(tree_feature, tree_partitions, layer_adjs, model.layer_encoders, model.layer_prompts,
                         idx_train, batch_train, train_lbls, train=1).float().cuda()
            loss = xent(logits, train_lbls)
            if loss < best:
                best = loss
                cnt_wait = 0
            else:
                cnt_wait += 1
            if cnt_wait == patience:
                print('Early stopping!')
                break
            loss.backward(retain_graph=True)
            opt.step()

        logits = log(tree_feature, tree_partitions, layer_adjs, model.layer_encoders, model.layer_prompts,
                     idx_test, test_batch, labels=None, train=0)
        preds = torch.argmax(logits, dim=1)
        acc = torch.sum(preds == test_lbls).float() / test_lbls.shape[0]
        preds_cpu = preds.cpu().numpy()
        test_lbls_cpu = test_lbls.cpu().numpy()
        macro_f1 = f1_score(test_lbls_cpu, preds_cpu, average='macro')
        macrof.append(macro_f1 * 100)
        accs.append(acc * 100)
        tot += acc
        print('Accuracy: ', acc.item(), 'Macro-F1: ', macro_f1)

    # --------------------
    # record results
    # --------------------

    print('-' * 100)
    print('Average accuracy:[{:.4f}]'.format(tot.item() / args.num_task))
    accs = torch.stack(accs)
    acc_mean = accs.mean().item()
    acc_std = accs.std().item()
    macrof_mean = sum(macrof) / len(macrof)
    macrof_std = torch.std(torch.tensor(macrof)).item()
    print('Mean:[{:.2f}]'.format(acc_mean))
    print('Std :[{:.2f}]'.format(acc_std))
    print('macrof_mean:[{:.2f}]'.format(macrof_mean))
    print('macrof_std :[{:.2f}]'.format(macrof_std))
    print('-' * 100)
    row = [args.dataset, args.k_shot, args.tree_height, args.hidden_channels, args.init_w, args.temperature,
           args.pretrain_lr, args.pretrain_wd, args.pretrain_epoch, args.condition_hid_dim, args.condition_layer_num,
           args.propagation_num, args.downstream_lr, args.downstream_wd, args.downstream_epoch,
           acc_mean, acc_std, macrof_mean, macrof_std]
    out = open("data/{}_fewshot_graph.csv".format(args.dataset.lower()), "a", newline="")
    csv_writer = csv.writer(out, dialect="excel")
    csv_writer.writerow(row)
