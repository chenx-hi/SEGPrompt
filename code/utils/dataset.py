import os

import torch
import matplotlib.pyplot as plt
from torch_geometric.datasets import WebKB, Planetoid, Amazon, Coauthor, WikipediaNetwork, Reddit, \
    Flickr, PPI, Yelp, Twitch, Actor, KarateClub, FacebookPagePage, LastFMAsia, LINKXDataset, TUDataset
# BitcoinOTC

from torch_geometric.utils import degree
from ogb.nodeproppred import PygNodePropPredDataset
# from ogb.lsc import MAG240MDataset
from torch_geometric.utils import to_networkx, degree
import networkx as nx
import scipy.sparse as sp

import numpy as np
from sklearn.decomposition import PCA

from .encodingtree import get_tree_partition, get_partition

WebKB_datasets = ['Texas', 'Cornell', 'Wisconsin']
Planetoid_datasets = ['Cora', 'Citeseer', 'Pubmed']
Amazon_datasets = ['Photo', 'Computers']
Coauthor_datasets = ['CS', 'Physics']
WikipediaNetwork_datasets = ['chameleon', 'squirrel']
Reddit_datasets = ['Reddit']
OGB_datasets = ['ogbn-arxiv', 'ogbn-products', 'ogbn-proteins', 'ogbn-papers100M', 'ogbn-mag']

Flickr_datasets = ['Flickr']
PPI_datasets = ['PPI']
Yelp_datasets = ['Yelp']
Twitch_datasets = ['DE', 'EN', 'ES', 'FR', 'PT', 'RU']
Actor_datasets = ['Actor']
KarateClub_datasets = ['KarateClub']
FacebookPagePage_datasets = ['FacebookPagePage']
LastFMAsia_datasets = ['LastFMAsia']
Penn_datasets = ['Penn94']

TU_Dataset = ['ENZYMES','PROTEINS','BZR','COX2','MUTAG']


def load_graph(name, path='./data/'):
    if name in Planetoid_datasets:
        dataset = Planetoid(root=path, name=name)
    elif name in Amazon_datasets:
        dataset = Amazon(root=path, name=name)
    elif name in Coauthor_datasets:
        dataset = Coauthor(root=path, name=name)
    elif name in WebKB_datasets:
        dataset = WebKB(root=path, name=name)
    elif name in WikipediaNetwork_datasets:
        dataset = WikipediaNetwork(root=path, name=name)
    elif name in Reddit_datasets:
        dataset = Reddit(root=f'{path}/Reddit')
    elif name in OGB_datasets:
        dataset = PygNodePropPredDataset(root=path, name=name)
    elif name in Flickr_datasets:
        dataset = Flickr(root=f'{path}/Flickr')
    elif name in PPI_datasets:
        dataset = PPI(root=f'{path}/PPI')
    elif name in Yelp_datasets:
        dataset = Yelp(f'{path}/Yelp')
    elif name in Twitch_datasets:
        dataset = Twitch(root=path, name=name)
    elif name in Actor_datasets:
        dataset = Actor(root=f'{path}/Actor')
    elif name in KarateClub_datasets:
        dataset = KarateClub()
    elif name in FacebookPagePage_datasets:
        dataset = FacebookPagePage(root=f'{path}/Facebook')
    elif name in LastFMAsia_datasets:
        dataset = LastFMAsia(root=f'{path}/LastFMAsia')
    elif name in Penn_datasets:
        dataset = LINKXDataset(root=f'{path}/Penn', name='penn94')
    else:
        raise ValueError(f"Unknown dataset name: {name}")
    print(f'{name}: {dataset[0].num_nodes}')

    return dataset


def load_tree(dataset_name, data, tree_height, path='./data/'):
    tree_path = path + dataset_name + '/tree/' + str(tree_height) + '/'
    if (os.path.exists(tree_path + 'hierarchical_partition.pt')):
        tree_partition = torch.load(tree_path + 'hierarchical_partition.pt')
        tree_index = torch.load(tree_path + 'tree_index.pt')
    else:
        tree_partition, tree_index = get_tree_partition(dataset_name, data, tree_height, tree_path)

    return tree_partition, tree_index


def load_partition(dataset_name, data, clusters, path='./data/'):
    tree_path = path + dataset_name + '/partition/'
    if (os.path.exists(tree_path + str(clusters) +'_partition.pt')):
        tree_partition = torch.load(tree_path + str(clusters) + '_partition.pt')
        tree_index = torch.load(tree_path + str(clusters) + '_index.pt')
    else:
        tree_partition, tree_index = get_partition(dataset_name, data, clusters, tree_path)

    return tree_partition, tree_index

def pca_compression(seq, k):
    pca = PCA(n_components=k)
    seq = pca.fit_transform(seq)

    print(pca.explained_variance_ratio_.sum())
    return seq


def svd_compression(seq, k):
    res = np.zeros_like(seq)
    U, Sigma, VT = np.linalg.svd(seq)
    print(U[:, :k].shape)
    print(VT[:k, :].shape)
    res = U[:, :k].dot(np.diag(Sigma[:k]))

    return res


def prompt_pretrain_sample(edge_index, n):
    nodenum = edge_index.max().item() + 1
    adj_dict = {i: set() for i in range(nodenum)}
    for i, j in edge_index.t().tolist():
        adj_dict[i].add(j)
        adj_dict[j].add(i)

    res = np.zeros((nodenum, 1 + n), dtype=int)
    whole = np.array(range(nodenum))
    for i in range(nodenum):
        neighbors = list(adj_dict[i])
        non_neighbors = np.setdiff1d(whole, neighbors)
        if len(neighbors) == 0:
            res[i][0] = i
        else:
            res[i][0] = neighbors[0]
        np.random.shuffle(non_neighbors)
        res[i][1:1 + n] = non_neighbors[:n]

    return res