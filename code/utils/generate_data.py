import argparse
import numpy as np
import os
import random
from torch_geometric.datasets import Planetoid, Amazon, Reddit
import torch

import scipy.sparse as sp
from process import find_2hop_neighbors_sp, find_2hop_neighbors


def process_tu(data, class_num):
    # print("len",nb_graphs)
    ft_size = data.num_features
    num = range(class_num)
    labelnum=range(class_num,ft_size)

    features = data.x[:, num]
    rawlabels = data.x[:, labelnum]
    # masks[g, :sizes[g]] = 1.0
    e_ind = data.edge_index
    coo = sp.coo_matrix((np.ones(e_ind.shape[1]), (e_ind[0, :], e_ind[1, :])),
                        shape=(features.shape[0], features.shape[0]))
    # print("coo",coo)
    adjacency = coo

    adj = sp.csr_matrix(adjacency)
    # graphlabels = labels
    return features, adj


def build_subgraph(adj, idx_train, sparse = True):
    neighborslist = [[] for x in range(idx_train.shape[0])]
    neighbors_2hoplist = [[] for x in range(idx_train.shape[0])]
    mainindex = [[] for x in range(idx_train.shape[0])]
    mainlist = [[] for x in range(idx_train.shape[0])]
    idx_train_list = idx_train.tolist()
    for x in range(idx_train.shape[0]):
        if sparse:
            neighborslist[x], neighbors_2hoplist[x] = find_2hop_neighbors_sp(adj, idx_train[x])
        else:
            neighborslist[x], neighbors_2hoplist[x] = find_2hop_neighbors(adj, idx_train[x])
        mainlist[x] = [idx_train_list[x]] + neighborslist[x] + neighbors_2hoplist[x]
        mainindex[x] = [x] * len(mainlist[x])
    neighborslist = sum(neighborslist,[])
    neighbors_2hoplist = sum(neighbors_2hoplist,[])
    mainlist = sum(mainlist,[])
    mainindex = sum(mainindex,[])
    return {
        'idx':torch.tensor(mainlist),
        'batch':torch.tensor(mainindex),
    }


def fix_seed(seed=1024):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

SUPPORTED_DATASETS = {
    'cora': ('Cora', Planetoid),
    'citeseer': ('Citeseer', Planetoid),
    'pubmed': ('Pubmed', Planetoid),
    'photo': ('Photo', Amazon),
    'computer': ('Computers', Amazon),
    'reddit': ('Reddit', Reddit),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Generate both node- and graph-level few-shot data.'
    )
    parser.add_argument(
        '--dataset',
        required=True,
        help='Dataset name: cora, citeseer, pubmed, photo, computer, or reddit.',
    )
    return parser.parse_args()


def load_dataset(dataset_name, data_root):
    key = dataset_name.lower()
    if key not in SUPPORTED_DATASETS:
        supported = ', '.join(SUPPORTED_DATASETS)
        raise ValueError(f"Unknown dataset '{dataset_name}'. Supported datasets: {supported}")

    canonical_name, dataset_class = SUPPORTED_DATASETS[key]
    if dataset_class is Reddit:
        dataset = dataset_class(root=os.path.join(data_root, canonical_name))
    else:
        dataset = dataset_class(root=data_root, name=canonical_name)
    return canonical_name, dataset


def main():
    args = parse_args()
    data_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
    dataset_name, dataset = load_dataset(args.dataset, data_root)

    fix_seed(123)
    data = dataset[0]
    labels = np.array(data.y)
    unique_labels = np.unique(labels)
    nb_classes = len(unique_labels)
    _, adj = process_tu(data, data['x'].shape[1])
    print('Dataset:', dataset_name)
    print('Number of classes:', nb_classes)
    print('Labels:', unique_labels)

    # Fixed test pool used by the original experimental setup.
    node_num = data.num_nodes
    test_size = 1000
    if node_num <= test_size:
        raise ValueError(
            f'{dataset_name} has {node_num} nodes, which is not larger than '
            f'the configured test size ({test_size}).'
        )
    test_indices = list(range(node_num - test_size, node_num))
    test_labels = torch.tensor([labels[idx] for idx in test_indices])
    test_indices = torch.tensor(test_indices)
    remaining_indices = list(range(0, node_num - test_size))

    shotnum_list = list(range(1, 11))
    num_tasks = 100

    # Generate node-level few-shot data.
    for shotnum in shotnum_list:
        for task_id in range(num_tasks):
            train_indices = []
            train_labels = []
            for label in unique_labels:
                indices = [idx for idx in remaining_indices if labels[idx] == label]
                selected_indices = random.sample(indices, min(len(indices), shotnum))
                train_indices.extend(selected_indices)
                train_labels.extend([label] * len(selected_indices))

            save_dir = os.path.join(
                data_root,
                f'fewshot_{dataset_name.lower()}_node',
                f'{shotnum}-shot',
                str(task_id),
            )
            os.makedirs(save_dir, exist_ok=True)
            torch.save(torch.tensor(train_indices), os.path.join(save_dir, 'index.pt'))
            torch.save(torch.tensor(train_labels), os.path.join(save_dir, 'labels.pt'))

        test_dir = os.path.join(
            data_root,
            f'fewshot_{dataset_name.lower()}_node',
            f'{shotnum}-shot',
            'testset',
        )
        os.makedirs(test_dir, exist_ok=True)
        torch.save(test_indices, os.path.join(test_dir, 'index.pt'))
        torch.save(test_labels, os.path.join(test_dir, 'labels.pt'))

    # Convert the node-level splits into graph-level few-shot data.
    for shotnum in shotnum_list:
        for task_id in range(num_tasks):
            load_dir = os.path.join(
                data_root,
                f'fewshot_{dataset_name.lower()}_node',
                f'{shotnum}-shot',
                str(task_id),
            )
            idx_train = torch.load(os.path.join(load_dir, 'index.pt')).type(torch.long)
            lbl_train = torch.load(os.path.join(load_dir, 'labels.pt')).type(torch.long)
            subgraph = build_subgraph(adj, idx_train)

            save_dir = os.path.join(
                data_root,
                f'fewshot_{dataset_name.lower()}_graph',
                f'{shotnum}-shot',
                str(task_id),
            )
            os.makedirs(save_dir, exist_ok=True)
            torch.save(subgraph['idx'], os.path.join(save_dir, 'index.pt'))
            torch.save(lbl_train, os.path.join(save_dir, 'labels.pt'))
            torch.save(subgraph['batch'], os.path.join(save_dir, 'batch.pt'))

        node_test_dir = os.path.join(
            data_root,
            f'fewshot_{dataset_name.lower()}_node',
            f'{shotnum}-shot',
            'testset',
        )
        idx_test = torch.load(os.path.join(node_test_dir, 'index.pt')).type(torch.long)
        lbl_test = torch.load(os.path.join(node_test_dir, 'labels.pt')).type(torch.long)
        subgraph_test = build_subgraph(adj, idx_test)

        graph_test_dir = os.path.join(
            data_root,
            f'fewshot_{dataset_name.lower()}_graph',
            f'{shotnum}-shot',
            'testset',
        )
        os.makedirs(graph_test_dir, exist_ok=True)
        torch.save(subgraph_test['idx'], os.path.join(graph_test_dir, 'index.pt'))
        torch.save(lbl_test, os.path.join(graph_test_dir, 'labels.pt'))
        torch.save(subgraph_test['batch'], os.path.join(graph_test_dir, 'batch.pt'))

    print(f'Finished generating node and graph data for {dataset_name}.')


if __name__ == '__main__':
    main()
