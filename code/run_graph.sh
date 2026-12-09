python main-gc.py --dataset Cora --pretrain_datasets  Photo Pubmed Citeseer Computers --seed 1024  --k_shot 1 --condition_hid_dim 64 --condition_layer_num 2 --downstream_lr 0.05 --downstream_wd 1e-7

python main-gc.py --dataset Citeseer --pretrain_datasets  Cora Pubmed Photo Computers  --k_shot 1  --downstream_lr 0.05 --downstream_wd 5e-4

python main-gc.py --dataset Pubmed --pretrain_datasets  Citeseer Cora Photo Computers  --k_shot 1  --downstream_lr 0.01 --downstream_wd 5e-4

python main-gc.py --dataset Photo --pretrain_datasets  Computers Pubmed Cora Citeseer  --k_shot 1  --downstream_lr 0.05 --downstream_wd 0

python main-gc.py --dataset Computers --pretrain_datasets  Cora Citeseer Pubmed Photo  --k_shot 1  --condition_hid_dim 64 --downstream_lr 0.05 --downstream_wd 1e-7

python main-reddit-gc.py --k_shot 1