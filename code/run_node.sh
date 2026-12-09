python main.py --dataset Cora --pretrain_datasets Photo Pubmed Citeseer Computers --k_shot 1 --seed 1024 --downstream_lr 0.05 --downstream_wd 1e-7

python main.py --dataset Citeseer --pretrain_datasets Cora Pubmed Photo Computers --k_shot 1  --downstream_lr 0.005 --downstream_wd 5e-5

python main.py --dataset Pubmed --pretrain_datasets Citeseer Cora Photo Computers --k_shot 1  --downstream_lr 0.05 --downstream_wd 5e-7

python main.py --dataset Photo --pretrain_datasets Computers Pubmed Cora Citeseer   --k_shot 1  --downstream_lr 0.05 --downstream_wd 5e-5

python main.py --dataset Computers --pretrain_datasets  Cora Citeseer Pubmed Photo   --k_shot 1  --downstream_lr 0.05 --downstream_wd 1e-7

python main-reddit.py --k_shot 1