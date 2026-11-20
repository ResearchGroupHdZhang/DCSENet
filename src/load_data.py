from torch.utils.data import Dataset, DataLoader, random_split, Subset
import dill
from typing import Tuple
import torch
from tqdm import tqdm


def collate_function(batch):
    return batch[0]

class SingleFileDataset(Dataset):
    def __init__(self, dataset_path, test=False):
        self.file_path = dataset_path
        with open(self.file_path, 'rb') as f:
            self.data = dill.load(f)
        self.num_samples = len(self.data)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.data[idx]


def split_dataset(
        dataset: Dataset,
        train_ratio: float = 0.67,
        val_ratio: float = 0.166,
        test_ratio: float = 0.165,
        seed: int = 42
) -> Tuple[Dataset, Dataset, Dataset]:
    """
    划分数据集为训练集、验证集、测试集
    比例自动归一化，确保总和为1
    """
    # assert train_ratio + val_ratio + test_ratio <= 1.0, "比例总和应≤1"

    total_size = dataset.__len__()
    train_size = int(2/3 * total_size)
    val_size = int(1/6 * total_size)
    test_size = total_size -train_size - val_size

    # 随机划分（固定seed保证可复现）
    # generator = torch.Generator().manual_seed(seed)
    # train_set, val_set, test_set = random_split(
    #     dataset,
    #     [train_size, val_size, test_size],
    #     generator=generator
    # )
    # 固定索引切片
    train_set = Subset(dataset, range(0, train_size))
    val_set = Subset(dataset, range(train_size, train_size + val_size))
    test_set = Subset(dataset, range(train_size + val_size, total_size))

    return train_set, val_set, test_set


def create_dataloaders(
        pkl_path: str,
        batch_size: int = 1,
        num_workers: int = 4,
        pin_memory: bool = True,
        seed: int = 42
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    创建训练、验证、测试DataLoader
    """
    # 加载完整数据集
    full_dataset = SingleFileDataset(pkl_path)

    # 划分数据集（4:1:1比例）
    train_set, val_set, test_set = split_dataset(
        full_dataset,
        train_ratio=4 / 6,
        val_ratio=1 / 6,
        test_ratio=1 / 6,
        seed=seed
    )

    # 创建DataLoader
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,  # 训练集需打乱
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_function,
        drop_last=False
    )

    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_function,
        drop_last=False
    )

    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_function,
        drop_last=False
    )

    return train_loader, val_loader, test_loader

def tokenize_fn(dataset, tokenizer):
    new_data = []
    for step, input_seq in enumerate(tqdm(dataset, desc="Process data")):
        new_patient_data = []
        for adm_idx, adm in enumerate(input_seq):
            ################模型################################
            diag_title, proc_title = adm[3], adm[4]  # title
            patient_text = adm[5]
            diag_input = tokenizer(diag_title, return_tensors='pt', truncation=True, max_length=512, padding=True)
            proc_input = tokenizer(proc_title, return_tensors='pt', truncation=True, max_length=512, padding=True)
            patient_input = tokenizer(patient_text, return_tensors='pt', truncation=True, max_length=512, padding=True)
            new_patient_data.append([adm[0], adm[1], adm[2], diag_input, proc_input, patient_input])
        new_data.append(new_patient_data)
    return new_data
