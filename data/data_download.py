import os
import torchvision
import torchvision.transforms as transforms

def download_dataset(dataset_name, data_path='../data'):
    """
    自动下载并组织数据集
    Args:
        dataset_name: 数据集名称 ('mnist', 'cifar-10', 'tiny')
        data_path: 数据存储路径
    """
    if not os.path.exists(data_path):
        os.makedirs(data_path)
    
    # 基础变换
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    if dataset_name.lower() == 'mnist':
        # 下载MNIST数据集
        train_set = torchvision.datasets.MNIST(
            root=data_path,
            train=True,
            download=True,
            transform=transform
        )
        test_set = torchvision.datasets.MNIST(
            root=data_path,
            train=False,
            download=True,
            transform=transform
        )
        print(f"MNIST dataset downloaded to {data_path}")
        
    elif dataset_name.lower() == 'cifar-10':
        # 下载CIFAR-10数据集
        train_set = torchvision.datasets.CIFAR10(
            root=data_path,
            train=True,
            download=True,
            transform=transform
        )
        test_set = torchvision.datasets.CIFAR10(
            root=data_path,
            train=False,
            download=True,
            transform=transform
        )
        print(f"CIFAR-10 dataset downloaded to {data_path}")
        
    elif dataset_name.lower() == 'tiny':
        print("Tiny-ImageNet需要手动下载并解压到指定目录")
        return
        
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True,
                       choices=['mnist', 'cifar-10', 'tiny'],
                       help='选择要下载的数据集')
    parser.add_argument('--data_path', type=str, default='../data',
                       help='数据集存储路径')
    args = parser.parse_args()
    
    download_dataset(args.dataset, args.data_path)