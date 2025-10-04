import os
from torchvision.datasets import MNIST, CIFAR10
from torchvision import transforms
from PIL import Image

def save_images(dataset, root, class_names):
    for idx, (img, label) in enumerate(dataset):
        class_name = str(class_names[label])
        class_dir = os.path.join(root, class_name)
        os.makedirs(class_dir, exist_ok=True)
        img_path = os.path.join(class_dir, f"{idx}.png")
        if isinstance(img, Image.Image):
            img.save(img_path)
        else:
            # tensor to PIL
            transforms.ToPILImage()(img).save(img_path)

def process_mnist(data_path='../data'):
    for train in [True, False]:
        split = 'train' if train else 'test'
        dataset = MNIST(root=data_path, train=train, download=True)
        save_images(dataset, os.path.join(data_path, 'MNIST', split), list(range(10)))
    print("MNIST preprocessing done.")

def process_cifar10(data_path='../data'):
    for train in [True, False]:
        split = 'train' if train else 'test'
        dataset = CIFAR10(root=data_path, train=train, download=True)
        save_images(dataset, os.path.join(data_path, 'CIFAR-10', split), dataset.classes)
    print("CIFAR-10 preprocessing done.")

if __name__ == "__main__":
    process_mnist()
    process_cifar10()