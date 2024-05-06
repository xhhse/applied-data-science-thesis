#!/usr/bin/env python3
import wget
import gzip
import os
import tarfile
import torch
from torchvision import transforms
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor, v2, AutoAugment, AutoAugmentPolicy, ToPILImage
from torchvision.datasets import ImageFolder
from my_dataset import MyDataSet
from terminal_colors import BColors
from utils import read_split_data


def get_transforms(data_set):
    if data_set == 'cifar10':
        cifar_tfs = v2.Compose([AutoAugment(policy=AutoAugmentPolicy.CIFAR10), ToTensor()])
        return {'train': cifar_tfs, 'val': cifar_tfs, 'test': cifar_tfs}
    elif data_set == 'cinic_10':
        cinic_mean = [0.47889522, 0.47227842, 0.43047404]
        cinic_std = [0.24205776, 0.23828046, 0.25874835]
        cinic_tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(cinic_mean, cinic_std),
        ])
        return {'train': cinic_tf, 'val': cinic_tf, 'test': cinic_tf}
    elif data_set == 'flower':
        mean = [0.46545458, 0.4257078, 0.3047903]
        std = [0.297482, 0.26868078, 0.29245248]
        flower_train_tfs = transforms.Compose([transforms.RandomResizedCrop(224),
                                         transforms.RandomHorizontalFlip(),
                                         transforms.ToTensor(),
                                         transforms.Normalize(mean, std)])
        flower_validate_tfs= transforms.Compose([transforms.Resize(256),
                                       transforms.CenterCrop(224),
                                       transforms.ToTensor(),
                                       transforms.Normalize(mean, std)])
        data_transform = {
            "train": flower_train_tfs,
            "val": flower_validate_tfs,
            "test": flower_validate_tfs}
        return data_transform
    elif data_set == 'fashionmnist':
        mean = [0.1307]
        std = [0.3081]
        tfs = v2.Compose([
        ToTensor(),
        v2.Normalize(mean, std)
        ])
        return {'train': tfs, 'val': tfs, 'test': tfs}
    else:
        return {}  # TODO: Crash here instead


def get_classes(data_set):
    if data_set == 'cifar10':
        classes = ['plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse',
               'ship', 'truck']
        return classes
    elif data_set == 'cinic10':
        classes = ['airplane', 'automobile', 'bird', 'cat',
                   'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
        return classes
    elif data_set == 'flower':
        classes = ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips']
        return classes
    elif data_set == 'fashionmnist':
        return datasets.FashionMNIST.classes
    else:
        return [] # TODO: Crash here


def get_classes_transforms(data_set):
    comp_trans = get_transforms(data_set)
    classes = get_classes(data_set)
    return comp_trans['train'], classes


def get_cifar10_data(batch_size):
    generator = torch.Generator()
    generator.manual_seed(0)
    composed_transforms = get_transforms('cifar10')
    composed_transforms = composed_transforms['train']
    classes = get_classes('cifar10')
    training_data = datasets.CIFAR10(
        root="data",
        train=True,
        download=True,
        transform=composed_transforms,
    )
    test_data = datasets.CIFAR10(
        root="data",
        train=False,
        download=True,
        transform=ToTensor(),
    )
    test_set, val_set = torch.utils.data.random_split(test_data, [0.5, 0.5], generator=generator)

    # Create data loaders.
    train_dataloader = DataLoader(training_data, batch_size=batch_size)
    test_dataloader = DataLoader(test_set, batch_size=batch_size)
    val_dataloader = DataLoader(val_set, batch_size=batch_size)

    return train_dataloader, test_dataloader, val_dataloader, classes


def un_gz(file_name):
    '''ungz zip file'''
    f_name = file_name.replace(".gz", "")
    g_file = gzip.GzipFile(file_name)
    open(f_name, "wb+").write(g_file.read())
    g_file.close()


def un_tar(file_name):
    '''untar zip file'''
    root = 'data'
    tar = tarfile.open(file_name)
    names = tar.getnames()
    if os.path.isdir(root):
        pass
    else:
        os.mkdir(root)
    for name in names:
        tar.extract(name, root)
    tar.close()


def get_cinic10_data(batch_size):
    if not os.path.isfile('CINIC-10.tar'):
        print('Downloading Cinic10 dataset')
        url = "https://datashare.is.ed.ac.uk/bitstream/handle/10283/3192/CINIC-10.tar.gz"
        path = ''
        wget.download(url, path)
        un_gz("CINIC-10.tar.gz")
        print('Unziping the dataset')
        un_tar("CINIC-10.tar")
        print('Unzip completed')
    else:
        if not os.path.exists('./data'):
            un_tar("CINIC-10.tar")
    print('File is already downloaded and unziped')
    train_folder = './data/train'
    test_folder = './data/test'
    val_folder = './data/valid'
    composed_transforms = get_transforms('cinic10')
    composed_transforms = composed_transforms['train']
    classes = get_classes('cinic10')

    train_data = ImageFolder(root=train_folder, transform=composed_transforms)
    test_data = ImageFolder(root=test_folder, transform=composed_transforms)
    val_data = ImageFolder(root=val_folder, transform=composed_transforms)

    # Create dataloaders for the Train and Test datasets
    train_dataloader = DataLoader(train_data, shuffle= True, batch_size=batch_size)
    test_dataloader = DataLoader(test_data, shuffle= False, batch_size=batch_size)
    val_dataloader = DataLoader(val_data, shuffle = False, batch_size=batch_size)

    return train_dataloader, test_dataloader, val_dataloader, classes


def get_flower_data(batch_size):
    data_transform = get_transforms('flower')
    classes = get_classes('flower')
    data_path = './data/flower_photos'
    if not os.path.isfile('./data/flower_photos.tgz'):
        print('Downloading Flower dataset')
        url = 'https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz'
        path = './data'
        wget.download(url, path)
        file_path = os.path.join(path, "flower_photos.tgz")
        un_tar(file_path)
        print('Unzip completed')
    else:
        if not os.path.exists(data_path):
            un_tar("flower_photos.tgz")
    print('File is already downloaded and unziped')
    if not (os.path.isfile('flower_train_dataloader.pth') and os.path.isfile('flower_val_dataloader.pth') and
            os.path.isfile('flower_val_dataloader.pth')):

        train_images_path, train_images_label, val_images_path, val_images_label, test_images_path, \
            test_images_label = read_split_data(
            data_path)
        torch.save(test_images_path, 'test_image.pth')
        torch.save(test_images_label, 'test_label.pth')

        # Training set
        train_dataset = MyDataSet(images_path=train_images_path,
                                  images_class=train_images_label,
                                  transform=data_transform["train"])

        # Validation set
        val_dataset = MyDataSet(images_path=val_images_path,
                                images_class=val_images_label,
                                transform=data_transform["val"])

        # Test set
        test_dataset = MyDataSet(images_path=test_images_path,
                                 images_class=test_images_label,
                                 transform=data_transform["test"])
        nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])  # number of workers
        print('Using {} dataloader workers every process'.format(nw))
        train_dataloader = torch.utils.data.DataLoader(train_dataset,
                                                       batch_size=batch_size,
                                                       shuffle=True,
                                                       pin_memory=True,
                                                       num_workers=nw,
                                                       collate_fn=train_dataset.collate_fn)

        val_dataloader = torch.utils.data.DataLoader(val_dataset,
                                                     batch_size=batch_size,
                                                     shuffle=False,
                                                     pin_memory=True,
                                                     num_workers=nw,
                                                     collate_fn=val_dataset.collate_fn)
        test_dataloader = torch.utils.data.DataLoader(test_dataset,
                                                      batch_size=batch_size,
                                                      shuffle=False,
                                                      pin_memory=True,
                                                      num_workers=nw,
                                                      collate_fn=val_dataset.collate_fn)
        torch.save(train_dataloader, 'flower_train_dataloader.pth')
        torch.save(val_dataloader, 'flower_val_dataloader.pth')
        torch.save(test_dataloader, 'flower_test_dataloader.pth')
    else:
        train_dataloader = torch.load('flower_train_dataloader.pth')
        test_dataloader = torch.load('flower_val_dataloader.pth')
        val_dataloader = torch.load('flower_test_dataloader.pth')

    return train_dataloader, test_dataloader, val_dataloader, classes


def get_fashionmnist_data(batch_size):
    generator = torch.Generator()
    generator.manual_seed(0)
    composed_transforms = get_transforms('fashionmnist')
    composed_transforms = composed_transforms['train']

    classes = get_classes('fashionmnist')
    training_data = datasets.FashionMNIST(
        root="data",
        train=True,
        download=True,
        transform=composed_transforms,
    )
    test_data = datasets.FashionMNIST(
        root="data",
        train=False,
        download=True,
        transform=composed_transforms,
    )
    test_set, val_set = torch.utils.data.random_split(test_data, [0.5, 0.5], generator=generator)

    # Create data loaders.
    train_dataloader = DataLoader(training_data, batch_size=batch_size)
    test_dataloader = DataLoader(test_set, batch_size=batch_size)
    val_dataloader = DataLoader(val_set, batch_size=batch_size)

    return train_dataloader, test_dataloader, val_dataloader, classes


def get_data_set(dataset, batch_size) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    if dataset == 'fashionmnist':
        return get_fashionmnist_data(batch_size)
    elif dataset == 'cifar10':
        return get_cifar10_data(batch_size)
    elif dataset == 'cinic10':
        return get_cinic10_data(batch_size)
    elif dataset == 'flower':
        return get_flower_data(batch_size)
    else:
        print(f'{BColors.WARNING} Data set {dataset} is not recognized. '\
                + f'Using cifar10 {BColors.ENDC}')
        return get_cifar10_data(batch_size)

