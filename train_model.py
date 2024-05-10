#!/usr/bin/env python3
import argparse
import torch
from get_data import get_data_set, get_classes_transforms
from model import ViT, get_logreg_model
from tqdm import tqdm
from run_model import get_image_size
import wandb
import sys
import numpy as np

def train(train_dataloader,
          val_dataloader,
          device,
          optimizer,
          model,
          criterion,
          num_epochs,
          batch_size,
          save_path,
          project_name,
          pretrained=False):
    '''
    Function for training and validating
    '''
    wandb.init(project= project_name)
    wandb.watch_called = False
    config = wandb.config
    config.learning_rate = 0.001
    config.batch_size = batch_size
    config.epochs = num_epochs
    config.log_interval = 10
    wandb.watch(model, log = 'all')
    best_score = 0
    epoch_log = {}
    best_epoch = 'NA'
    best_model = 'NA'
    for epoch in range(num_epochs):
        running_loss = 0.0
        running_accurate = 0
        data_loader = tqdm(train_dataloader, file=sys.stdout)
        model.train()
        data_size = len(train_dataloader.dataset)

        for i, data in enumerate(data_loader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)
            optimizer.zero_grad()
            if pretrained:
                outputs = model(inputs).logits
            else:
                outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_accurate += torch.eq(torch.max(outputs, 1)[1], labels).sum()

            running_loss += loss.item()
            data_loader.desc = f'[tr. ep.  {epoch+1:>3}/{num_epochs}] '\
                + f'loss: {running_loss/(i+1):.3f}, '\
                + f'acc: {running_accurate/(batch_size*(i+1)):.3f}'
        train_acc = running_accurate/(batch_size*(data_size))
        train_loss = running_loss/(data_size)
        # Calculate validation score
        running_verification = 0
        loss_verification = 0
        data_loader = tqdm(val_dataloader, file=sys.stdout)
        model.eval()
        for i, data in enumerate(data_loader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)
            if pretrained:
                outputs = model(inputs).logits
            else:
                outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_verification += torch.eq(torch.max(outputs, 1)[1], labels).sum()
            loss_verification += loss.item()
            data_loader.desc = f'[val. ep. {epoch+1:>3}/{num_epochs}] '\
                + f'loss: {loss_verification/(i+1):.3f}, '\
                + f'acc: {running_verification/(batch_size*(i+1)):.3f}'
        val_acc = running_verification/(batch_size*(data_size))
        val_loss = loss_verification/(data_size)
        if val_acc > best_score:
            best_score = val_acc
            torch.save(model.state_dict(), save_path)
            best_model = model.state_dict()
            best_epoch = epoch
            print('Save weights for the model')

        epoch_log[epoch] = {'train_acc': train_acc, 'train_loss': train_loss,
         'val_acc': val_acc, 'val_loss': val_loss}

        wandb.log({'train_acc': train_acc, 'train_loss': train_loss,
         'val_acc': val_acc, 'val_loss': val_loss})
    modelname = 'best_model_epoch_' + str(best_epoch)
    wandb.log({'epoch_log': epoch_log, modelname: best_model})


def main():
    parser = argparse.ArgumentParser(description='Run a visual transformer in python')
    parser.add_argument('--patch-height', type=int, default=16, help='Patch height in pixels')
    parser.add_argument('--patch-width', type=int, default=16, help='Patch width in pixels')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size used')
    parser.add_argument('--dimensions', type=int, default=768, help='Number of dimensions to use')
    parser.add_argument('--path', type=str, default='./cifar_net.pth', help='Save location of net')
    parser.add_argument('--depth', type=int, default=12, help='Number of transformer blocks to use')
    parser.add_argument('--epochs', type=int, default=12, help='Number of epochs to run')
    parser.add_argument('--heads', type=int, default=12, help='number of heads for transformer')
    parser.add_argument('--process', type=str, default='train', help='Running process')
    parser.add_argument('--eval', action=argparse.BooleanOptionalAction, help='Use logistic regression')
    parser.add_argument('--emb-drop', type=float, default=0.0, help='Dropout in embedding')
    parser.add_argument('--logreg', action=argparse.BooleanOptionalAction, help='Use logistic regression')
    parser.add_argument('--dataset', type=str, default='cifar10', help='Specify data set to use')
    parser.add_argument('--continue-training', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--force-cpu', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--project', type=str, default='proj_cifar10', help='Specify project name to wandb')
    parser.add_argument('--img', type=str, default='./40410814_fba3837226_n.jpg', help='Give a image file')
    parser.add_argument('--query-id', type=int, default=48, help='query index for attention maps')
    parser.add_argument('--pretrained', type=bool, default=False)
    args = parser.parse_args()

    # Get cpu, gpu or mps device for training.
    device = (
        'cuda'
        if torch.cuda.is_available()
        else 'mps'
        if torch.backends.mps.is_available()
        else 'cpu'
    )
    if args.force_cpu == True:
        device='cpu'

    train_dataloader, test_dataloader, val_dataloader, classes = get_data_set(args.dataset, args.batch_size)
    image_height, image_width, image_channels = get_image_size(test_dataloader)

    image_size = (image_height, image_width, image_channels)
    patch_size = (args.patch_height, args.patch_width)
    n_classes = len(classes)

    if args.logreg:
        print(args.logreg)
        model = get_logreg_model(image_size,
                       patch_size,
                       args.dimensions,
                       args.depth,
                       emb_drop=0.0,
                       heads=args.heads,
                       num_classes=n_classes)
    else:
        print('vit', args.logreg)
        model = ViT(image_size,
                  patch_size,
                  args.dimensions,
                  args.depth,
                  heads = args.heads,
                  num_classes=n_classes)

    if args.continue_training:
        model.load_state_dict(torch.load(args.path))

    model.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=3e-4, momentum=0.9)
    train(train_dataloader,
          val_dataloader,
          device,
          optimizer,
          model,
          criterion,
          args.epochs,
          args.batch_size,
          args.path,
          args.project,
          pretrained=args.pretrained)
    print('Finished Training')
    model.load_state_dict(torch.load(args.path))


if __name__ == '__main__':
    main()
