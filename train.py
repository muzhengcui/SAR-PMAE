import argparse
import os
import shutil
import time

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from tqdm import tqdm
from nets import nets_factory

os.environ['CUDA_VISIBLE_DEVICES'] = '0'

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, help='dataset name')
parser.add_argument('--model', default='googlenet', type=str, help='model architecture')
parser.add_argument('--pretrained', default='1', type=str, help='use pre-trained model')
parser.add_argument('--work_dir', default='work_dirs', type=str, help='path for saving ckp and fig')
parser.add_argument('--epoch', default=10, type=int, help='num of epochs')
parser.add_argument('--batch_size', default=32, type=int, help='mini-batch size')
parser.add_argument('--lr', default=1e-3, type=float, help='initial learning rate')

def train(args):
    train_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((128,128)),
        # transforms.RandomResizedCrop(224),
        # transforms.RandomAffine(degrees=15,scale=(0.8,1.5)),
        transforms.ToTensor()
        # transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((128,128)),
        # transforms.CenterCrop(224),
        transforms.ToTensor()
        # transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    dataset_dir = os.path.join('datasets', args.dataset)
    print('Loading dataset from {}'.format(dataset_dir))
    trainset = torchvision.datasets.ImageFolder(root=os.path.join(dataset_dir, 'train'), transform=train_transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    valset = torchvision.datasets.ImageFolder(root=os.path.join(dataset_dir, 'val'), transform=val_transform)
    valloader = torch.utils.data.DataLoader(valset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    num_classes = len(trainset.classes)
    print('{} classes detected\n'.format(num_classes))

    model = nets_factory(args.model, num_classes)
    if args.pretrained.lower() not in ['false', 'none', 'not', 'no', '0']:
        model.load_state_dict(torch.load('pretrained/{}.pth'.format(args.model)), strict=False)
        print('Using pre-trained {} model'.format(args.model))
    else:
        print('Not using pre-trained model')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Training on {}'.format(device))
    # multiGPU
    if torch.cuda.device_count()>1:
        print('We are using',torch.cuda.device_count(),'GPUs!')
        model = nn.DataParallel(model)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)

    Accuracy = []
    Loss = []
    Val_Accuracy = []
    best_val_acc = 0.
    best_epoch = 0
    # train
    since = time.time()
    for epoch in range(args.epoch):
        train_loss = 0.
        train_accuracy = 0.
        run_accuracy = 0.
        run_loss =0.
        total = 0.
        model.train()
        for i, data in enumerate(tqdm(trainloader)):
            images, labels = data
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outs = model(images)
            loss = criterion(outs, labels)
            loss.backward()
            optimizer.step()
            total += labels.size(0)
            run_loss += loss.item()
            _,prediction = torch.max(outs,1)
            run_accuracy += (prediction == labels).sum().item()
            if i % 20 == 19:
                tqdm.write('epoch {}, iter {}, train accuracy: {:.4f}%  loss: {:.4f}'.format(epoch+1, i+1, 100*run_accuracy/(labels.size(0)*20), run_loss/20))
                train_accuracy += run_accuracy
                train_loss += run_loss
                run_accuracy, run_loss = 0., 0.
        Loss.append(train_loss/total)
        Accuracy.append(100*train_accuracy/total)

        work_dir = os.path.join(args.work_dir, args.dataset, args.model)
        if not os.path.isdir(work_dir):
            os.makedirs(work_dir)
        # visual
        save_figs(
            epoch+1,
            Accuracy,
            'Avg. train accuracy',
            'Average trainset accuracy vs epochs',
            os.path.join(work_dir, 'train_accuracy_vs_epochs.png'))
        save_figs(
            epoch+1,
            Loss,
            'Current loss',
            'Average trainset loss vs epochs',
            os.path.join(work_dir, 'loss_vs_epochs.png'))

        # val
        acc = 0.
        model.eval()
        print('Evaluating...')
        with torch.no_grad():
            accuracy = 0.
            total =0
            for data in tqdm(valloader):
                images, labels = data
                images = images.to(device)
                labels = labels.to(device)
                out = model(images)
                _, prediction = torch.max(out, 1)
                total += labels.size(0)
                accuracy += (prediction == labels).sum().item()
                acc = 100.*accuracy/total
        print('epoch {}: The ValSet accuracy is {:.4f}% \n'.format(epoch+1, acc))
        Val_Accuracy.append(acc)

        # remember best acc and save checkpoint
        is_best = acc > best_val_acc
        best_val_acc = max(acc, best_val_acc)
        best_epoch = epoch + 1
        save_checkpoint({
            'epoch': epoch + 1,
            'state_dict': model.state_dict()}, is_best, work_dir)

        save_figs(
            epoch+1,
            Val_Accuracy,
            'Current val accuracy',
            'Average valset accuracy vs epochs',
            os.path.join(work_dir, 'val_accuracy_vs_epoch.png'))

        time_elapsed = time.time() - since
        print('Epoch {} complete in {:.0f}m {:.0f}s \n'.format(epoch+1, time_elapsed // 60, time_elapsed%60))
        print('Now the best val Acc is {:.4f}% in epoch {} \n'.format(best_val_acc, best_epoch))
    time_elapsed = time.time() - since
    print('Training complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed%60))

def save_checkpoint(state, is_best, ckp_dir):
    print('Saving model...')
    torch.save(state, os.path.join(ckp_dir, 'epoch_{}.pth'.format(state['epoch'])))
    if is_best:
        print('Find better model and saving it...')
        shutil.copyfile(os.path.join(ckp_dir, 'epoch_{}.pth'.format(state['epoch'])), os.path.join(ckp_dir, 'model_best.pth'))
    print('Saved!')

def save_figs(epoch, y, y_label, title, file):
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.plot(range(1, epoch+1), y)
    ax.set_title(title)
    ax.set_xlabel('Epoch')
    ax.set_ylabel(y_label)
    plt.savefig(file)
    plt.clf()
    plt.close()

if __name__ == '__main__':
    args = parser.parse_args()
    args.pretrained = '0'
    train(args)