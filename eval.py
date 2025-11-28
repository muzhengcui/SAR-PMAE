import argparse
import os

import torch
import torchvision
import torchvision.transforms as transforms
from tqdm import tqdm
from nets import nets_factory

parser = argparse.ArgumentParser()
parser.add_argument(
    '--dataset',
    default='pi/untargeted/mim/mstar/adversarial_samples',
    type=str,
    help='dataset name'
)
parser.add_argument(
    '--model',
    default='resnext50_32x4d',
    type=str,
    help='model architecture'
)
parser.add_argument(
    '--checkpoint',
    default='work_dirs/mstar/resnext50_32x4d/model_best.pth',
    type=str,
    help='path to checkpoint'
)
parser.add_argument(
    '--batch_size',
    default=32,
    type=int,
    help='mini-batch size'
)

def eval(args):
    val_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((128, 128)),
        transforms.ToTensor()
        # transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    valset = torchvision.datasets.ImageFolder(root=args.dataset, transform=val_transform)
    valloader = torch.utils.data.DataLoader(valset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    num_classes = len(valset.classes)

    model = nets_factory(args.model, num_classes)
    print('Loading checkpoint from {}'.format(args.checkpoint))
    checkpoint = torch.load(args.checkpoint)
    epoch = checkpoint['epoch']
    model.load_state_dict(checkpoint['state_dict'])
    print('Successfully loaded checkpoint in {} (epoch {})'.format(args.checkpoint, epoch))

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    print('Evaluating...')
    with torch.no_grad():
        failure_count = 0
        total = 0
        for data in tqdm(valloader):
            images, labels = data
            images = images.to(device)
            labels = labels.to(device)
            out = model(images)
            _, prediction = torch.max(out, 1)
            total += labels.size(0)
            failure_count += (prediction == labels).sum().item()

        attack_success_rate = (total - failure_count) / total * 100
        prediction_accuracy = 100-attack_success_rate
    print('The attack success rate is {:.4f}%'.format(attack_success_rate))
    print('The prediction accuracy is {:.4f}%'.format(prediction_accuracy))

if __name__ == '__main__':
    args = parser.parse_args()
    eval(args)
