import argparse
import os
import torch
import torchvision
import torchvision.transforms as transforms
from tqdm import tqdm
from nets import nets_factory

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', default='pi/targeted/mim/mstar/adversarial_samples', type=str, help='dataset name')
parser.add_argument('--model', default='resnext50_32x4d', type=str, help='model architecture')
parser.add_argument('--checkpoint', default='work_dirs/mstar/resnext50_32x4d/model_best.pth', type=str, help='path to checkpoint')
parser.add_argument('--batch_size', default=32, type=int, help='mini-batch size')
parser.add_argument('--target_class', default=9, type=int, help='target class for attack')

def eval(args):
    val_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((128, 128)),
        transforms.ToTensor()
    ])
    valset = torchvision.datasets.ImageFolder(root=args.dataset, transform=val_transform)
    valloader = torch.utils.data.DataLoader(valset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    num_classes = len(valset.classes)

    model = nets_factory(args.model, num_classes)
    checkpoint = torch.load(args.checkpoint)
    epoch = checkpoint['epoch']
    model.load_state_dict(checkpoint['state_dict'])
    model.to(torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'))
    model.eval()

    device = next(model.parameters()).device
    target_class = args.target_class
    total_valid = 0
    targeted_success_count = 0

    with torch.no_grad():
        for data in tqdm(valloader):
            images, labels = data
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            mask = labels != target_class
            total_valid += mask.sum().item()
            targeted_success_count += ((preds == target_class) & mask).sum().item()

    if total_valid > 0:
        asr = targeted_success_count / total_valid * 100
        print("number of total_valid:",total_valid)
        print('The targeted attack success rate (to class {}) is {:.4f}%'.format(target_class, asr))
    else:
        print('No valid samples to evaluate targeted attack (all belong to target class {})'.format(target_class))

if __name__ == '__main__':
    args = parser.parse_args()
    eval(args)
