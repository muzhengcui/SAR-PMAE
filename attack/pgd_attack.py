import argparse
import os
from pathlib import Path
import torch
import torchvision
import numpy as np
import torch.optim as optim
from tqdm import tqdm
from torchvision import transforms
from PIL import Image

from nets import nets_factory
from phase_modulation import SARPointTargetModel
from loss import MisclassificationLoss, LpLoss
from target_extraction import watershed_segmentation, get_min_bounding_rect_center

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', default='mstar', type=str, help='dataset name')
parser.add_argument('--model', default='resnext50_32x4d', type=str, help='model architecture')
parser.add_argument('--checkpoints', default='work_dirs/mstar/resnext50_32x4d/model_best.pth', type=str, help='path for saving results')
parser.add_argument('--save_dir', default='adversarial_example', type=str, help='path for saving adv_contrib')
parser.add_argument('--iter', default=25, type=int, help='num of iterations')
parser.add_argument('--penalty', default=1, type=float, help='penal factor to balance loss_cls and loss_perturb')

class CustomImageFolder(torchvision.datasets.ImageFolder):
    def __getitem__(self, index):
        path, label = self.samples[index]
        image = self.loader(path)
        if self.transform is not None:
            image = self.transform(image)
        return image, label, path

def load_model_and_data():
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((128, 128)),
        transforms.ToTensor()
    ])
    dataset_dir = os.path.join('datasets', args.dataset)

    custom_class_to_idx = {'2s1': 0, 'bmp2': 1, 'brdm_2': 2, 'btr_60': 3, 'd7': 4, 'slicy': 5, 't62': 6, 't72': 7, 'zil131': 8, 'zsu_23_4': 9}
    dataset = CustomImageFolder(root=os.path.join(dataset_dir, 'val'), transform=transform)
    dataset.class_to_idx = custom_class_to_idx

    testloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)

    num_classes = len(dataset.classes)
    model = nets_factory(args.model, num_classes)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    if os.path.isfile(args.checkpoints):
        checkpoint = torch.load(args.checkpoints, map_location=device)
        if 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print('Loaded trained model from:', args.checkpoints)
    else:
        print('Trained model not found at:', args.checkpoints, ', using initialization')

    model.eval()

    return model, testloader

def attack(model, testloader, args):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    criterion_cls = MisclassificationLoss(mode='targeted')

    epsilon = np.pi / 2
    alpha = epsilon / args.iter

    save_dir = os.path.join(args.save_dir, args.dataset)
    clean_dir = os.path.join(save_dir, "clean_samples")
    adv_dir = os.path.join(save_dir, "adversarial_samples")
    perturb_dir = os.path.join(save_dir, "perturbations")

    for batch_idx, (image_tensor, label, image_path) in enumerate(tqdm(testloader, desc="PGD-angle Phase Attack")):
        image_tensor = image_tensor.to(device)
        label = label.to(device)

        image_np = image_tensor.squeeze().cpu().numpy() * 255
        image_np = image_np.astype(np.uint8)

        foreground_mask = watershed_segmentation(image_np)
        _, center = get_min_bounding_rect_center(foreground_mask)
        center_x, center_y = float(center[0] - 64), float(center[1] - 64)

        sar_model = SARPointTargetModel().to(device)
        with torch.no_grad():
            random_phase_angle = 2 * torch.pi * torch.rand_like(sar_model.block_phase.real)
            sar_model.block_phase.copy_(torch.exp(1j * random_phase_angle))

        with torch.no_grad():
            clean_pred = model(image_tensor)
            clean_label = torch.argmax(clean_pred, dim=1)
            original_phase = sar_model.block_phase.clone().detach()
            original_phase_angle = torch.angle(original_phase)

        delta_init = (torch.rand_like(original_phase_angle) - 0.5) * 2 * epsilon
        current_phase_angle = torch.remainder(original_phase_angle + delta_init, 2 * torch.pi)

        best_loss = -float('inf')

        for i in range(args.iter):
            current_phase_angle = current_phase_angle.detach().clone().requires_grad_(True)
 
            real = torch.cos(current_phase_angle)
            imag = torch.sin(current_phase_angle)
            block_phase = torch.complex(real, imag)

            perturbation = sar_model(center_x, center_y, block_phase=block_phase).float()
            adversarial_example = torch.clamp(image_tensor + 0.015 * perturbation, 0, 1)

            output = model(adversarial_example)
            target = torch.tensor([7], dtype=torch.long, device=label.device)
            loss = criterion_cls(output, true_labels=label, target_labels=target)
            # loss = criterion_cls(output, label)
            loss.backward()

            with torch.no_grad():
                step = alpha * current_phase_angle.grad.sign()
                current_phase_angle = current_phase_angle + step
                delta = current_phase_angle - original_phase_angle
                delta = torch.clamp(delta, -epsilon, epsilon)
                current_phase_angle = original_phase_angle + delta
                current_phase_angle = torch.remainder(current_phase_angle, 2 * torch.pi)

            if loss.item() > best_loss:
                best_loss = loss.item()
                best_adversarial_example = adversarial_example.clone()
                best_perturbation = perturbation.clone()

            tqdm.write(f"Image {batch_idx+1}, Iter {i+1}/{args.iter}, Loss: {loss.item():.4f}")

        image_filename = Path(image_path[0]).name
        class_name = Path(image_path[0]).parent.name

        os.makedirs(os.path.join(clean_dir, class_name), exist_ok=True)
        os.makedirs(os.path.join(adv_dir, class_name), exist_ok=True)
        os.makedirs(os.path.join(perturb_dir, class_name), exist_ok=True)

        clean_image = image_tensor.detach().squeeze().cpu().numpy()
        Image.fromarray((clean_image * 255).astype(np.uint8)).save(os.path.join(clean_dir, class_name, image_filename))

        adversarial_image = best_adversarial_example.detach().squeeze().cpu().numpy()
        Image.fromarray((adversarial_image * 255).astype(np.uint8)).save(os.path.join(adv_dir, class_name, image_filename))

        perturbation_image = best_perturbation.detach().squeeze().cpu().numpy()
        perturbation_image = (perturbation_image - perturbation_image.min()) / (perturbation_image.max() - perturbation_image.min() + 1e-8)
        Image.fromarray((perturbation_image * 255).astype(np.uint8)).save(os.path.join(perturb_dir, class_name, image_filename))

        print(f"Saved PGD-angle phase adversarial example for {image_filename}")

if __name__ == '__main__':
    args = parser.parse_args()
    model, testloader = load_model_and_data()
    attack(model, testloader, args)