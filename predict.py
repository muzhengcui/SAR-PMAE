import argparse
import os
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from nets import nets_factory

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((128,128)),
    transforms.ToTensor(),
    # transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def predict_directory(directory, label_file, model_arch, checkpoint_path, result_save=''):
    image_files = [f for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f)) and f.endswith(('jpg', 'jpeg', 'png'))]
    correct_predictions = 0  # 新增计数器

    for img_file in image_files:
        img_path = os.path.join(directory, img_file)
        correct_predictions += predict(img_path, label_file, model_arch, checkpoint_path, result_save)

    accuracy = 100.0 * correct_predictions / len(image_files)  # 计算准确率
    print(f"Prediction Accuracy: {accuracy:.2f}%")
    return accuracy

def predict(input, label_file, model_arch, checkpoint_path, result_save=''):
    classes = open(label_file).readlines()
    num_classes = len(classes)
    labels = []
    for line in classes:
        labels.append(line.split(',')[0])

    model = nets_factory(model_arch, num_classes)
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['state_dict'])
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    with torch.no_grad():
        img = Image.open(input)
        img = img.convert('RGB')
        img = transform(img)
        img = img.unsqueeze(0)
        img = img.to(device)
        out = model(img)
        prediction = labels[torch.max(out, 1)[1]]
        print('The prediction of {} is {}'.format(input, prediction))
        _, indices = torch.sort(out, descending=True)
        percentage = torch.nn.functional.softmax(out, dim=1)[0] * 100
        for index in indices[0]:
            print('Probability: {:.4f}% => [{}]'.format(percentage[index].item(), labels[index]))
        
    if result_save:
        loss = torch.nn.CrossEntropyLoss()
        with open(result_save, 'a') as f:
            # f.write(f"{input},{prediction},{percentage[indices[0][0]].item()}, {loss(out, torch.tensor([7]).to('cuda:0')).item()}\n")
            f.write(f"{prediction},{percentage[indices[0][0]].item()}\n")
        print('Result saved in {}'.format(result_save))

    # if os.path.basename(os.path.dirname(input)) == prediction:  # 如果预测与真实类别（目录名）匹配，则返回1
    if prediction == "zsu_23_4":
        return 1
    else:
        return 0

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--input',
        default='/home/sinan/Desktop/SAR-PMA/datasets/mstar/val/zsu_23_4',
        type=str,
        help='input image'
    )
    parser.add_argument(
        '--labels',
        default='datasets/mstar/classes.txt',
        type=str,
        help='file with class names'
    )
    parser.add_argument(
        '--model',
        default='wide_resnet50_2',
        type=str,
        help='model architecture'
    )
    parser.add_argument(
        '--checkpoint',
        default='work_dirs/mstar/wide_resnet50_2/model_best.pth',
        type=str,
        help='path to checkpoint'
    )
    # parser.add_argument(
    #     '--result_file',
    #     default='prediction_results.txt',
    #     type=str,
    #     help='file to save the prediction results'
    # )
    args = parser.parse_args()
    predict_directory(args.input, args.labels, args.model, args.checkpoint)  # 使用新的predict_directory函数