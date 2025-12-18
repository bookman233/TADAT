from __future__ import print_function
import os
import copy
import torch
import logging
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch.optim as optim
from torchvision.transforms import v2
from models.wideresnet import *
from models.resnet import *
from at_bsl_loss import pgd_loss, pgd_loss_GAT_LT_CWC, pgd_loss_GAT_LT_CWC_LS
from datasets.builder import build_datasets
from datasets.loader.build_loader import build_dataloader
logger = logging.getLogger('logger')


parser = argparse.ArgumentParser(description='PyTorch CIFAR AT-BSL Adversarial Training')
parser.add_argument('--batch-size', type=int, default=128, help='input batch size for training (default: 128)')
parser.add_argument('--epochs', type=int, default=100, help='number of epochs to train')
parser.add_argument('--weight-decay', default=5e-4, type=float)
parser.add_argument('--lr', type=float, default=0.1, help='learning rate')
parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum')
parser.add_argument('--epsilon', default=8./255., help='perturbation')
parser.add_argument('--num-steps', type=int, default=10, help='perturb number of steps')
parser.add_argument('--step-size', default=2./255., help='perturb step size')
parser.add_argument('--seed', type=int, default=1, help='random seed (default: 1)')

parser.add_argument('--out-dir', default='Results/Train', type=str, help='Output directory')
parser.add_argument('--CK_save', default=0, type=int, help='save frequency')

parser.add_argument('--eta', default=2.0, type=float, help='Hyperparameter for Guided loss')
parser.add_argument('--lamda', default=0.2, type=float, help='Hyperparameter for MSE loss')
parser.add_argument('--LS', default=0.95, type=float)
parser.add_argument('--EMA_Alpha', default=0.9, type=float)
args = parser.parse_args()

model_dir = f'TAD_Eta_{args.eta}_lam_{args.lamda}_LS_{args.LS}_EMA_{args.EMA_Alpha}'
output_path = os.path.join(args.out_dir, model_dir)
if not os.path.exists(output_path):
    os.makedirs(output_path)
logfile = os.path.join(output_path, f'train_info.log')
if os.path.exists(logfile):
    os.remove(logfile)
logging.basicConfig(
    format='[%(asctime)s] - %(message)s',
    datefmt='%Y/%m/%d %H:%M:%S',
    level=logging.INFO,
    filename=os.path.join(output_path, f'train_info.log'))

if not os.path.exists(f'{output_path}/logs'):
    os.mkdir(f'{output_path}/logs')

logger.info(args)
use_cuda = torch.cuda.is_available()
torch.manual_seed(args.seed)
device = torch.device("cuda" if use_cuda else "cpu")

# setup data loader
transform_aug = [v2.RandAugment(2,8)]
transform_train = v2.Compose([
    v2.ToTensor(),
    v2.RandAugment(2,8),
    v2.RandomCrop(32, padding=4),
    v2.RandomHorizontalFlip(),
])
transform_test = v2.Compose([v2.ToTensor(),])

num_classes = 10
trainset, samples_per_cls = build_datasets(name='CIFAR10', mode='train', num_classes=num_classes, imbalance_ratio=0.02, root='data', transform=transform_train)
testset, _ = build_datasets(name='CIFAR10', mode='test', num_classes=num_classes, root='data', transform=transform_test)
train_loader = build_dataloader(trainset, imgs_per_gpu=args.batch_size, dist=False, shuffle=True)
test_loader = build_dataloader(testset, imgs_per_gpu=args.batch_size, dist=False, shuffle=False)

class CW_log():
    def __init__(self, class_num = num_classes, samples_per_cls=None) -> None:
        self.N = 0 
        self.robust_acc = 0
        self.clean_acc = 0
        self.cw_robust = torch.zeros(class_num).cuda()
        self.cw_clean = torch.zeros(class_num).cuda()
        self.samples_per_cls = samples_per_cls
        self.losslog = torch.zeros(6).cuda()
        self.class_num = class_num
        self.count = 0
        self.counter = 0
    
    def update_clean(self, output, y):
        self.N += len(output)
        pred = output.max(1)[1]
        correct = pred == y
        self.clean_acc += correct.sum()

        for i, c in enumerate(y):
            if correct[i]:
                self.cw_clean[c] += 1
    
    def update_robust(self, output, y):
        pred = output.max(1)[1]
        correct = pred == y
        self.robust_acc += correct.sum()

        for i, c in enumerate(y):
            if correct[i]:
                self.cw_robust[c] += 1
    
    def update_loss(self, new_loss):
        if self.count <= 5:
            self.losslog[self.count] += new_loss
            self.count += 1
        else:
            self.count = 0
            self.losslog[self.count] += new_loss
            self.count += 1
        self.counter += 1
    
    def result(self):
        N = self.N
        m = self.class_num
        clean_accuracy_per_class = self.cw_clean / torch.tensor(self.samples_per_cls).float().cuda()
        robust_accuracy_per_class = self.cw_robust / torch.tensor(self.samples_per_cls).float().cuda()
        return self.clean_acc / N, self.robust_acc / N, clean_accuracy_per_class, robust_accuracy_per_class


class EMA(object):
    def __init__(self, model, alpha=0.999, buffer_ema=True):
        self.step = 0
        self.model = copy.deepcopy(model)
        self.alpha = alpha
        self.buffer_ema = buffer_ema
        self.shadow = self.get_model_state()
        self.backup = {}
        self.param_keys = [k for k, _ in self.model.named_parameters()]
        self.buffer_keys = [k for k, _ in self.model.named_buffers()]

    def update_params(self, model):
        decay = min(self.alpha, (self.step + 1) / (self.step + 10))
        state = model.state_dict()
        for name in self.param_keys:
            self.shadow[name].copy_(decay * self.shadow[name] + (1 - decay) * state[name])
        for name in self.buffer_keys:
            if self.buffer_ema:
                self.shadow[name].copy_(decay * self.shadow[name] + (1 - decay) * state[name])
            else:
                self.shadow[name].copy_(state[name])
        self.step += 1

    def update_params_TDD(self, model, alpha_t):
        state = model.state_dict()
        for name in self.param_keys:
            self.shadow[name].copy_(alpha_t * self.shadow[name] + (1 - alpha_t) * state[name])
        for name in self.buffer_keys:
            if self.buffer_ema:
                self.shadow[name].copy_(alpha_t * self.shadow[name] + (1 - alpha_t) * state[name])
            else:
                self.shadow[name].copy_(state[name])
        self.step += 1

    def apply_shadow(self):
        self.backup = self.get_model_state()
        self.model.load_state_dict(self.shadow)

    def restore(self):
        self.model.load_state_dict(self.backup)

    def get_model_state(self):
        return {k: v.clone().detach() for k, v in self.model.state_dict().items()}


def cw_ema_alpha(acc_per_class, EMA_Alpha, samples_per_cls=None):
    acc_per_class = acc_per_class.detach()
    A_min = acc_per_class.min()
    A_max = acc_per_class.max()
    eps = 1e-6

    acc_norm = (acc_per_class - A_min) / (A_max - A_min + eps)
    alpha_k = EMA_Alpha + (1.0 - EMA_Alpha) * acc_norm

    alpha_t = alpha_k.mean().item()
    return alpha_t


def train(args, model, teacher_model, device, train_loader, optimizer, scheduler):
    train_loss = 0
    train_acc = 0
    train_n = 0
    train_logger = CW_log(class_num=num_classes, samples_per_cls=samples_per_cls)

    for _, (x, y) in enumerate(tqdm(train_loader, ncols=80)):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        # calculate robust loss
        loss, x_init, x_adv = pgd_loss(model, x, y, samples_per_cls, optimizer, step_size=args.step_size, epsilon=args.epsilon, perturb_steps=args.num_steps)

        loss_fn = torch.nn.MSELoss(reduction='mean')
        output = model(x_init)
        output_adv = model(x_adv)
        loss = loss + args.lamda * loss_fn(output.float(), output_adv.float())

        loss.backward()
        optimizer.step()
        scheduler.step()

        output = model(x_init)
        output_adv = model(x_adv)

        train_loss = train_loss + loss.item() * y.size(0)
        train_acc += (output_adv.max(1)[1] == y).sum().item()
        train_n += y.size(0)

        train_logger.update_robust(output_adv, y)
        train_logger.update_clean(output, y)

        _, _, cacc, _ = train_logger.result()
    
        alpha_t = cw_ema_alpha(cacc, args.EMA_Alpha, samples_per_cls)
        teacher_model.update_params_TDD(model, alpha_t)
        teacher_model.apply_shadow()

    lr = scheduler.get_lr()[0]
    return teacher_model, lr, train_loss / train_n, train_acc / train_n, train_logger.result()


def train_TD_CWR(args, model, teacher_model, device, train_loader, optimizer, scheduler, samples_per_cls, CW_Clean):
    train_loss = 0
    train_acc = 0
    train_n = 0
    train_logger = CW_log(class_num=num_classes, samples_per_cls=samples_per_cls)

    loss_fn = torch.nn.MSELoss(reduction='mean')

    total_samples = sum(samples_per_cls)
    class_freq = torch.tensor([count / total_samples for count in samples_per_cls]).to(device)

    for _, (x, y) in enumerate(tqdm(train_loader, ncols=80)):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        if args.LS == 1.0:
            loss, x_init, x_adv = pgd_loss_GAT_LT_CWC(model, x, y, samples_per_cls, CW_Clean, optimizer, args.eta, step_size=args.step_size, epsilon=args.epsilon, perturb_steps=args.num_steps)
        else:
            loss, x_init, x_adv = pgd_loss_GAT_LT_CWC_LS(model, x, y, samples_per_cls, CW_Clean, optimizer, args.LS, args.eta, step_size=args.step_size, epsilon=args.epsilon, perturb_steps=args.num_steps)

        output = model(x_init)
        output_adv = model(x_adv)

        for i in range(num_classes):
            class_indices = (y == i).nonzero().squeeze()
            if class_indices.numel() > 0:
                C_output = output[class_indices]
                R_output = output_adv[class_indices]
                ClassRegLoss = loss_fn(C_output, R_output)
                dynamic_weight = (1 - class_freq[i]) * (1 - CW_Clean[i])
                loss += args.lamda * dynamic_weight * ClassRegLoss
        loss += args.lamda * loss_fn(output.float(), output_adv.float())

        loss.backward()
        optimizer.step()
        scheduler.step()

        train_loss += loss.item() * y.size(0)
        train_acc += (output_adv.max(1)[1] == y).sum().item()
        train_n += y.size(0)

        train_logger.update_robust(output_adv, y)
        train_logger.update_clean(output, y)

        _, _, cacc, _ = train_logger.result()
        alpha_t = cw_ema_alpha(cacc, args.EMA_Alpha, samples_per_cls)
        teacher_model.update_params_TDD(model, alpha_t)
        teacher_model.apply_shadow()

    lr = scheduler.get_lr()[0]
    return teacher_model, lr, train_loss / train_n, train_acc / train_n, train_logger.result()


def main():
    cw_data = []
    test_cw_data = []

    model = ResNet18(num_classes=num_classes).to(device)
    model.train()
    teacher_model = EMA(model)

    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    decay_arr = [0, 90, 95, 100]

    lr_steps = decay_arr[3] * len(train_loader)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[lr_steps * decay_arr[1]/decay_arr[3], lr_steps * decay_arr[2] / decay_arr[3]], gamma=0.1)

    best_rob = 0
    for epoch in range(1, args.epochs + 1):
        teacher_model.model.eval()
        # adversarial training
        if epoch < 2:
            teacher_model, lr, tloss, tacc, train_log = train(args, model, teacher_model, device, train_loader, optimizer, scheduler)
        else:
            CW_Clean = train_log[2]
            teacher_model, lr, tloss, tacc, train_log = train_TD_CWR(args, model, teacher_model, device, train_loader, optimizer, scheduler, samples_per_cls, CW_Clean)

        # evaluation
        if epoch >= args.CK_save:
            model_test = ResNet18(num_classes=num_classes).to(device)
            model_test.load_state_dict(teacher_model.model.state_dict())
            model_test.float()
            model_test.eval()

            test_logger = CW_log(class_num=num_classes, samples_per_cls=[len(testset) // num_classes] * num_classes) 
            # clean accuracy
            model_test.eval()
            with torch.no_grad():
                for x_test, y_test in test_loader:
                    x_test, y_test = x_test.to(device), y_test.to(device)
                    out_clean = model_test(x_test)
                    test_logger.update_clean(out_clean, y_test)
            # adversarial accuracy (PGD)
            for x_test, y_test in test_loader:
                x_test, y_test = x_test.to(device), y_test.to(device)
                x_adv = x_test.detach()
                x_adv.requires_grad_()
                for _ in range(args.num_steps):
                    logits = model_test(x_adv)
                    loss = torch.nn.functional.cross_entropy(logits, y_test)
                    grad = torch.autograd.grad(loss, [x_adv])[0]
                    x_adv = x_adv + args.step_size * torch.sign(grad)
                    x_adv = torch.min(torch.max(x_adv, x_test - args.epsilon), x_test + args.epsilon)
                    x_adv = torch.clamp(x_adv, 0.0, 1.0)
                    x_adv = x_adv.detach()
                    x_adv.requires_grad_()
                out_adv = model_test(x_adv)
                test_logger.update_robust(out_adv, y_test)
            test_log = test_logger.result()
            acc = test_log[0]
            rob = test_log[1]

            logger.info('Epoch \t LR \t Train Loss \t Train Acc \t Clean Acc \t Robust Acc')
            logger.info('%d \t %.4f \t %.4f \t %.4f \t %.4f \t %.4f ', epoch, lr, tloss, tacc, acc, rob)

            cw_data.append(torch.stack([train_log[2], train_log[3]], dim=0))
            cw_tensor = torch.stack(cw_data, dim=0).cpu()
            cw_arr = cw_tensor.numpy()
            cw_arr_reshaped = cw_arr.reshape(cw_arr.shape[0], -1)
            report_arr = np.concatenate([cw_arr_reshaped], axis=1)
            df = pd.DataFrame(report_arr)
            df.to_csv(f'{output_path}/logs/report_log.csv')

            test_cw_data.append(torch.stack([test_log[2], test_log[3]], dim=0))
            test_cw_tensor = torch.stack(test_cw_data, dim=0).cpu()
            test_cw_arr = test_cw_tensor.numpy()
            test_cw_arr_reshaped = test_cw_arr.reshape(test_cw_arr.shape[0], -1)
            test_report_arr = np.concatenate([test_cw_arr_reshaped], axis=1)
            test_df = pd.DataFrame(test_report_arr)
            test_df.to_csv(f'{output_path}/logs/test_report_log.csv')

            if best_rob <= rob:
                best_rob = rob
                torch.save(model_test.state_dict(), os.path.join(output_path, 'best_model.pth'))
            torch.save(model_test.state_dict(), os.path.join(output_path, 'final_model.pth'))


if __name__ == '__main__':
    main()
