import torch
import numpy as np
import torch.nn.functional as F
from torch.autograd import Variable


def clamp(X, lower_limit, upper_limit):
    return torch.max(torch.min(X, upper_limit), lower_limit)


def BSL(labels, logits, sample_per_class):
    spc = torch.tensor(sample_per_class).type_as(logits)
    spc = spc.unsqueeze(0).expand(logits.shape[0], -1)
    logits = logits + spc.log()
    loss = F.cross_entropy(input=logits, target=labels)
    return loss


def BSL_LS(labels, logits, sample_per_class, LS):
    spc = torch.tensor(sample_per_class).type_as(logits)
    spc = spc.unsqueeze(0).expand(logits.shape[0], -1)
    logits = logits + spc.log()
    loss = F.cross_entropy(input=logits, target=labels, label_smoothing=(1.0-LS))
    return loss


def pgd_loss(model, x, y, samples_per_cls, optimizer, step_size=0.003, epsilon=0.031, perturb_steps=10):
    model.eval()
    x_adv = x.detach() + 0.001 * torch.randn(x.shape).cuda().detach()
    x_init = x_adv.clone()
    for _ in range(perturb_steps):
        x_adv.requires_grad_()
        with torch.enable_grad():
            loss_ce = F.cross_entropy(model(x_adv), y)
        grad = torch.autograd.grad(loss_ce, [x_adv])[0]
        x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
        x_adv = torch.min(torch.max(x_adv, x - epsilon), x + epsilon)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)
    
    model.train()
    x_adv = Variable(torch.clamp(x_adv, 0.0, 1.0), requires_grad=False)
    optimizer.zero_grad()

    loss = BSL(y, model(x_adv), samples_per_cls)
    return loss, x_init, x_adv


def pgd_loss_LAW(model, x, y, samples_per_cls, optimizer, step_size=0.003, epsilon=0.031, perturb_steps=10):
    model.eval()
    x_adv = x.detach() + 0.001 * torch.randn(x.shape).cuda().detach()
    x_init = x_adv.clone()
    for _ in range(perturb_steps):
        x_adv.requires_grad_()
        output_ce, _ = model(x_adv)
        with torch.enable_grad():
            loss_ce = F.cross_entropy(output_ce, y)
        grad = torch.autograd.grad(loss_ce, [x_adv])[0]
        x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
        x_adv = torch.min(torch.max(x_adv, x - epsilon), x + epsilon)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)
    
    model.train()
    x_adv = Variable(torch.clamp(x_adv, 0.0, 1.0), requires_grad=False)
    optimizer.zero_grad()

    output_BSL, _ = model(x_adv)
    loss = BSL(y, output_BSL, samples_per_cls)
    return loss, x_init, x_adv


def pgd_loss_Rand_En(model, x, y, samples_per_cls, optimizer, step_size=0.003, epsilon=0.031, perturb_steps=10):
    model.eval()
    x_adv = x.detach() + 0.001 * torch.randn(x.shape).cuda().detach()
    x_init = x_adv.clone()
    for _ in range(perturb_steps):
        x_adv.requires_grad_()
        x_adv = x_adv + 0.001 * torch.randn(x.shape).cuda().detach()
        with torch.enable_grad():
            loss_ce = F.cross_entropy(model(x_adv), y)
        grad = torch.autograd.grad(loss_ce, [x_adv])[0]
        x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
        x_adv = torch.min(torch.max(x_adv, x - epsilon), x + epsilon)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)
    
    model.train()
    x_adv = Variable(torch.clamp(x_adv, 0.0, 1.0), requires_grad=False)
    optimizer.zero_grad()

    loss = BSL(y, model(x_adv), samples_per_cls)
    return loss, x_init, x_adv


def pgd_loss_LS(model, x, y, samples_per_cls, optimizer, LS, num_classes, step_size=0.003, epsilon=0.031, perturb_steps=10):
    model.eval()
    x_adv = x.detach() + 0.001 * torch.randn(x.shape).cuda().detach()
    x_init = x_adv.clone()
    for _ in range(perturb_steps):
        x_adv.requires_grad_()
        with torch.enable_grad():
            loss_ce = F.cross_entropy(model(x_adv), y, label_smoothing=(1.0-LS))
        grad = torch.autograd.grad(loss_ce, [x_adv])[0]
        x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
        x_adv = torch.min(torch.max(x_adv, x - epsilon), x + epsilon)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)
    
    model.train()
    x_adv = Variable(torch.clamp(x_adv, 0.0, 1.0), requires_grad=False)
    optimizer.zero_grad()

    loss = BSL_LS(y, model(x_adv), samples_per_cls, LS)
    return loss, x_init, x_adv


def normal_loss(model, x, y, samples_per_cls, optimizer):  
    model.train()
    optimizer.zero_grad()
    loss = BSL(y, model(x), samples_per_cls)
    return loss

def normal_loss_LS(model, x, y, samples_per_cls, optimizer, LS): 
    model.train()
    optimizer.zero_grad()
    loss = BSL_LS(y, model(x), samples_per_cls, LS)
    return loss


def pgd_loss_GAT(model, x, y, samples_per_cls, optimizer, eta, step_size=0.003, epsilon=0.031, perturb_steps=10):
    model.eval()
    x_adv = x.detach() + 0.001 * torch.randn(x.shape).cuda().detach()
    x_init = x_adv.clone()
    output = model(x)
    output_GA = model(x_init)

    for _ in range(perturb_steps):
        x_adv.requires_grad_()
        with torch.enable_grad():
            loss_ce = F.cross_entropy(model(x_adv), y) + eta * (((output - output_GA)**2.0).sum(1)).mean(0)
        grad = torch.autograd.grad(loss_ce, [x_adv])[0]
        x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
        x_adv = torch.min(torch.max(x_adv, x - epsilon), x + epsilon)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)
        output = model(x)
        output_GA = model(x_adv)
    
    model.train()
    x_adv = Variable(torch.clamp(x_adv, 0.0, 1.0), requires_grad=False)
    optimizer.zero_grad()
    loss = BSL(y, model(x_adv), samples_per_cls)
    return loss, x_init, x_adv


def pgd_loss_GAT_LS(model, x, y, samples_per_cls, optimizer, LS, eta, step_size=0.003, epsilon=0.031, perturb_steps=10):
    model.eval()
    
    x_adv = x.detach() + 0.001 * torch.randn(x.shape).cuda().detach()
    x_init = x_adv.clone()

    output = model(x)
    output_GA = model(x_init)

    for _ in range(perturb_steps):
        x_adv.requires_grad_()
        with torch.enable_grad():
            loss_ce = F.cross_entropy(model(x_adv), y, label_smoothing=(1.0-LS)) + eta * (((output - output_GA)**2.0).sum(1)).mean(0)
        grad = torch.autograd.grad(loss_ce, [x_adv])[0]
        x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
        x_adv = torch.min(torch.max(x_adv, x - epsilon), x + epsilon)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)
        output = model(x)
        output_GA = model(x_adv)
    
    model.train()
    x_adv = Variable(torch.clamp(x_adv, 0.0, 1.0), requires_grad=False)
    optimizer.zero_grad()
    loss = BSL_LS(y, model(x_adv), samples_per_cls, LS)
    return loss, x_init, x_adv


def pgd_loss_GAT_LT_CWC_LS(model, x, y, samples_per_cls, CW_Clean, optimizer, LS, eta, step_size=0.003, epsilon=0.031, perturb_steps=10, gamma=1.0):
    model.eval()
    x_adv = x.detach() + 0.001 * torch.randn(x.shape).cuda().detach()
    x_adv = torch.clamp(x_adv, 0.0, 1.0)
    x_init = x_adv.clone()

    # 类别频率敏感权重（长尾）
    cls_freq = torch.tensor(samples_per_cls).float().cuda()
    freq_weights = (cls_freq.mean() / cls_freq[y]) ** gamma  # shape=[batch_size]

    # 类别干净精度权重 (Class-wise Clean Accuracy)
    clean_weights = torch.tensor([CW_Clean[i] for i in y]).float().cuda()  # shape=[batch_size]

    # 综合权重（频率 × 干净精度，精度低的类别增强其权重）
    combined_weights = freq_weights * (1.0 - clean_weights)
    combined_weights = combined_weights.view(-1, 1)
    output_clean = model(x).detach()

    for _ in range(perturb_steps):
        x_adv.requires_grad_()
        with torch.enable_grad():
            output_adv = model(x_adv)
            loss_ce = F.cross_entropy(output_adv, y, label_smoothing=(1.0-LS))
            inconsistency = ((output_clean - output_adv)**2.0).sum(1, keepdim=True)
            # 用干净精度动态调整一致性惩罚
            weighted_inconsistency = (combined_weights * inconsistency).mean()
            loss_total = loss_ce + eta * weighted_inconsistency

        grad = torch.autograd.grad(loss_total, [x_adv])[0]
        x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
        x_adv = torch.min(torch.max(x_adv, x - epsilon), x + epsilon)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)

    model.train()
    x_adv = Variable(torch.clamp(x_adv, 0.0, 1.0), requires_grad=False)
    optimizer.zero_grad()
    loss = BSL_LS(y, model(x_adv), samples_per_cls, LS)
    return loss, x_init, x_adv


def pgd_loss_GAT_LT_CWC(model, x, y, samples_per_cls, CW_Clean, optimizer, eta, step_size=0.003, epsilon=0.031, perturb_steps=10, gamma=1.0):
    model.eval()
    x_adv = x.detach() + 0.001 * torch.randn(x.shape).cuda().detach()
    x_adv = torch.clamp(x_adv, 0.0, 1.0)
    x_init = x_adv.clone()

    # 类别频率敏感权重（长尾）
    cls_freq = torch.tensor(samples_per_cls).float().cuda()
    freq_weights = (cls_freq.mean() / cls_freq[y]) ** gamma  # shape=[batch_size]

    # 类别干净精度权重 (Class-wise Clean Accuracy)
    clean_weights = torch.tensor([CW_Clean[i] for i in y]).float().cuda()  # shape=[batch_size]

    # 综合权重（频率 × 干净精度，精度低的类别增强其权重）
    combined_weights = freq_weights * (1.0 - clean_weights)
    combined_weights = combined_weights.view(-1, 1)

    output_clean = model(x).detach()

    for _ in range(perturb_steps):
        x_adv.requires_grad_()
        with torch.enable_grad():
            output_adv = model(x_adv)
            loss_ce = F.cross_entropy(output_adv, y)
            inconsistency = ((output_clean - output_adv)**2.0).sum(1, keepdim=True)
            # 用干净精度动态调整一致性惩罚
            weighted_inconsistency = (combined_weights * inconsistency).mean()
            loss_total = loss_ce + eta * weighted_inconsistency

        grad = torch.autograd.grad(loss_total, [x_adv])[0]
        x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
        x_adv = torch.min(torch.max(x_adv, x - epsilon), x + epsilon)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)

    model.train()
    x_adv = Variable(torch.clamp(x_adv, 0.0, 1.0), requires_grad=False)
    optimizer.zero_grad()
    loss = BSL(y, model(x_adv), samples_per_cls)
    return loss, x_init, x_adv


def pgd_loss_GAT_LT_CWC_KL_LS(model, x, y, samples_per_cls, CW_Clean, optimizer, LS, eta, step_size=0.003, epsilon=0.031, perturb_steps=10, gamma=1.0):
    model.eval()
    x_adv = x.detach() + 0.001 * torch.randn(x.shape).cuda().detach()
    x_adv = torch.clamp(x_adv, 0.0, 1.0)
    x_init = x_adv.clone()

    # 类别频率敏感权重（长尾）
    cls_freq = torch.tensor(samples_per_cls).float().cuda()
    freq_weights = (cls_freq.mean() / cls_freq[y]) ** gamma  # shape=[batch_size]

    # 类别干净精度权重 (Class-wise Clean Accuracy)
    clean_weights = torch.tensor([CW_Clean[i] for i in y]).float().cuda()  # shape=[batch_size]

    # 综合权重（频率 × 干净精度，精度低的类别增强其权重）
    combined_weights = freq_weights * (1.0 - clean_weights)
    combined_weights = combined_weights.view(-1, 1)
    output_clean = model(x).detach()

    for _ in range(perturb_steps):
        x_adv.requires_grad_()
        with torch.enable_grad():
            output_adv = model(x_adv)
            loss_ce = F.cross_entropy(output_adv, y, label_smoothing=(1.0-LS))

            log_prob_clean = F.log_softmax(output_clean, dim=1)
            prob_adv = F.softmax(output_adv, dim=1)
            inconsistency = F.kl_div(log_prob_clean, prob_adv, reduction='batchmean')

            # 用干净精度动态调整一致性惩罚
            weighted_inconsistency = (combined_weights * inconsistency).mean()
            loss_total = loss_ce + eta * weighted_inconsistency

        grad = torch.autograd.grad(loss_total, [x_adv])[0]
        x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
        x_adv = torch.min(torch.max(x_adv, x - epsilon), x + epsilon)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)

    model.train()
    x_adv = Variable(torch.clamp(x_adv, 0.0, 1.0), requires_grad=False)
    optimizer.zero_grad()
    loss = BSL_LS(y, model(x_adv), samples_per_cls, LS)
    return loss, x_init, x_adv


def pgd_loss_GAT_LT_CWC_KL(model, x, y, samples_per_cls, CW_Clean, optimizer, eta, step_size=0.003, epsilon=0.031, perturb_steps=10, gamma=1.0):
    model.eval()
    x_adv = x.detach() + 0.001 * torch.randn(x.shape).cuda().detach()
    x_adv = torch.clamp(x_adv, 0.0, 1.0)
    x_init = x_adv.clone()

    # 类别频率敏感权重（长尾）
    cls_freq = torch.tensor(samples_per_cls).float().cuda()
    freq_weights = (cls_freq.mean() / cls_freq[y]) ** gamma  # shape=[batch_size]

    # 类别干净精度权重 (Class-wise Clean Accuracy)
    clean_weights = torch.tensor([CW_Clean[i] for i in y]).float().cuda()  # shape=[batch_size]

    # 综合权重（频率 × 干净精度，精度低的类别增强其权重）
    combined_weights = freq_weights * (1.0 - clean_weights)
    combined_weights = combined_weights.view(-1, 1)

    output_clean = model(x).detach()

    for _ in range(perturb_steps):
        x_adv.requires_grad_()
        with torch.enable_grad():
            output_adv = model(x_adv)
            loss_ce = F.cross_entropy(output_adv, y)

            log_prob_clean = F.log_softmax(output_clean, dim=1)
            prob_adv = F.softmax(output_adv, dim=1)
            inconsistency = F.kl_div(log_prob_clean, prob_adv, reduction='batchmean')

            # 用干净精度动态调整一致性惩罚
            weighted_inconsistency = (combined_weights * inconsistency).mean()
            loss_total = loss_ce + eta * weighted_inconsistency

        grad = torch.autograd.grad(loss_total, [x_adv])[0]
        x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
        x_adv = torch.min(torch.max(x_adv, x - epsilon), x + epsilon)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)

    model.train()
    x_adv = Variable(torch.clamp(x_adv, 0.0, 1.0), requires_grad=False)
    optimizer.zero_grad()
    loss = BSL(y, model(x_adv), samples_per_cls)
    return loss, x_init, x_adv


def pgd_loss_LTA_GAT(model, x, y, samples_per_cls, optimizer, eta, step_size=0.003, epsilon=0.031, perturb_steps=10, beta=0.5):
    model.eval()
    # 初始化对抗样本
    x_adv = x.detach() + 0.001 * torch.randn(x.shape).cuda().detach()
    x_init = x_adv.clone()
    # 确保samples_per_cls为tensor且在对应device上
    samples_per_cls = torch.tensor(samples_per_cls).float().to(y.device)
    output_clean = model(x)

    for _ in range(perturb_steps):
        x_adv.requires_grad_()
        with torch.enable_grad():
            output_adv = model(x_adv)

            # 类别权重 (Long-Tail 权重)
            class_weights = 1.0 / (samples_per_cls[y] + 1e-6)
            class_weights = class_weights / class_weights.sum() * len(samples_per_cls)

            # 计算损失
            loss_ce = (F.cross_entropy(output_adv, y, reduction='none') * class_weights).mean()
            loss_ga = ((output_clean - output_adv)**2).sum(dim=1).mean()

            loss_total = loss_ce + eta * loss_ga + beta * (loss_ce * loss_ga)

        grad = torch.autograd.grad(loss_total, [x_adv])[0]
        x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
        x_adv = torch.min(torch.max(x_adv, x - epsilon), x + epsilon)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)

    model.train()
    x_adv = Variable(torch.clamp(x_adv, 0.0, 1.0), requires_grad=False)
    optimizer.zero_grad()
    loss = BSL(y, model(x_adv), samples_per_cls)
    return loss, x_init, x_adv