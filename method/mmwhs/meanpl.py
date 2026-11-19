import argparse
from torch import Tensor
from utils.metrics import *
from utils.metrics import evaluate as _metrics_evaluate
from utils.tools import str2bool

parser = argparse.ArgumentParser()
parser.add_argument('-g', '--gpu', type=str, default='0')
parser.add_argument('--model-file', type=str, default='logs_train/mmwhs/ct/source_model_mmwhs_ct.pth.tar')  # source weight path

parser.add_argument('--model', type=str, default='Deeplab', help='Deeplab')
parser.add_argument('--out-stride', type=int, default=16)
parser.add_argument('--sync-bn', type=bool, default=True)
parser.add_argument('--freeze-bn', type=bool, default=False)
parser.add_argument('--epoch', type=int, default=20)
parser.add_argument('--lr', type=float, default=5e-4)
parser.add_argument('--lr-decrease-rate', type=float, default=0.8, help='ratio multiplied to initial lr')
parser.add_argument('--lr-decrease-epoch', type=int, default=1, help='interval epoch number for lr decrease')

parser.add_argument('--data-dir', default='/data0/grchen/Data/mmwhs')
parser.add_argument('--dataset', type=str, default='mmwhs')
parser.add_argument('--source', type=str, default='ct', choices=['ct', 'mr'])
parser.add_argument('--target', type=str, default='mr', choices=['ct', 'mr'])

parser.add_argument('--batch-size', type=int, default=16)
parser.add_argument('--skip-empty-slices', type=str2bool, default=False,
                    help='skip slices without foreground GT during evaluation')

parser.add_argument('--model-ema-rate', type=float, default=0.98)
parser.add_argument('--pseudo-label-threshold', type=float, default=0.75)
parser.add_argument('--cons-lambda', type=float, default=1.0)
parser.add_argument('--pl-source', type=str, default='teacher', choices=['teacher', 'mean'],
                    help='pseudo-label source: teacher or mean of teacher+students')
parser.add_argument('--note', type=str, default='descript')
parser.add_argument('--interval-valid', type=int, default=5)

args = parser.parse_args()

import os

os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import os.path as osp
import numpy as np
import torch.nn.functional as F

import torch
import torch.nn as nn
torch.backends.cudnn.enabled = False

from torch.utils.data import DataLoader
from dataloaders.mmwhs_dataloader import *
import networks.deeplabv3 as netd
import torch.backends.cudnn as cudnn
import random
import sys
import itertools

seed = 42
savefig = False
get_hd = True
model_save = True
cudnn.benchmark = False
cudnn.deterministic = True
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)

NUM_CLASSES = 5
NAMES = ['BG', 'MYO', 'LA', 'LV', 'AA']


class EvalWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        output = self.model(image)
        return output['out'], output['feat']


class SliceLoaderWrapper:
    """Flatten (B, 3, D, H, W) volumes to (B*D, 3, H, W) slices for evaluation.

    4D samples are passed through unchanged.
    """
    def __init__(self, loader):
        self.loader = loader

    def __iter__(self):
        for sample in self.loader:
            image = sample['image']
            label = sample['label']
            if image.dim() == 5:
                B, C, D, H, W = image.shape
                image = image.permute(0, 2, 1, 3, 4).contiguous().view(B * D, C, H, W)
                label = label.permute(0, 2, 1, 3, 4).contiguous().view(B * D, 1, H, W)
            sample = dict(sample)
            sample['image'] = image
            sample['label'] = label
            yield sample

    def __len__(self):
        return len(self.loader)


def evaluate(model, val_loader):
    return _metrics_evaluate(EvalWrapper(model), SliceLoaderWrapper(val_loader), NUM_CLASSES, NAMES,
                             skip_empty_slices=args.skip_empty_slices, collect_fn=collect_predictions_pnp)


def soft_label_to_hard(soft_pls, pseudo_label_threshold):
    pseudo_labels = torch.zeros(soft_pls.size())
    if torch.cuda.is_available():
        pseudo_labels = pseudo_labels.cuda()
    pseudo_labels[soft_pls > pseudo_label_threshold] = 1
    pseudo_labels[soft_pls <= pseudo_label_threshold] = 0

    return pseudo_labels


@torch.no_grad()
def update_ema(teacher, student1, student2, alpha, beta):
    # 更新参数
    for t_p, s1_p, s2_p in zip(teacher.parameters(), student1.parameters(), student2.parameters()):
        t_p.data = alpha * t_p.data + (1 - alpha) * (beta * s1_p.data + (1.0 - beta) * s2_p.data)


def supervised_loss(logits, pseudo_label):
    loss_map = F.cross_entropy(logits, pseudo_label, reduction='none')
    return loss_map.mean()


def adapt_epoch(model_t, model_s1, model_s2, optim, train_loader, args):
    total_loss = 0.0
    ce_loss = 0.0
    cons_loss = 0.0
    num_batches = 0

    for sample_w, sample_s in train_loader:
        imgs_w = sample_w['image']
        imgs_s = sample_s['image']

        if torch.cuda.is_available():
            imgs_w = imgs_w.cuda()
            imgs_s = imgs_s.cuda()

        optim.zero_grad(set_to_none=True)

        # --------------------------------------------------
        # 1. Teacher: generate semantic pseudo labels
        # --------------------------------------------------
        with torch.no_grad():
            logits_t = model_t(imgs_w)['out']
            prob_t = F.softmax(logits_t, dim=1)

        # --------------------------------------------------
        # 2. Student 1: semantic learning
        # --------------------------------------------------
        logits_s1 = model_s1(imgs_w)['out']

        # --------------------------------------------------
        # 3. Student 2: semantic learning + consistency
        # --------------------------------------------------
        logits_s2_w = model_s2(imgs_w)['out']
        logits_s2_s = model_s2(imgs_s)['out']

        if args.pl_source == 'mean':
            prob_pl = (prob_t + F.softmax(logits_s1, dim=1)
                       + F.softmax(logits_s2_w, dim=1)) / 3.0
        else:
            prob_pl = prob_t
        pseudo_label = prob_pl.argmax(dim=1)

        loss_ce_s1 = supervised_loss(logits_s1, pseudo_label)

        # Semantic supervision on the weak view
        loss_ce_s2 = supervised_loss(logits_s2_w, pseudo_label)

        # Weak-view prediction serves as a detached reference
        with torch.no_grad():
            prob_s2_w = F.softmax(logits_s2_w, dim=1)

        # KL(P_weak || P_strong)
        log_prob_s2_s = F.log_softmax(logits_s2_s, dim=1)

        loss_cons = F.kl_div(
            log_prob_s2_s,
            prob_s2_w,
            reduction='none'
        ).sum(dim=1).mean()

        # --------------------------------------------------
        # 4. Total loss
        # --------------------------------------------------
        loss_ce = 0.5 * loss_ce_s1 + 0.5 * loss_ce_s2

        loss = loss_ce + args.cons_lambda * loss_cons

        loss.backward()
        optim.step()

        ce_loss += loss_ce.item()
        cons_loss += loss_cons.item() * args.cons_lambda
        total_loss += loss.item()
        num_batches += 1
        # update teacher
        update_ema(model_t, model_s1, model_s2, alpha=args.model_ema_rate, beta=0.5)

    return (ce_loss / num_batches if num_batches > 0 else 0.0,
            cons_loss / num_batches if num_batches > 0 else 0.0,
            total_loss / num_batches if num_batches > 0 else 0.0)


def main():
    here = '/data0/grchen/SFDA_MIS_TestSys'
    args.out = osp.join(here, 'logs_target', args.dataset, args.target, args.note)
    if not osp.exists(args.out):
        os.makedirs(args.out)
    args.out_file = open(osp.join(args.out, 'result.txt'), 'w')
    args.loss_file = open(osp.join(args.out, 'loss.txt'), 'w')
    args.out_file.write(' '.join(sys.argv) + '\n')
    # args.out_file.write(print_args(args) + '\n')
    args.out_file.flush()

    train_dataset = MMWHSDataset_2transform(rootdir=args.data_dir, modality=args.target,
                                            phase='train', mode='adapt')
    val_dataset = MMWHSDataset(rootdir=args.data_dir, modality=args.target,
                               phase='val', mode='adapt')
    if args.source == 'ct':
        args.model_file = '/data0/grchen/SFDA_MIS_TestSys/logs_train/mmwhs/ct/source_model_mmwhs_ct.pth.tar'
    elif args.source == 'mr':
        args.model_file = '/data0/grchen/SFDA_MIS_TestSys/logs_train/mmwhs/mr/source_model_mmwhs_mr.pth.tar'

    train_loader = DataLoader(dataset=train_dataset, batch_size=args.batch_size,
                              shuffle=True, drop_last=True, num_workers=4,
                              pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(dataset=val_dataset, batch_size=args.batch_size,
                            shuffle=False, drop_last=False, num_workers=4,
                            pin_memory=True, persistent_workers=True)

    # model  5 classes
    model_s1 = netd.DeepLab(num_classes=NUM_CLASSES, backbone='mobilenet', output_stride=args.out_stride,
                            sync_bn=args.sync_bn, freeze_bn=args.freeze_bn)
    model_s2 = netd.DeepLab(num_classes=NUM_CLASSES, backbone='mobilenet', output_stride=args.out_stride,
                            sync_bn=args.sync_bn, freeze_bn=args.freeze_bn)
    model_t = netd.DeepLab(num_classes=NUM_CLASSES, backbone='mobilenet', output_stride=args.out_stride,
                           sync_bn=args.sync_bn, freeze_bn=args.freeze_bn)

    if torch.cuda.is_available():
        model_s1 = model_s1.cuda()
        model_s2 = model_s2.cuda()
        model_t = model_t.cuda()

    log_str = '==> Loading %s model file: %s' % (model_t.__class__.__name__, args.model_file)
    print(log_str)
    args.out_file.write(log_str + '\n')
    args.out_file.flush()

    checkpoint = torch.load(args.model_file)
    model_state_dict = checkpoint['model_state_dict']
    model_state_dict = {k.replace('module.', '') if k.startswith('module.') else k: v
                        for k, v in model_state_dict.items()}
    filtered_state_dict = {k: v for k, v in model_state_dict.items() if k in model_t.state_dict()}

    model_s1.load_state_dict(filtered_state_dict, strict=False)
    model_s2.load_state_dict(filtered_state_dict, strict=False)
    model_t.load_state_dict(filtered_state_dict, strict=False)

    if (args.gpu).find(',') != -1:
        model_s1 = torch.nn.DataParallel(model_s1, device_ids=[0, 1])
        model_s2 = torch.nn.DataParallel(model_s2, device_ids=[0, 1])
        model_t = torch.nn.DataParallel(model_t, device_ids=[0, 1])

    optim = torch.optim.Adam(itertools.chain(model_s1.parameters(), model_s2.parameters()),
                             lr=args.lr, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=args.lr_decrease_epoch, gamma=args.lr_decrease_rate)

    model_s1.train()
    model_s2.train()
    model_t.train()
    for param in model_t.parameters():
        param.requires_grad = False

    args.out_file.write(log_str + '\n')
    args.out_file.flush()

    res_str = format_result('Source Only', 0, *evaluate(model_t, val_loader))
    print(res_str)
    args.out_file.write(res_str + '\n')
    args.out_file.flush()

    for epoch in range(args.epoch):
        ce_loss, cons_loss, epoch_loss = adapt_epoch(model_t, model_s1, model_s2, optim, train_loader, args)

        scheduler.step()

        log_str = 'epoch {}/{}: ce_loss {:.6f} cons_loss {:.6f} total_loss {:.6f}'.format(
            epoch + 1, args.epoch, ce_loss, cons_loss, epoch_loss)
        print(log_str)
        args.loss_file.write(log_str + '\n')
        args.loss_file.flush()

        if (epoch + 1) % args.interval_valid == 0:
            log_str = '\nepoch {}/{}:'.format(epoch + 1, args.epoch)
            print(log_str)
            args.out_file.write(log_str + '\n')
            args.out_file.flush()

            res_str_t = format_result('Teacher Val', epoch + 1, *evaluate(model_t, val_loader))
            print(res_str_t)
            args.out_file.write(res_str_t + '\n')
            args.out_file.flush()

            res_str_s1 = format_result('Student1 Val', epoch + 1, *evaluate(model_s1, val_loader))
            print(res_str_s1)
            args.out_file.write(res_str_s1 + '\n')
            args.out_file.flush()

            res_str_s2 = format_result('Student2 Val', epoch + 1, *evaluate(model_s2, val_loader))
            print(res_str_s2)
            args.out_file.write(res_str_s2 + '\n')
            args.out_file.flush()

            args.out_file.write('-' * 32 + '\n')
            args.out_file.flush()


if __name__ == '__main__':
    main()
