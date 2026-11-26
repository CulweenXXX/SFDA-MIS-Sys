"""DDFP: Data-dependent Frequency Prompt for abdominal source-free domain adaptation.

This is the abdomen counterpart of method/mmwhs/ddfp.py. It follows the DDFP
paper (arXiv:2505.09927) and the official implementation
(https://github.com/YYinn/SFDA-DDFP):

  1. BN pre-adaptation: update the source model's BN running statistics on the
     target domain with momentum rho over E_W forward epochs (no backprop).
  2. The pre-adapted model initializes the target model and generates pseudo-labels.
  3. A data-dependent frequency prompt translates target images into a source-like
     style; prompt parameters and the style-related (backbone) layers are trained
     jointly with the BN-statistic loss, the confidence-weighted pseudo-label loss
     and the entropy-minimization loss.

The DeepLab network itself is not modified; the prompt and the wrapper model are
defined in this file.
"""

import argparse
from torch import Tensor
from utils.metrics import evaluate as _metrics_evaluate, format_result, collect_predictions_abdomen
from utils.tools import str2bool

parser = argparse.ArgumentParser()
parser.add_argument('-g', '--gpu', type=str, default='0')
parser.add_argument('--model-file', type=str, default=None)  # set in main() by --source

parser.add_argument('--model', type=str, default='Deeplab', help='Deeplab')
parser.add_argument('--out-stride', type=int, default=16)
parser.add_argument('--sync-bn', type=bool, default=True)
parser.add_argument('--freeze-bn', type=bool, default=False)
parser.add_argument('--epoch', type=int, default=5)
parser.add_argument('--lr', type=float, default=5e-4)
parser.add_argument('--lr-decrease-rate', type=float, default=0.8, help='ratio multiplied to initial lr')
parser.add_argument('--lr-decrease-epoch', type=int, default=2, help='interval epoch number for lr decrease')

parser.add_argument('--data-dir', default='/data0/grchen/Data/Abdomen')
parser.add_argument('--dataset', type=str, default='abdomen')
parser.add_argument('--source', type=str, default='ct', choices=['ct', 'mr'])
parser.add_argument('--target', type=str, default='mr', choices=['ct', 'mr'])
parser.add_argument('--batch-size', type=int, default=16)

# ---------------- DDFP hyper-parameters ----------------
parser.add_argument('--pre-epochs', type=int, default=10, help='E_W: BN pre-adaptation forward epochs')
parser.add_argument('--bn-momentum', type=float, default=0.1, help='rho: BN running-statistics momentum')
parser.add_argument('--alpha', type=float, default=0.8,
                    help='fusion weight of the domain prompt, prompt = (1-alpha)*FP_data + alpha*FP_domain')
parser.add_argument('--pmt-type', type=str, default='Data', choices=['Data', 'Domain'])
parser.add_argument('--pmt-size', type=int, default=256)
parser.add_argument('--ddfp-train-type', type=str, default='LSET1', choices=['pmt', 'LSET1', 'All'])

parser.add_argument('--w1', type=float, default=1.0, help='manual weight of the BN-statistics loss')
parser.add_argument('--w2', type=float, default=1.0, help='manual weight of the pseudo-label loss')
parser.add_argument('--w3', type=float, default=10.0, help='manual weight of the entropy loss')
parser.add_argument('--auto-loss-weights', type=str2bool, default=True,
                    help='rescale loss weights at iteration 0 so that BNS:pseu:ent ~= ratio:ratio:ratio')
parser.add_argument('--loss-ratio-bns', type=float, default=1.0)
parser.add_argument('--loss-ratio-pseu', type=float, default=0.01)
parser.add_argument('--loss-ratio-ent', type=float, default=0.1)
parser.add_argument('--wcls', type=int, nargs='+', default=[40] * 5,
                    help='per-class entropy percentile for pseudo-label denoising')
parser.add_argument('--wglo', type=float, default=0.4, help='global upper bound of the entropy threshold')
parser.add_argument('--theta', type=float, default=0.2, help='normalization factor of the pseudo-label loss')
parser.add_argument('--ddfp-es-step', type=int, default=0,
                    help='early stop patience on validation dice, 0 disables')

parser.add_argument('--note', type=str, default='descript')
parser.add_argument('--interval-valid', type=int, default=1)
parser.add_argument('--skip-empty-slices', type=str2bool, default=False,
                    help='skip slices without foreground GT during evaluation')
args = parser.parse_args()

import os

os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import copy
import os.path as osp

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.backends.cudnn.enabled = False
from torch.utils.data import DataLoader
from dataloaders.abdomen_dataloader import AbdomenDataset
import networks.deeplabv3 as netd
from networks.sync_batchnorm.batchnorm import SynchronizedBatchNorm2d
import torch.backends.cudnn as cudnn
import random
import sys

seed = 42
cudnn.benchmark = False
cudnn.deterministic = True
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)

NUM_CLASSES = 5
NAMES = ['BG', 'Spleen', 'R.Kidney', 'L.Kidney', 'Liver']
SOURCE_CKPT = {'ct': 'checkpoint_100.pth.tar', 'mr': 'checkpoint_160.pth.tar'}


class EvalWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        output = self.model(image)
        return output['out'], output['feat']


class SliceLoaderWrapper:
    """Flatten (B, 3, D, H, W) volumes to (B*D, 3, H, W) slices for evaluation."""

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
                             skip_empty_slices=args.skip_empty_slices,
                             collect_fn=collect_predictions_abdomen)


def evaluate_score(model, val_loader):
    res = evaluate(model, val_loader)
    return res, float(res[7])


# ======================================================================
# Data-dependent frequency prompt (paper Sec. 3.4, Eq. 2-5)
# ======================================================================

class DDFPPrompt(nn.Module):
    """Frequency-domain prompt that scales the image amplitude spectrum.

    Each channel is transformed independently:
        amp/pha -> fftshift -> prompt * amp -> ifftshift -> ifft2 with original pha.
    The prompt is:
        FP_data    = F_fre(cat(S_A(amp), S_P(pha), Exp(FP_domain)))[2]
        FP_tilde   = (1 - alpha) * FP_data + alpha * Exp(FP_domain)
    """

    def __init__(self, pmt_type='Data', pmt_size=256, alpha=0.8):
        super().__init__()
        self.pmt_type = pmt_type
        self.pmt_size = pmt_size
        self.alpha = alpha

        self.prompt_a = nn.Parameter(torch.zeros(1, 1, pmt_size, pmt_size), requires_grad=True)

        if pmt_type == 'Data':
            self.freconv_a = nn.Sequential(
                nn.Conv2d(1, 3, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(3, momentum=0.1),
                nn.ReLU(inplace=True),
                nn.Conv2d(3, 1, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(1, momentum=0.1),
                nn.ReLU(inplace=True),
            )
            self.freconv_p = nn.Sequential(
                nn.Conv2d(1, 3, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(3, momentum=0.1),
                nn.ReLU(inplace=True),
                nn.Conv2d(3, 1, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(1, momentum=0.1),
                nn.ReLU(inplace=True),
            )
            self.freconv = nn.Sequential(
                nn.Conv2d(3, 4, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(4, momentum=0.1),
                nn.ReLU(inplace=True),
                nn.Conv2d(4, 4, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(4, momentum=0.1),
                nn.ReLU(inplace=True),
                nn.Conv2d(4, 3, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(3, momentum=0.1),
                nn.ReLU(inplace=True),
            )

    def _build_prompt(self, a, p):
        H = a.shape[-1]
        S = self.pmt_size
        assert S <= H, 'pmt_size ({}) must be <= input size ({})'.format(S, H)

        pmt = torch.exp(self.prompt_a).repeat(a.shape[0], 1, 1, 1)

        if S < H:
            pad = (H - S) // 2
            a_c = a[..., pad:pad + S, pad:pad + S]
            p_c = p[..., pad:pad + S, pad:pad + S]
        else:
            pad = 0
            a_c, p_c = a, p

        if self.pmt_type == 'Data':
            data_prompt = self.freconv(
                torch.cat([self.freconv_a(a_c), self.freconv_p(p_c), pmt], dim=1)
            )[:, 2:, ...]
            prompt = data_prompt * (1 - self.alpha) + pmt * self.alpha
        else:
            prompt = pmt

        if pad > 0:
            prompt = F.pad(prompt, (pad, pad, pad, pad), mode='constant', value=1)
        return prompt

    def forward(self, x):
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)

        outs = []
        for i in range(x.size(1)):
            fft = torch.fft.fft2(x[:, i:i + 1, ...], dim=(-2, -1))
            amp, pha = torch.abs(fft), torch.angle(fft)

            a = torch.fft.fftshift(amp, dim=(-2, -1))
            p = torch.fft.fftshift(pha, dim=(-2, -1))

            prompt = self._build_prompt(a, p)
            a = prompt * a
            a = torch.fft.ifftshift(a, dim=(-2, -1))

            fft_ = a * torch.exp(1j * pha)
            img = torch.fft.ifft2(fft_, dim=(-2, -1))
            outs.append(torch.real(img))

        return torch.cat(outs, dim=1)


class DDFPDeepLab(nn.Module):
    """DeepLab with the DDFP prompt applied to the input at train and eval time."""

    def __init__(self, base, prompt):
        super().__init__()
        self.base = base
        self.prompt = prompt

    def forward(self, x, type=None, phase=None):
        return self.base(self.prompt(x))


class BNStatMatcher:
    """L2 distance between target batch feature statistics and source running
    statistics, summed over BN layers (paper Eq. 10)."""

    def __init__(self, module, src_stats):
        self.src_stats = src_stats
        self.r_feature = []
        self.handles = []
        self.device = next(module.parameters()).device
        for name, m in module.named_modules():
            if isinstance(m, (nn.BatchNorm2d, SynchronizedBatchNorm2d)):
                if name not in src_stats:
                    continue
                mean_src, var_src = src_stats[name]
                self.handles.append(m.register_forward_hook(self._make_hook(mean_src, var_src)))

    def _make_hook(self, mean_src, var_src):
        def hook(module, inputs, output):
            x = inputs[0]
            nch = x.shape[1]
            mean = x.mean([0, 2, 3])
            var = x.permute(1, 0, 2, 3).contiguous().view(nch, -1).var(1, unbiased=False)
            self.r_feature.append(torch.norm(mean_src - mean, 2) + torch.norm(var_src - var, 2))
        return hook

    def compute(self):
        if len(self.r_feature) == 0:
            return torch.zeros((), device=self.device)
        return torch.stack(self.r_feature).sum()

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def collect_bn_stats(module):
    stats = {}
    for name, m in module.named_modules():
        if isinstance(m, (nn.BatchNorm2d, SynchronizedBatchNorm2d)):
            stats[name] = (m.running_mean.detach().clone(), m.running_var.detach().clone())
    return stats


def ddfp_pseu_loss(logits, logits_ori, num_classes):
    """Confidence-weighted pseudo-label loss with per-class entropy filtering
    (paper Sec. 3.5, Eq. 6-9, 12)."""
    with torch.no_grad():
        prob = F.softmax(logits_ori, dim=1)
        target = torch.argmax(prob, dim=1)
        batch_size, _, h, w = logits.shape

        entropy = -torch.sum(prob * torch.log(prob + 1e-10), dim=1)
        conf = torch.max(prob, dim=1)[0]

        target = target.clone()
        for i in range(num_classes):
            if (target == i).sum() == 0:
                continue
            percent = args.wcls[i] if i < len(args.wcls) else 40
            thresh_i = np.percentile(entropy[target == i].detach().cpu().numpy().flatten(), percent)
            thresh_i = min(thresh_i, args.wglo)
            thresh_mask = entropy.ge(thresh_i).bool() & (target == i).bool()
            target[thresh_mask] = 255

        weight = batch_size * h * w / torch.sum(target != 255).clamp_min(1)

    ce = F.cross_entropy(logits, target, ignore_index=255, reduction='none')
    loss = torch.mean(ce * conf.exp()) / (weight * args.theta)
    return loss


def ddfp_entropy_loss(logits):
    prob = F.softmax(logits, dim=1)
    return torch.sum(-prob * torch.log(prob + 1e-6), dim=1).mean()


def set_trainable(model, train_type):
    for name, param in model.named_parameters():
        if train_type == 'pmt':
            train = name.startswith('prompt.')
        elif train_type == 'LSET1':
            train = name.startswith('base.backbone.') or name.startswith('prompt.freconv')
        else:
            train = True
        param.requires_grad = train


def load_source_state(model, model_file):
    checkpoint = torch.load(model_file, map_location='cpu')
    state_dict = checkpoint['model_state_dict']
    state_dict = {k.replace('module.', '') if k.startswith('module.') else k: v
                  for k, v in state_dict.items()}
    filtered_state_dict = {k: v for k, v in state_dict.items() if k in model.state_dict()}
    model.load_state_dict(filtered_state_dict, strict=False)
    return checkpoint


def flatten_batch(imgs):
    if imgs.dim() == 5:
        B, C, D, H, W = imgs.size()
        imgs = imgs.permute(0, 2, 1, 3, 4).contiguous().view(B * D, C, H, W)
    return imgs


# ======================================================================
# BN pre-adaptation (paper Sec. 3.3, Eq. 1): forward-only BN calibration.
# ======================================================================

def bn_pre_adapt(model, loader, epochs, rho):
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm2d, SynchronizedBatchNorm2d)):
            m.momentum = rho
            m.track_running_stats = True

    model.train()
    with torch.no_grad():
        for _ in range(epochs):
            for sample in loader:
                imgs = sample['image']
                if torch.cuda.is_available():
                    imgs = imgs.cuda()
                model(flatten_batch(imgs))
    model.eval()
    return model


def adapt_epoch(epoch, model, ori_model, bn_src_stats, optim, train_loader):
    model.train()
    ori_model.eval()

    sums = {'total': 0.0, 'bn': 0.0, 'pseu': 0.0, 'ent': 0.0}
    num_batches = 0

    for sample in train_loader:
        imgs = sample['image']
        if torch.cuda.is_available():
            imgs = imgs.cuda()
        imgs = flatten_batch(imgs)

        optim.zero_grad(set_to_none=True)

        matcher = BNStatMatcher(model.base, bn_src_stats)
        logits = model(imgs, type=args.pmt_type, phase='train')['out']
        loss_bn = matcher.compute()
        matcher.close()

        with torch.no_grad():
            logits_ori = ori_model(imgs)['out']

        loss_pseu = ddfp_pseu_loss(logits, logits_ori, NUM_CLASSES)
        loss_ent = ddfp_entropy_loss(logits)

        if args.auto_loss_weights and not getattr(args, '_ddfp_weights_ready', False):
            args.w1 = args.loss_ratio_bns / max(loss_bn.item(), 1e-3)
            args.w2 = args.loss_ratio_pseu / max(loss_pseu.item(), 1e-3)
            args.w3 = args.loss_ratio_ent / max(loss_ent.item(), 1e-3)
            args._ddfp_weights_ready = True
            msg = ('==> auto loss weights at iteration 0: '
                   'w1(BNS)={:.6g} w2(pseu)={:.6g} w3(ent)={:.6g}').format(args.w1, args.w2, args.w3)
            print(msg)
            args.out_file.write(msg + '\n')
            args.out_file.flush()

        loss = args.w1 * loss_bn + args.w2 * loss_pseu + args.w3 * loss_ent

        loss.backward()
        optim.step()

        sums['total'] += loss.item()
        sums['bn'] += loss_bn.item()
        sums['pseu'] += loss_pseu.item()
        sums['ent'] += loss_ent.item()
        num_batches += 1

    n = max(num_batches, 1)
    return {k: v / n for k, v in sums.items()}


def main():
    here = '/data0/grchen/SFDA_MIS_TestSys'
    args.out = osp.join(here, 'logs_target', args.dataset, args.target, args.note)
    if not osp.exists(args.out):
        os.makedirs(args.out)
    args.out_file = open(osp.join(args.out, 'result.txt'), 'w')
    args.loss_file = open(osp.join(args.out, 'loss.txt'), 'w')
    args.out_file.write(' '.join(sys.argv) + '\n')
    args.out_file.flush()

    pre_dataset = AbdomenDataset(rootdir=args.data_dir, sites=args.target.upper(),
                                 phase='train', mode='adapt')
    train_dataset = AbdomenDataset(rootdir=args.data_dir, sites=args.target.upper(),
                                   phase='train', mode='source')
    val_dataset = AbdomenDataset(rootdir=args.data_dir, sites=args.target.upper(),
                                 phase='test', mode='adapt')
    if args.model_file is None:
        args.model_file = osp.join(here, 'logs_train', 'abdomen', args.source.upper(),
                                   SOURCE_CKPT[args.source])

    pre_loader = DataLoader(dataset=pre_dataset, batch_size=args.batch_size,
                            shuffle=True, drop_last=True, num_workers=4,
                            pin_memory=True)
    train_loader = DataLoader(dataset=train_dataset, batch_size=args.batch_size,
                              shuffle=True, drop_last=True, num_workers=4,
                              pin_memory=True)
    val_loader = DataLoader(dataset=val_dataset, batch_size=args.batch_size,
                            shuffle=False, drop_last=False, num_workers=4,
                            pin_memory=True)

    print('训练 loader 的迭代次数 : {}'.format(len(train_loader)))
    print('验证 loader 的迭代次数 : {}'.format(len(val_loader)))

    src_model = netd.DeepLab(num_classes=NUM_CLASSES, backbone='mobilenet', output_stride=args.out_stride,
                             sync_bn=args.sync_bn, freeze_bn=args.freeze_bn)
    log_str = '==> Loading {} model file: {}'.format(src_model.__class__.__name__, args.model_file)
    print(log_str)
    args.out_file.write(log_str + '\n')
    args.out_file.flush()
    checkpoint = load_source_state(src_model, args.model_file)
    print('==> source checkpoint epoch={}, best_mean_dice={}'.format(
        checkpoint.get('epoch', 'N/A'), checkpoint.get('best_mean_dice', 'N/A')))

    if torch.cuda.is_available():
        src_model = src_model.cuda()
    src_model.eval()
    for param in src_model.parameters():
        param.requires_grad = False

    res_str = format_result('Source Only', 0, *evaluate(src_model, val_loader))
    print(res_str)
    args.out_file.write(res_str + '\n')
    args.out_file.flush()

    bn_src_stats = collect_bn_stats(src_model)

    pre_model = copy.deepcopy(src_model)
    del src_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    bn_pre_adapt(pre_model, pre_loader, args.pre_epochs, args.bn_momentum)

    ori_model = copy.deepcopy(pre_model)
    ori_model.eval()
    for param in ori_model.parameters():
        param.requires_grad = False

    base = copy.deepcopy(pre_model)
    del pre_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    prompt = DDFPPrompt(pmt_type=args.pmt_type, pmt_size=args.pmt_size, alpha=args.alpha)
    if torch.cuda.is_available():
        prompt = prompt.cuda()

    model = DDFPDeepLab(base, prompt)
    model.train()

    set_trainable(model, args.ddfp_train_type)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print('==> DDFP train_type {}: {} trainable tensors'.format(args.ddfp_train_type, len(trainable)))
    optim = torch.optim.Adam(trainable, lr=args.lr, betas=(0.9, 0.999), weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=args.lr_decrease_epoch,
                                                gamma=args.lr_decrease_rate)

    res_str = format_result('Teacher (Pre-adapted)', 0, *evaluate(ori_model, val_loader))
    print(res_str)
    args.out_file.write(res_str + '\n')
    args.out_file.flush()

    res_str = format_result('Student Init', 0, *evaluate(model, val_loader))
    print(res_str)
    args.out_file.write(res_str + '\n')
    args.out_file.flush()

    best_score = -1.0
    best_epoch = -1
    best_path = osp.join(args.out, 'best_model.pth')
    no_improve = 0

    for epoch in range(args.epoch):
        metrics = adapt_epoch(epoch, model, ori_model, bn_src_stats, optim, train_loader)

        scheduler.step()

        log_str = ('epoch {}/{}: total {:.6f} bn {:.6f} pseu {:.6f} ent {:.6f}').format(
            epoch + 1, args.epoch, metrics['total'], metrics['bn'], metrics['pseu'], metrics['ent'])
        print(log_str)
        args.loss_file.write(log_str + '\n')
        args.loss_file.flush()

        if args.interval_valid > 0 and (epoch + 1) % args.interval_valid == 0:
            log_str = '\nepoch {}/{}:'.format(epoch + 1, args.epoch)
            print(log_str)
            args.out_file.write(log_str + '\n')
            args.out_file.flush()

            res, score = evaluate_score(model, val_loader)
            res_str = format_result('Student Val', epoch + 1, *res)
            print(res_str)
            args.out_file.write(res_str + '\n')
            args.out_file.flush()

            if score > best_score:
                best_score = score
                best_epoch = epoch + 1
                no_improve = 0
                torch.save({'model': model.state_dict(), 'epoch': best_epoch, 'dice': best_score}, best_path)
            else:
                no_improve += 1

            args.out_file.write('-' * 32 + '\n')
            args.out_file.flush()

            if args.ddfp_es_step > 0 and no_improve >= args.ddfp_es_step:
                print('==> early stop at epoch {}'.format(epoch + 1))
                break

    if best_epoch > 0:
        state = torch.load(best_path, map_location='cpu')
        model.load_state_dict(state['model'])
        res, score = evaluate_score(model, val_loader)
        res_str = format_result('Best Student Val (epoch {})'.format(best_epoch), best_epoch, *res)
        print(res_str)
        args.out_file.write(res_str + '\n')
        args.out_file.flush()


if __name__ == '__main__':
    main()
