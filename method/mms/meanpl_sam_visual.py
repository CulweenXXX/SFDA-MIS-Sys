import argparse
from torch import Tensor
from utils.metrics import evaluate as _metrics_evaluate, format_result
from utils.tools import get_largest_component, str2bool

parser = argparse.ArgumentParser()
parser.add_argument('-g', '--gpu', type=str, default='0')

parser.add_argument('--model-file', type=str, default='logs_train/mms/checkpoint_80.pth.tar')  # source weight path

parser.add_argument('--model', type=str, default='Deeplab', help='Deeplab')
parser.add_argument('--out-stride', type=int, default=16)
parser.add_argument('--sync-bn', type=bool, default=True)
parser.add_argument('--freeze-bn', type=bool, default=False)
parser.add_argument('--epoch', type=int, default=20)
parser.add_argument('--lr', type=float, default=5e-4)
parser.add_argument('--lr-decrease-rate', type=float, default=0.95, help='ratio multiplied to initial lr')
parser.add_argument('--lr-decrease-epoch', type=int, default=1, help='interval epoch number for lr decrease')

parser.add_argument('--data-dir', default='/data0/grchen/Data/M&MS')
parser.add_argument('--dataset', type=str, default='mms')
parser.add_argument('--target', type=str, default='B', help='target domain (B/C/D)')
parser.add_argument('--split', type=str, default='train', choices=['train', 'valid', 'test'],
                    help='which split to evaluate on (target domains only have labeled data under train/)')
parser.add_argument('--batch-size', type=int, default=2)

parser.add_argument('--model-ema-rate', type=float, default=0.98)
parser.add_argument('--ema-beta-mode', type=str, default='loss', choices=['fixed', 'loss'],
                    help='teacher EMA mix: fixed beta=0.5 or loss-balanced '
                         'beta = CE_s2 / (CE_s1 + CE_s2)')
parser.add_argument('--ema-beta-min', type=float, default=0.3,
                    help='lower clamp of the loss-balanced S1 weight')
parser.add_argument('--ema-beta-max', type=float, default=0.7,
                    help='upper clamp of the loss-balanced S1 weight')
parser.add_argument('--ema-beta-warmup-epochs', type=int, default=1,
                    help='epochs with beta fixed at 0.5 before balancing')
parser.add_argument('--ema-beta-momentum', type=float, default=0.5,
                    help='EMA momentum for smoothing beta across epochs')
parser.add_argument('--pseudo-label-threshold', type=float, default=0.75)
parser.add_argument('--mean-loss-calc-bound-ratio', type=float, default=0.2)
parser.add_argument('--note', type=str, default='descript')
parser.add_argument('--interval-valid', type=int, default=1)

parser.add_argument('--fold-json', type=str, default=None,
                    help='K-fold 划分文件路径，如 ./kfold_splits/mms/kfold_D.json')
parser.add_argument('--fold-id', type=int, default=None,
                    help='当前折号（0 ~ K-1）')
parser.add_argument('--out-root', type=str, default=None,
                    help='日志根目录；默认 <method>/logs_target，可指定为项目根目录的 logs_target')

parser.add_argument('--cons-lambda', type=float, default=1.0)
parser.add_argument('--skip-empty', action='store_true',
                    help='drop slices with no foreground in the pseudo label')
parser.add_argument('--skip-empty-slices', type=str2bool, default=False,
                    help='skip slices without foreground GT during evaluation')
parser.add_argument('--pl-source', type=str, default='teacher', choices=['teacher', 'mean'],
                    help='pseudo-label source: teacher or mean of teacher+students')

# ---------------- SAM-Med2D asymmetric supervision (O1) ----------------
parser.add_argument('--use-sam', type=str2bool, default=False,
                    help='give S1 a second supervision signal from SAM-refined PL')
parser.add_argument('--sam-code-root', type=str, default='/data0/grchen/SFDA_MIS_TestSys/external',
                    help='dir that directly contains the segment_anything package')
parser.add_argument('--sam-model-file', type=str,
                    default='/data0/grchen/pre-trainned-model/sam-med2d_b.pth',
                    help='SAM-Med2D checkpoint path')
parser.add_argument('--sample-times', type=int, default=3,
                    help='SAM sampling times per slice')
parser.add_argument('--sam-loss-weight', type=float, default=0.2,
                    help='weight of the entropy-weighted dice loss on the SAM PL (S1 only)')
parser.add_argument('--sam-warmup-epochs', type=int, default=0,
                    help='epochs to wait before enabling SAM supervision')
args = parser.parse_args()

import os

os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import os.path as osp

import numpy as np
import cv2
import torch.nn.functional as F

import torch
torch.backends.cudnn.enabled = False
from torch.autograd import Variable
import torchvision.transforms as T
from torch.utils.data import DataLoader
from dataloaders import mms_dataloader
from datetime import datetime
import networks.deeplabv3 as netd
import torch.backends.cudnn as cudnn
import random
import sys
import itertools
import matplotlib.pyplot as plt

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

NUM_CLASSES = 4
NAMES = ['BG', 'LV', 'MYO', 'RV']

def visualize_pesudo_label(img, gt, pseudo_label, args, entropy_map = None):
    '''
        img : [B,3,H,W]
        gt : [B,H,W]
        pseudo label : [B,H,W]
        entropy map : [B,H,W]
    '''
    save_path = f'./visual/{args.dataste}/{args.target}'
    save_path_img = os.path.join(save_path,'img')
    save_path_gt = os.path.join(save_path,'gt')
    save_path_pseudo_label = os.path.join(save_path,'pseudo_label')
    plt.plot(pseudo_label)
    plt.savefig()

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

def supervised_loss(logits, pseudo_label, skip_empty):
    loss_map = F.cross_entropy(logits, pseudo_label, reduction='none')
    if skip_empty:
        fg = (pseudo_label != 0).flatten(1).any(dim=1).to(loss_map.dtype)
        mask = fg[:, None, None].expand_as(loss_map)
        return (loss_map * mask).sum() / mask.sum().clamp_min(1.0)
    return loss_map.mean()

import math
def norm_entropy(P, eps=1e-8):
    C = P.size(1)
    return -(P * (P + eps).log()).sum(1) / math.log(C)   # (B,H,W), [0,1]

def boundary_band(y, num_classes, r=2):
    k = 2 * r + 1
    band = torch.zeros_like(y, dtype=torch.float32)
    for c in range(num_classes):
        m = (y == c).float().unsqueeze(1)
        dil =  F.max_pool2d(m,  k, stride=1, padding=r)
        ero = -F.max_pool2d(-m, k, stride=1, padding=r)
        band = torch.maximum(band, (dil - ero).squeeze(1))
    return band                                        # (B,H,W)

def consensus_agreement(P_t, P_1, P_2, y):
    return ((P_t.argmax(1) == y) &
            (P_1.argmax(1) == y) &
            (P_2.argmax(1) == y)).float()


# ======================================================================
# SAM-Med2D asymmetric supervision (O1)
#
# S1 gets a *second* supervision signal: an entropy-weighted Dice loss
# against a pseudo label refined by the external SAM-Med2D.  S2 keeps the
# model-consensus pseudo label, so the two students now differ in the
# information they are supervised with, not only in augmentation.  The
# SAM label is recomputed for the current batch on every step.
# ======================================================================

sam_predictor = None


def get_sam_predictor(args):
    global sam_predictor
    if sam_predictor is None:
        if args.sam_code_root not in sys.path:
            sys.path.insert(0, args.sam_code_root)
        from external.segment_anything import sam_model_registry
        from external.segment_anything.predictor_sammed import SammedPredictor
        sam_args = argparse.Namespace()
        sam_args.image_size = 256
        sam_args.encoder_adapter = True
        sam_args.sam_checkpoint = args.sam_model_file
        sam_model = sam_model_registry['vit_b'](sam_args)
        if torch.cuda.is_available():
            sam_model = sam_model.cuda()
        sam_model.eval()
        sam_predictor = SammedPredictor(sam_model)
    return sam_predictor


def norm_0_255(x):
    normalized_x = ((x + 1) / 2) * 255
    normalized_x = normalized_x.to(torch.uint8)
    return normalized_x.cpu().detach().numpy()


def process_part_1(white_indices, points, input_labels):
    if white_indices[0].size < 3:
        points.append(None)
        input_labels.append(None)
    else:
        random_indices = np.random.choice(len(white_indices[0]), size=3, replace=False)
        random_points = [(white_indices[0][i], white_indices[1][i]) for i in random_indices]
        points.append(np.array(random_points))
        points[-1] = np.column_stack((points[-1][:, 1], points[-1][:, 0]))
        input_labels.append(np.array([1, 1, 1]))


def random_sample(FG):
    FG[FG == 1] = 255
    FG = FG.astype(np.uint8)
    white_indices_FG = np.where(FG == 255)
    points = []
    input_labels = []
    process_part_1(white_indices_FG, points, input_labels)
    if all(points_part is None for points_part in points):
        return None
    all_points = np.concatenate([points_part for points_part in points if points_part is not None])
    all_input_labels = np.concatenate(
        [input_labels_part for input_labels_part in input_labels if input_labels_part is not None])
    return all_points, all_input_labels


@torch.no_grad()
def _sam_image_features(sam, images_all, chunk=12):
    """Batched SAM image encoder for (N, 3, H, W) uint8 slices."""
    dev = next(sam.parameters()).device
    pixel_mean = sam.pixel_mean.squeeze().view(1, 3, 1, 1)
    pixel_std = sam.pixel_std.squeeze().view(1, 3, 1, 1)
    x = torch.from_numpy(images_all).float().to(dev)
    x = (x - pixel_mean) / pixel_std
    feats = []
    for s in range(0, x.shape[0], chunk):
        feats.append(sam.image_encoder(x[s:s + chunk]))
    return torch.cat(feats, 0)


@torch.no_grad()
def _sam_decode(sam, predictor, features, coords, labels, mask_inputs, chunk=32):
    """Batched prompt decoding; coords/labels may be None (mask-only)."""
    outs = []
    image_pe = sam.prompt_encoder.get_dense_pe()
    n = mask_inputs.shape[0]
    for s in range(0, n, chunk):
        m = mask_inputs[s:s + chunk]
        emb = features[s:s + chunk]
        if coords is None:
            points = None
        else:
            points = (coords[s:s + chunk], labels[s:s + chunk])
        sparse, dense = sam.prompt_encoder(points=points, boxes=None, masks=m)
        low_res, iou = sam.mask_decoder(
            image_embeddings=emb,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=True,
        )
        best = iou.argmax(dim=1)
        ar = torch.arange(low_res.shape[0], device=low_res.device)
        low_res = low_res[ar, best][:, None]
        masks = predictor.postprocess_masks(low_res, 256, (256, 256))
        outs.append(torch.sigmoid(masks)[:, 0].float().cpu().numpy())
    return np.concatenate(outs, 0)


def generate_sam_pl(probs, images, predictor, num_classes, sample_times):
    """Refine the model argmax mask with SAM-Med2D, batched over slices."""
    sam = predictor.model
    n_slices = probs.shape[0]
    images_all_depth = norm_0_255(images)          # (N, 3, 256, 256) uint8
    features = _sam_image_features(sam, images_all_depth)

    # largest component of the model argmax, per slice / class
    argmax_output = np.zeros((n_slices, num_classes, 256, 256), dtype=np.uint8)
    output = np.argmax(probs, axis=1)
    for c in range(num_classes):
        argmax_output[:, c, :, :] = (output == c)
    for d in range(n_slices):
        for c in range(num_classes):
            argmax_output[d, c] = get_largest_component(argmax_output[d, c].copy())

    # low-resolution mask prompts
    mask_input = np.zeros((n_slices, num_classes, 64, 64), dtype=np.float32)
    for d in range(n_slices):
        for c in range(num_classes):
            mask_input[d, c] = cv2.resize(probs[d, c], (64, 64),
                                          interpolation=cv2.INTER_LINEAR)

    # collect prompts for every (slice, foreground class, sample)
    items = []
    for d in range(n_slices):
        for i in range(sample_times):
            for c in range(num_classes - 1):
                result = random_sample(argmax_output[d, c + 1].copy())
                items.append((d, c + 1, i, result))

    dev = features.device
    mask_all = np.zeros((n_slices, sample_times, num_classes, 256, 256),
                        dtype=np.float32)

    with_pts = [it for it in items if it[3] is not None]
    no_pts = [it for it in items if it[3] is None]

    def _run(sel, use_points):
        if not sel:
            return
        d_idx = torch.tensor([it[0] for it in sel], dtype=torch.long, device=dev)
        m_in = torch.from_numpy(np.stack(
            [mask_input[it[0], it[1]][None] for it in sel])).float().to(dev)
        if use_points:
            coords = torch.from_numpy(np.stack(
                [np.asarray(it[3][0], dtype=np.float32).reshape(-1, 2)
                 for it in sel])).float().to(dev)
            labels = torch.from_numpy(np.stack(
                [np.asarray(it[3][1], dtype=np.int64).reshape(-1)
                 for it in sel])).long().to(dev)
        else:
            coords, labels = None, None
        res = _sam_decode(sam, predictor, features[d_idx], coords, labels, m_in)
        for k, it in enumerate(sel):
            mask_all[it[0], it[2], it[1]] = res[k]

    _run(with_pts, True)
    _run(no_pts, False)

    # background = clip(1 - sum foreground, 0), then average over samples
    fore = mask_all[:, :, 1:, :, :].sum(axis=2)
    mask_all[:, :, 0, :, :] = np.clip(1.0 - fore, 0.0, None)
    probability_map = mask_all.mean(axis=1)        # (N, K, 256, 256)

    all_depth_weight_entropy = np.zeros((n_slices, 256, 256), dtype=np.float64)
    sam_pseudo_label = np.zeros((n_slices, num_classes, 256, 256), dtype=np.uint8)
    entropy_max = math.log2(num_classes) if num_classes > 1 else 1.0
    for d in range(n_slices):
        pm = probability_map[d].astype(np.float64)
        entropy = -np.sum(pm * np.log2(pm + 1e-10), axis=0)
        all_depth_weight_entropy[d] = np.clip((entropy_max - entropy) / entropy_max, 0.0, 1.0)
        am = np.argmax(pm, axis=0)
        for c in range(num_classes):
            sam_pseudo_label[d, c] = get_largest_component((am == c).astype(np.uint8))

    return sam_pseudo_label, all_depth_weight_entropy


def dice_loss(predict, target, ent_dice_weight_map):
    target = target.float()
    smooth = 1e-4
    intersect = torch.sum(ent_dice_weight_map * predict * target * ent_dice_weight_map)
    dice = (2 * intersect + smooth) / (
        torch.sum(target * ent_dice_weight_map)
        + torch.sum(predict * ent_dice_weight_map) + smooth)
    return 1.0 - dice


def weighted_dice_loss(predict, target, ent_dice_weight_map):
    loss = 0.0
    for i in range(NUM_CLASSES):
        loss += dice_loss(predict[:, i, :, :], target[:, i, :, :],
                          ent_dice_weight_map)
    return loss / NUM_CLASSES


def adapt_epoch(epoch, model_t, model_s1, model_s2, beta,
                optim, train_loader, args):
    total_loss = 0.0
    ce_loss = 0.0
    ce1_sum = 0.0
    ce2_sum = 0.0
    loss1_sum = 0.0
    loss2_sum = 0.0
    cons_loss = 0.0
    sam_loss_sum = 0.0
    sam_steps = 0
    disagree_sum = 0.0
    beta_sum = 0.0
    num_batches = 0
    step_beta = beta

    for sample_w, sample_s in train_loader:
        imgs_w = sample_w['image']
        imgs_s = sample_s['image']

        if torch.cuda.is_available():
            imgs_w = imgs_w.cuda()
            imgs_s = imgs_s.cuda()

        # (B, C, D, H, W) -> (B*D, C, H, W)
        B, C, D, H, W = imgs_w.size()

        imgs_w = imgs_w.permute(0, 2, 1, 3, 4).contiguous()
        imgs_w = imgs_w.view(B * D, C, H, W)

        imgs_s = imgs_s.permute(0, 2, 1, 3, 4).contiguous()
        imgs_s = imgs_s.view(B * D, C, H, W)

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
        logits_s1_w = model_s1(imgs_w)['out']

        # --------------------------------------------------
        # 3. Student 2: semantic learning + consistency
        # --------------------------------------------------
        logits_s2_w = model_s2(imgs_w)['out']
        logits_s2_s = model_s2(imgs_s)['out']

        prob_t = F.softmax(logits_t, 1)
        prob_s1_w = F.softmax(logits_s1_w, 1)
        prob_s2_w = F.softmax(logits_s2_w, 1)
        prob_pl = (prob_t + prob_s1_w + prob_s2_w) / 3.0
        pseudo_label = prob_pl.argmax(1)

        gamma = 0.5
        lambda_b = 1.0
        lambda_d = 0.5
        band_radius = 2
        w_min = 0.2

        H     = norm_entropy(prob_pl)
        band  = boundary_band(pseudo_label, NUM_CLASSES, r=band_radius)
        agree = consensus_agreement(prob_t, prob_s1_w, prob_s2_w, pseudo_label)

        w_ce = (1 - H).clamp_min(1e-4) ** gamma \
            * (1 + lambda_b * band * agree
                    - lambda_d * band * (1 - agree))
        w_ce = w_ce.clamp_min(1e-4)

        w_kl = (1 + lambda_b * band) \
            * (w_min + (1 - w_min) * agree)

        loss_ce_s1 = supervised_loss(
            logits_s1_w, pseudo_label, args.skip_empty
        )

        # Semantic supervision on the weak view
        loss_ce_s2 = supervised_loss(
            logits_s2_w, pseudo_label, args.skip_empty
        )

        ce_s1 = F.cross_entropy(logits_s1_w, pseudo_label, reduction='none')
        ce_s2 = F.cross_entropy(logits_s2_w, pseudo_label, reduction='none')

        loss_ce_s1 = (ce_s1 * w_ce).sum() / w_ce.sum().clamp_min(1.0)
        loss_ce_s2 = (ce_s2 * w_ce).sum() / w_ce.sum().clamp_min(1.0)


        # KL(P_weak || P_strong)
        log_prob_s2_s = F.log_softmax(
            logits_s2_s, dim=1
        )
        log_prob_s2_w = F.log_softmax(
            logits_s2_w, dim=1
        )

        loss_cons_s2 = F.kl_div(
            log_prob_s2_s,
            log_prob_s2_w,
            reduction='none',
            log_target=True
        ).sum(dim=1)

        # --------------------------------------------------
        # 4. Total loss
        # --------------------------------------------------

        loss_cons_s2 = (w_kl * loss_cons_s2).sum() / w_kl.sum().clamp_min(1.0)

        # --------------------------------------------------
        # 3b. Student 1: external SAM-Med2D supervision (O1).
        #     S1's second signal: entropy-weighted Dice against a
        #     SAM-refined pseudo label.  S2 keeps the consensus label.
        # --------------------------------------------------
        loss_sam = logits_s1_w.new_zeros(())
        if args.use_sam and epoch >= args.sam_warmup_epochs:
            predictor = get_sam_predictor(args)
            with torch.no_grad():
                sam_pl_np, sam_w_np = generate_sam_pl(
                    prob_pl.detach().cpu().numpy(), imgs_w,
                    predictor, NUM_CLASSES, args.sample_times)
            sam_pl = torch.from_numpy(sam_pl_np).float().to(prob_pl.device)
            sam_w = torch.from_numpy(sam_w_np).float().to(prob_pl.device)
            loss_sam = weighted_dice_loss(prob_s1_w, sam_pl, sam_w)
            sam_loss_sum += args.sam_loss_weight * loss_sam.item()
            sam_steps += 1

        loss_s1 = loss_ce_s1 + args.sam_loss_weight * loss_sam
        loss_s2 = loss_ce_s2 + args.cons_lambda * loss_cons_s2

        # per-batch teacher EMA mix: the student with the larger total loss
        # gets the smaller weight in the teacher update.
        if (args.ema_beta_mode == 'loss'
                and epoch >= args.ema_beta_warmup_epochs):
            l1 = loss_s1.item()
            l2 = loss_s2.item()
            raw_beta = l2 / max(l1 + l2, 1e-12)
            raw_beta = min(max(raw_beta, args.ema_beta_min),
                           args.ema_beta_max)
            m = args.ema_beta_momentum
            step_beta = m * step_beta + (1.0 - m) * raw_beta
        else:
            step_beta = 0.5
        beta_sum += step_beta

        with torch.no_grad():
            fg = (pseudo_label != 0).float()
            disagree = (prob_s1_w.argmax(1) != prob_s2_w.argmax(1)).float()
            batch_disagree = (disagree * fg).sum() / fg.sum().clamp_min(1.0)

        loss = (loss_s1.sum() + loss_s2.sum())   # 标量

        loss.backward()
        optim.step()

        ce1_sum += loss_ce_s1.item()
        ce2_sum += loss_ce_s2.item()
        loss1_sum += loss_s1.item()
        loss2_sum += loss_s2.item()
        ce_loss += (loss_ce_s1.item() + loss_ce_s2.item())
        cons_loss += loss_cons_s2.item() * args.cons_lambda
        disagree_sum += batch_disagree.item()
        total_loss += loss.item()
        num_batches += 1
        # update teacher with the current per-batch beta
        update_ema(model_t, model_s1, model_s2,
                   alpha=args.model_ema_rate, beta=step_beta)

    n = max(num_batches, 1)
    return (ce_loss / n,
            cons_loss / n,
            sam_loss_sum / sam_steps if sam_steps > 0 else 0.0,
            disagree_sum / n,
            total_loss / n,
            ce1_sum / n,
            ce2_sum / n,
            loss1_sum / n,
            loss2_sum / n,
            beta_sum / n)


def evaluate(model, data_loader):
    return _metrics_evaluate(model, data_loader, NUM_CLASSES, NAMES,
                             skip_empty_slices=args.skip_empty_slices)


import json
def main():
    # ---------- 读取 K-fold 划分 ----------
    if args.fold_json is not None and args.fold_id is not None:
        with open(args.fold_json, 'r') as f:
            folds = json.load(f)
        fold = folds[args.fold_id]
        train_patients = fold['train']
        val_patients   = fold['val']
        test_patients  = fold['test']

        print(f'=== Fold {args.fold_id} ===')
        print(f'train patients ({len(train_patients)}): {train_patients}')
        print(f'val patients   ({len(val_patients)}): {val_patients}')
        print(f'test patients  ({len(test_patients)}): {test_patients}')

        # 安全检查
        assert len(set(train_patients) & set(val_patients)) == 0
        assert len(set(train_patients) & set(test_patients)) == 0
        assert len(set(val_patients)   & set(test_patients)) == 0
        print('✅ no patient overlap')

        fold_dir = f'fold{args.fold_id}'
    else:
        train_patients = None
        val_patients   = None
        test_patients  = None
        fold_dir = 'full'

    here = osp.dirname(osp.abspath(__file__))
    if args.out_root is not None:
        out_base = osp.abspath(args.out_root)
    else:
        out_base = osp.join(here, 'logs_target')
    args.out = osp.join(out_base, args.dataset, args.target,
                    args.note, fold_dir)
    if not osp.exists(args.out):
        os.makedirs(args.out)
    args.out_file = open(osp.join(args.out, 'result.txt'), 'w')
    args.loss_file = open(osp.join(args.out, 'loss.txt'), 'w')
    args.out_file.write(' '.join(sys.argv) + '\n')
    # args.out_file.write(print_args(args) + '\n')
    args.out_file.flush()

    # dataset
    img_dir = osp.join(args.data_dir, 'train', 'img', args.target)
    lab_dir = osp.join(args.data_dir, 'train', 'lab', args.target)


    dataset_train = mms_dataloader.niiDataset_2transform_split(
        source_img=img_dir, source_lab=lab_dir,
        dataset=args.dataset, phase='train', mode='target',
        patient_list=train_patients)          # ← 加这行
    dataset_val = mms_dataloader.niiDataset_2transform_split(
        source_img=img_dir, source_lab=lab_dir,
        dataset=args.dataset, phase='val', mode='target',
        patient_list=val_patients)            # ← 加这行
    dataset_test = mms_dataloader.niiDataset_2transform_split(
        source_img=img_dir, source_lab=lab_dir,
        dataset=args.dataset, phase='test', mode='target',
        patient_list=test_patients)           # ← 加这行

    train_loader = DataLoader(dataset_train, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(dataset_val, batch_size=1, shuffle=False, num_workers=2)
    test_loader = DataLoader(dataset_test, batch_size=1, shuffle=False, num_workers=2)

    # model  4 classes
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

    optim = torch.optim.Adam(
        itertools.chain(
            model_s1.parameters(),
            model_s2.parameters(),
        ),
        lr=args.lr, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=args.lr_decrease_epoch, gamma=args.lr_decrease_rate)

    model_s1.train()
    model_s2.train()
    model_t.train()
    for param in model_t.parameters():
        param.requires_grad = False

    args.out_file.write(log_str + '\n')
    args.out_file.flush()

    sam_log = ('==> S1 SAM-Med2D supervision: use_sam {} weight {:.3f} '
               'warmup {} sample_times {}'.format(
                   args.use_sam, args.sam_loss_weight, args.sam_warmup_epochs,
                   args.sample_times))
    if args.ema_beta_mode == 'fixed':
        beta_desc = '0.500 (fixed)'
    else:
        beta_desc = ('loss-balanced on total loss, [{:.2f}, {:.2f}] '
                     'warmup {} momentum {}'.format(
                         args.ema_beta_min, args.ema_beta_max,
                         args.ema_beta_warmup_epochs, args.ema_beta_momentum))
    beta_log = ('==> teacher EMA: alpha {:.3f} beta_mode {} beta {}'.format(
        args.model_ema_rate, args.ema_beta_mode, beta_desc))
    for _line in (sam_log, beta_log):
        print(_line)
        args.out_file.write(_line + '\n')
    args.out_file.flush()

    last_beta = 0.5
    for epoch in range(args.epoch):
        (ce_loss, cons_loss, sam_loss, disagree, epoch_loss,
         ce1_mean, ce2_mean, loss1_mean, loss2_mean,
         beta_mean) = adapt_epoch(
            epoch, model_t, model_s1, model_s2, last_beta,
            optim, train_loader, args)
        last_beta = beta_mean

        scheduler.step()

        log_str = ('epoch {}/{}: ce_loss {:.6f} (s1 {:.6f} s2 {:.6f}) '
                   'loss_s1 {:.6f} loss_s2 {:.6f} cons_loss {:.6f} '
                   'sam_loss {:.6f} beta {:.3f} disagree {:.4f} '
                   'total_loss {:.6f}').format(
                       epoch + 1, args.epoch, ce_loss, ce1_mean, ce2_mean,
                       loss1_mean, loss2_mean, cons_loss, sam_loss,
                       beta_mean, disagree, epoch_loss)
        print(log_str)
        args.loss_file.write(log_str + '\n')
        args.loss_file.flush()

        if args.interval_valid > 0 and (epoch + 1) % args.interval_valid == 0:
            log_str = '\nepoch {}/{}:'.format(epoch + 1, args.epoch)
            print(log_str)
            args.out_file.write(log_str + '\n')
            args.out_file.flush()

            res_str_t = format_result('Teacher val', epoch + 1, *evaluate(model_t, val_loader))
            print(res_str_t)
            args.out_file.write(res_str_t + '\n')
            args.out_file.flush()

            res_str_t = format_result('Teacher Test', epoch + 1, *evaluate(model_t, test_loader))
            print(res_str_t)
            args.out_file.write(res_str_t + '\n')
            args.out_file.flush()


if __name__ == '__main__':
    main()
