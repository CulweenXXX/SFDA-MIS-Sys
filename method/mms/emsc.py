import argparse
from torch import Tensor
from utils.metrics import *
from utils.metrics import evaluate as _metrics_evaluate
from utils.tools import str2bool

parser = argparse.ArgumentParser()
parser.add_argument('-g', '--gpu', type=str, default='0')
parser.add_argument('--model-file', type=str, default='logs_train/mms/checkpoint_80.pth.tar')  # source weight path

parser.add_argument('--model', type=str, default='Deeplab', help='Deeplab')
parser.add_argument('--out-stride', type=int, default=16)
parser.add_argument('--sync-bn', type=bool, default=True)
parser.add_argument('--freeze-bn', type=bool, default=False)
parser.add_argument('--epoch', type=int, default=20)
parser.add_argument('--lr', type=float, default=5e-4)
parser.add_argument('--lr-decrease-rate', type=float, default=0.9, help='ratio multiplied to initial lr')
parser.add_argument('--lr-decrease-epoch', type=int, default=1, help='interval epoch number for lr decrease')

parser.add_argument('--data-dir', default='/data0/grchen/Data/M&MS')
parser.add_argument('--dataset', type=str, default='mms')
parser.add_argument('--target', type=str, default='B', help='target domain (B/C/D)')
parser.add_argument('--batch-size', type=int, default=3)

parser.add_argument('--beta', type=float, default=0.6, help='contribution of student 1 when updating the teacher')
parser.add_argument('--intensity', type=float, default=0.3, help='base intensity of the injected noise')
parser.add_argument('--difficulty-interval', type=int, default=10, help='interval epoch number for re-scoring difficulty')
parser.add_argument('--margin', type=float, default=1.0, help='weight of the adaptive margin loss')
parser.add_argument('--margin-max', type=float, default=0.1, help='maximum adaptive margin')
parser.add_argument('--seg-1', type=float, default=0.3, help='weight of the hard-set segmentation loss')
parser.add_argument('--seg-2', type=float, default=0.5, help='weight of the easy-set segmentation loss')

parser.add_argument('--model-ema-rate', type=float, default=0.98)
parser.add_argument('--pseudo-label-threshold', type=float, default=0.75)
parser.add_argument('--note', type=str, default='descript')
parser.add_argument('--interval-valid', type=int, default=1)
parser.add_argument('--skip-empty-slices', type=str2bool, default=False,
                    help='skip slices without foreground GT during evaluation')

parser.add_argument('--fold-json', type=str, default=None,
                    help='K-fold 划分文件路径，如 kfold_splits/mms/kfold_B.json')
parser.add_argument('--fold-id', type=int, default=None,
                    help='当前折号（0 ~ K-1）')
args = parser.parse_args()

import os

os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import os.path as osp
import json
import math

import numpy as np
import torch.nn.functional as F

import torch
import torch.nn as nn
torch.backends.cudnn.enabled = False
from torch.utils.data import DataLoader
from dataloaders import mms_dataloader
import networks.deeplabv3 as netd
import torch.backends.cudnn as cudnn
import random
import sys

try:
    from external import clip
except ImportError:
    clip = None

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

TEXT_PROMPTS = [
    "The left ventricle (LV) is a thick-walled, roughly circular chamber that appears dark in late-diastolic cardiac MRI due to blood pooling.",
    "The right ventricle (RV) is crescent-shaped and wraps around the left ventricle, with thinner myocardial walls compared to the LV.",
    "The myocardium (MYO) is the muscular tissue between the LV and RV, appearing as a mid-gray ring surrounding the dark blood pool of the left ventricle.",
    "Segment the short-axis cardiac MRI slice into three regions: the dark lumen of the left ventricle (LV), the surrounding gray myocardium (MYO), and the adjacent crescent-shaped right ventricle (RV).",
    "The LV cavity is centrally located and larger than the RV, while the myocardium forms a continuous band separating the two ventricles.",
    "In end-diastole, the LV is fully filled with blood (appearing black), and the compact myocardium shows homogeneous intensity without scar or thinning.",
]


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
                             skip_empty_slices=args.skip_empty_slices)


def unpack_sample(sample):
    if isinstance(sample, (tuple, list)):
        return sample[0]
    return sample


def reshape_input(x):
    if len(x.shape) == 5:
        N, C, D, H, W = x.shape
        x = x.permute(0, 2, 1, 3, 4).contiguous().view(N * D, C, H, W)
    return x


def slice_name(names, depth):
    names_slice = []
    for name in names:
        names_slice += [f'slice_{i:02d}_{name}' for i in range(depth)]
    return names_slice


def compute_entropy(logits):
    prob = F.softmax(logits, dim=1)
    return -torch.sum(prob * torch.log(prob + 1e-8), dim=1)


@torch.no_grad()
def select_samples_mms(model_t, data_loader):
    difficulty_dict = {}
    model_t.eval()

    for sample in data_loader:
        sample = unpack_sample(sample)
        image = sample['image']
        if torch.cuda.is_available():
            image = image.cuda()

        D = image.size(2)
        image = reshape_input(image)
        logits = model_t(image)['out']
        entropy_score = compute_entropy(logits).mean(dim=(1, 2))

        for idx, name in enumerate(slice_name(sample['img_name'], D)):
            difficulty_dict[name] = entropy_score[idx].item()

    model_t.train()
    return difficulty_dict


def split_dataset_by_difficulty(difficulty_dict, ratio_easy=0.5):
    sorted_items = sorted(difficulty_dict.items(), key=lambda x: x[1])
    n_easy = int(len(sorted_items) * ratio_easy)

    easy_set = set(name for name, _ in sorted_items[:n_easy])
    hard_set = set(name for name, _ in sorted_items[n_easy:])
    return easy_set, hard_set


def split_batch_by_difficulty(batch, easy_set, hard_set):
    batch_easy = {'image': [], 'img_name': []}
    batch_hard = {'image': [], 'img_name': []}

    for i in range(len(batch['img_name'])):
        name = batch['img_name'][i]
        image = batch['image'][i]

        if name in easy_set:
            batch_easy['image'].append(image)
            batch_easy['img_name'].append(name)
        elif name in hard_set:
            batch_hard['image'].append(image)
            batch_hard['img_name'].append(name)

    def stack_batch(b):
        if len(b['image']) == 0:
            return None
        b['image'] = torch.stack(b['image'], dim=0)
        return b

    return stack_batch(batch_easy), stack_batch(batch_hard)


def select_corresponding_teacher_outputs(img_names_subset, full_names, full_tensor):
    name_to_idx = {name: i for i, name in enumerate(full_names)}
    selected = [full_tensor[name_to_idx[name]] for name in img_names_subset]
    return torch.stack(selected, dim=0)


def inject_gaussian_noise(imgs, level='strong', intensity=0.1):
    if level == 'strong':
        std = 0.1
    elif level == 'light':
        std = 0.05
    else:
        std = 1.0

    noise = torch.randn_like(imgs) * std
    imgs_aug = imgs + noise * intensity
    return torch.clamp(imgs_aug, -1.0, 1.0)


def inject_clip_noise(imgs, clip_model, text_prompts, intensity=0.1):
    if clip_model is None:
        return inject_gaussian_noise(imgs, level='strong', intensity=intensity)

    with torch.no_grad():
        text_tokens = clip.tokenize(text_prompts).to(imgs.device)
        text_feats = clip_model.encode_text(text_tokens)
        text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
        avg_text_feat = text_feats.mean(dim=0, keepdim=True)

        resized_imgs = F.interpolate(imgs, size=(224, 224), mode='bilinear', align_corners=False)
        if resized_imgs.shape[1] == 1:
            resized_imgs = resized_imgs.repeat(1, 3, 1, 1)

        img_feats = clip_model.encode_image(resized_imgs)
        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)

        direction = (avg_text_feat - img_feats).unsqueeze(2).unsqueeze(3)
        direction = direction.expand(-1, -1, imgs.shape[2], imgs.shape[3])
        direction = F.interpolate(direction, size=imgs.shape[2:], mode='bilinear', align_corners=False)
        direction = direction[:, :imgs.shape[1], :, :]

        imgs_aug = imgs + intensity * direction
        return torch.clamp(imgs_aug, -1.0, 1.0)


def inject_noise_dynamic(epoch, total_epoch, imgs, level='strong', mode='gaussian',
                         clip_model=None, text_prompt=None, base_intensity=0.3,
                         min_thresh=0.1):
    process = epoch / total_epoch
    intensity = base_intensity - (base_intensity - min_thresh) * process

    if len(imgs.shape) == 3:
        imgs = imgs.unsqueeze(0)

    if mode == 'clip':
        return inject_clip_noise(imgs, clip_model, text_prompt, intensity)
    return inject_gaussian_noise(imgs, level, intensity)


def stu_constrain(prediction_s1_sigmoid, prediction_s2_sigmoid, eps=1e-8):
    prediction_s1_sigmoid = torch.clamp(prediction_s1_sigmoid, eps, 1 - eps)
    prediction_s2_sigmoid = torch.clamp(prediction_s2_sigmoid, eps, 1 - eps)

    mean_pred = 0.5 * (prediction_s1_sigmoid + prediction_s2_sigmoid)

    kl1 = F.kl_div(torch.log(prediction_s1_sigmoid), mean_pred, reduction='none')
    kl2 = F.kl_div(torch.log(prediction_s2_sigmoid), mean_pred, reduction='none')

    js = 0.5 * (kl1 + kl2)
    return js.mean()


def adaptive_margin_loss(student_sigmoid, teacher_sigmoid, epoch, total_epochs, threshold,
                         margin_max=0.1, eps=1e-8):
    margin = (epoch / total_epochs) * margin_max

    teacher_sigmoid = torch.clamp(teacher_sigmoid, eps, 1 - eps)
    student_sigmoid = torch.clamp(student_sigmoid, eps, 1 - eps)

    pos_mask = (teacher_sigmoid >= threshold).float()
    neg_mask = (teacher_sigmoid < threshold).float()

    loss_pos = F.relu((teacher_sigmoid + margin) - student_sigmoid) * pos_mask
    loss_neg = F.relu(student_sigmoid - (teacher_sigmoid - margin)) * neg_mask

    return (loss_pos + loss_neg).mean()


@torch.no_grad()
def update_ema_variables_two_model(model_s1, model_s2, model_t, alpha=0.98, beta=0.5):
    for tea_param, stu1_param, stu2_param in zip(model_t.parameters(),
                                                model_s1.parameters(),
                                                model_s2.parameters()):
        tea_param.data = tea_param.data.clone() * alpha + \
            (beta * stu1_param.data.clone() + (1 - beta) * stu2_param.data.clone()) * (1 - alpha)


class LossHistorySmoother:
    def __init__(self, window_size=5):
        self.window_size = window_size
        self.history = []

    def update(self, value):
        self.history.append(value)
        if len(self.history) > self.window_size:
            self.history.pop(0)

    def mean(self):
        if not self.history:
            return 'empty'
        return sum(self.history) / len(self.history)

    def std(self):
        if not self.history:
            return 'empty'
        mean_val = self.mean()
        variance = sum((x - mean_val) ** 2 for x in self.history) / len(self.history)
        return math.sqrt(variance)

    def z_score(self, value):
        if not self.history or self.std() == 0:
            return 0.0
        return abs((value - self.mean()) / self.std())

    def delta(self):
        if len(self.history) < 2:
            return 0.0
        return self.history[-1] - self.history[0]

    def reset(self, window_size=5):
        self.window_size = window_size
        self.history = []


def adapt_epoch(epoch, clip_model, model_t, model_s_1, model_s_2, easy_set, hard_set,
                loss_history_easy, loss_history_hard, optim, train_loader, args):

    ce1_loss = 0.0
    ce2_loss = 0.0
    cons_loss = 0.0
    margin_loss = 0.0
    total_loss = 0.0
    num_batches = 0

    for sample in train_loader:
        sample = unpack_sample(sample)
        image = sample['image']
        if torch.cuda.is_available():
            image = image.cuda()

        D = image.size(2)
        image = reshape_input(image)
        img_names = slice_name(sample['img_name'], D)

        batch = {'image': image, 'img_name': img_names}
        batch_easy, batch_hard = split_batch_by_difficulty(batch, easy_set, hard_set)

        predictions_stu_s1 = model_s_1(image)['out']
        predictions_stu_s2 = model_s_2(image)['out']
        with torch.no_grad():
            predictions_tea_w = model_t(image)['out']
            probs_tes: Tensor = torch.softmax(predictions_tea_w, dim=1)
        pseudo_labels = torch.argmax(predictions_tea_w, dim=1).long()

        if batch_hard is not None:
            imgs_s1 = batch_hard['image']
            pseudo_labels_s1 = select_corresponding_teacher_outputs(
                batch_hard['img_name'], img_names, pseudo_labels)

            single_hard = imgs_s1.shape[0] == 1
            if single_hard:
                model_s_1.eval()

            with torch.no_grad():
                preds_s1_raw = model_s_1(imgs_s1)['out']

            if loss_history_hard.mean() != 'empty' and \
                    loss_history_hard.z_score(loss_history_hard.history[-1]) < 0.5 and \
                    epoch >= args.epoch * 0.5:
                imgs_s1 = inject_noise_dynamic(epoch, args.epoch, imgs_s1, level='other',
                                               mode='gaussian', clip_model=clip_model,
                                               text_prompt=TEXT_PROMPTS,
                                               base_intensity=args.intensity)

            preds_s1 = model_s_1(imgs_s1)['out']
            loss_seg_1_raw = F.cross_entropy(preds_s1_raw, pseudo_labels_s1)
            loss_seg_1 = F.cross_entropy(preds_s1, pseudo_labels_s1)

            if single_hard:
                model_s_1.train()
        else:
            loss_seg_1_raw = torch.tensor(0., device=image.device)
            loss_seg_1 = torch.tensor(0., device=image.device)

        if batch_easy is not None:
            imgs_s2 = batch_easy['image']
            pseudo_labels_s2 = select_corresponding_teacher_outputs(
                batch_easy['img_name'], img_names, pseudo_labels)

            single_easy = imgs_s2.shape[0] == 1
            if single_easy:
                model_s_2.eval()

            with torch.no_grad():
                preds_s2_raw = model_s_2(imgs_s2)['out']

            if loss_history_easy.mean() != 'empty' and \
                    loss_history_easy.z_score(loss_history_easy.history[-1]) < 2.0 and \
                    loss_history_easy.delta() < 0:
                imgs_s2 = inject_noise_dynamic(epoch, args.epoch, imgs_s2, level='strong',
                                               mode='clip', clip_model=clip_model,
                                               text_prompt=TEXT_PROMPTS,
                                               base_intensity=args.intensity)

            preds_s2 = model_s_2(imgs_s2)['out']
            loss_seg_2_raw = F.cross_entropy(preds_s2_raw, pseudo_labels_s2)
            loss_seg_2 = F.cross_entropy(preds_s2, pseudo_labels_s2)

            if single_easy:
                model_s_2.train()
        else:
            loss_seg_2_raw = torch.tensor(0., device=image.device)
            loss_seg_2 = torch.tensor(0., device=image.device)

        probs_stu_s1 = torch.softmax(predictions_stu_s1, dim=1)
        probs_stu_s2 = torch.softmax(predictions_stu_s2, dim=1)

        loss_ce1 = args.seg_1 * loss_seg_1
        loss_ce2 = args.seg_2 * loss_seg_2
        loss_consist = stu_constrain(probs_stu_s1, probs_stu_s2.detach())
        loss_margin = args.margin * adaptive_margin_loss(
            probs_stu_s2, probs_tes.detach(), epoch, args.epoch, args.pseudo_label_threshold,
            margin_max=args.margin_max)

        loss = loss_ce1 + loss_ce2 + loss_consist + loss_margin

        loss_history_easy.update(loss_seg_2_raw.item())
        loss_history_hard.update(loss_seg_1_raw.item())

        loss.backward()
        optim.step()
        optim.zero_grad()

        update_ema_variables_two_model(model_s_1, model_s_2, model_t,
                                       alpha=args.model_ema_rate, beta=args.beta)

        ce1_loss += loss_ce1.item()
        ce2_loss += loss_ce2.item()
        cons_loss += loss_consist.item()
        margin_loss += loss_margin.item()
        total_loss += loss.item()
        num_batches += 1

    if num_batches == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    return (ce1_loss / num_batches, ce2_loss / num_batches, cons_loss / num_batches,
            margin_loss / num_batches, total_loss / num_batches)


def build_model(args):
    model = netd.DeepLab(num_classes=NUM_CLASSES, backbone='mobilenet', output_stride=args.out_stride,
                         sync_bn=args.sync_bn, freeze_bn=args.freeze_bn)
    if torch.cuda.is_available():
        model = model.cuda()

    checkpoint = torch.load(args.model_file)
    model_state_dict = checkpoint['model_state_dict']
    model_state_dict = {k.replace('module.', '') if k.startswith('module.') else k: v
                        for k, v in model_state_dict.items()}
    filtered_state_dict = {k: v for k, v in model_state_dict.items() if k in model.state_dict()}
    model.load_state_dict(filtered_state_dict, strict=False)

    if (args.gpu).find(',') != -1:
        model = torch.nn.DataParallel(model, device_ids=[0, 1])
    return model


def log_and_write(log_str, out_file):
    print(log_str)
    out_file.write(log_str + '\n')
    out_file.flush()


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
        print('no patient overlap')

        # 输出目录：{note}/fold_{fold_id}
        fold_dir = f'fold_{args.fold_id}'
    else:
        train_patients = None
        val_patients   = None
        test_patients  = None
        fold_dir = 'full'

    here = '/data0/grchen/SFDA_MIS_TestSys'
    args.out = osp.join(here, 'logs_target', args.dataset, args.target, args.note, fold_dir)
    if not osp.exists(args.out):
        os.makedirs(args.out)
    args.out_file = open(osp.join(args.out, 'result.txt'), 'w')
    args.loss_file = open(osp.join(args.out, 'loss.txt'), 'w')
    args.out_file.write(' '.join(sys.argv) + '\n')
    args.out_file.flush()

    # dataset
    img_dir = osp.join(args.data_dir, 'train', 'img', args.target)
    lab_dir = osp.join(args.data_dir, 'train', 'lab', args.target)

    dataset_train = mms_dataloader.niiDataset_2transform_split(source_img=img_dir, source_lab=lab_dir,
                                                         dataset=args.dataset, phase='train', mode='target',
                                                         patient_list=train_patients)
    dataset_val = mms_dataloader.niiDataset_2transform_split(source_img=img_dir, source_lab=lab_dir,
                                                         dataset=args.dataset, phase='val', mode='target',
                                                         patient_list=val_patients)
    dataset_test = mms_dataloader.niiDataset_2transform_split(source_img=img_dir, source_lab=lab_dir,
                                                             dataset=args.dataset, phase='test', mode='target',
                                                             patient_list=test_patients)

    train_loader = DataLoader(dataset_train, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(dataset_val, batch_size=1, shuffle=False, num_workers=2)
    test_loader = DataLoader(dataset_test, batch_size=1, shuffle=False, num_workers=2)

    print(f'训练loader的迭代次数 : {len(train_loader)}')
    print(f'验证loader的迭代次数 : {len(val_loader)}')
    print(f'测试loader的迭代次数 : {len(test_loader)}')

    # model  4 classes
    model_s_1 = build_model(args)
    model_s_2 = build_model(args)
    model_t = build_model(args)

    log_str = '==> Loading %s model file: %s' % (model_t.__class__.__name__, args.model_file)
    log_and_write(log_str, args.out_file)

    clip_model = None
    if clip is not None:
        clip_model, _ = clip.load('ViT-B/32')
        if torch.cuda.is_available():
            clip_model = clip_model.cuda()
        clip_model.eval()
    else:
        log_str = 'clip package not found: fallback to gaussian noise only'
        log_and_write(log_str, args.out_file)

    optim = torch.optim.Adam(list(model_s_1.parameters()) + list(model_s_2.parameters()),
                             lr=args.lr, betas=(0.9, 0.99))
    scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=args.lr_decrease_epoch,
                                                gamma=args.lr_decrease_rate)

    model_s_1.train()
    model_s_2.train()
    model_t.train()
    for param in model_t.parameters():
        param.requires_grad = False

    # res_str = format_result('Source Only', 0, *evaluate(model_t, test_loader))
    # log_and_write(res_str, args.out_file)

    loss_history_easy = LossHistorySmoother()
    loss_history_hard = LossHistorySmoother()
    difficulty_interval = args.difficulty_interval
    difficulty_dict = None
    dynamic_ratio = 0.4

    for epoch in range(args.epoch):
        if difficulty_dict is None or epoch % difficulty_interval == 0:
            difficulty_dict = select_samples_mms(model_t, train_loader)
            dynamic_ratio = 0.4 + (epoch / args.epoch) * 0.2

        easy_set, hard_set = split_dataset_by_difficulty(difficulty_dict, ratio_easy=dynamic_ratio)
        ce1_loss, ce2_loss, cons_loss, margin_loss, epoch_loss = adapt_epoch(
            epoch, clip_model, model_t, model_s_1, model_s_2, easy_set, hard_set,
            loss_history_easy, loss_history_hard, optim, train_loader, args)

        scheduler.step()

        log_str = ('epoch {}/{}: ce1_loss {:.6f} ce2_loss {:.6f} cons_loss {:.6f} '
                   'margin_loss {:.6f} total_loss {:.6f}').format(
            epoch + 1, args.epoch, ce1_loss, ce2_loss, cons_loss, margin_loss, epoch_loss)
        print(log_str)
        args.loss_file.write(log_str + '\n')
        args.loss_file.flush()

        if (epoch + 1) % args.interval_valid == 0:
            log_str = '\nepoch {}/{}:'.format(epoch + 1, args.epoch)
            log_and_write(log_str, args.out_file)

            res_str = format_result('Teacher Val', epoch + 1, *evaluate(model_t, val_loader))
            log_and_write(res_str, args.out_file)

            args.out_file.write('-' * 32 + '\n')
            args.out_file.flush()

            res_str = format_result('Teacher Test', epoch + 1, *evaluate(model_t, test_loader))
            log_and_write(res_str, args.out_file)

        if (epoch + 1) == args.epoch * 0.5:
            difficulty_interval = max(1, difficulty_interval // 2)

    torch.save({'model_state_dict': model_t.state_dict()},
               osp.join(args.out, 'after_adaptation.pth.tar'))


if __name__ == '__main__':
    main()
