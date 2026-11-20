import os
import re
import torch
import numpy as np
import surface_distance as surfdist
import torch.nn.functional as F

def format_result(name, epoch, class_names, dice_means, dice_stds, assd_means, assd_stds,
                  hd95_means, hd95_stds, mean_dice, mean_dice_std,
                  mean_assd, mean_assd_std, mean_hd95, mean_hd95_std):
    class_names = list(class_names)
    n = len(dice_means)
    if len(class_names) == n + 1:
        class_names = class_names[1:]
    elif len(class_names) > n:
        class_names = class_names[len(class_names) - n:]

    def _format_metric(metric_name, means, stds, mean, mean_std, scale, ndigits):
        per_class = ' '.join(
            '{}: {:.{p}f}\u00b1{:.{p}f}'.format(nm, m * scale, s * scale, p=ndigits)
            for nm, m, s in zip(class_names, means, stds)
        )
        return '{} {} {} - {}, Mean ({}): {:.{p}f}\u00b1{:.{p}f}'.format(
            name, epoch, metric_name, per_class, ','.join(class_names),
            mean * scale, mean_std * scale, p=ndigits)

    res_str = _format_metric('Dice', dice_means, dice_stds, mean_dice, mean_dice_std, 100.0, 2)
    res_str += '\n' + _format_metric('ASSD', assd_means, assd_stds, mean_assd, mean_assd_std, 1.0, 4)
    res_str += '\n' + _format_metric('HD95', hd95_means, hd95_stds, mean_hd95, mean_hd95_std, 1.0, 4)
    return res_str


def _dice_volume(mask_pred, mask_gt):
    """体数据 3D Dice；两者皆空时返回 NaN（对齐 CCRC cal_dice_score 语义）。"""
    mask_pred = np.asarray(mask_pred, dtype=bool)
    mask_gt = np.asarray(mask_gt, dtype=bool)
    denom = mask_pred.sum() + mask_gt.sum()
    if denom == 0:
        return np.nan
    inter = np.logical_and(mask_pred, mask_gt).sum()
    return 2.0 * inter / denom


def _assd_volume(mask_pred, mask_gt, spacing_mm=(1.0, 1.0, 1.0)):
    """体数据 3D ASSD（使用真实 spacing）；任一方为空时返回 NaN。"""
    mask_pred = np.asarray(mask_pred, dtype=bool)
    mask_gt = np.asarray(mask_gt, dtype=bool)
    if mask_pred.sum() == 0 or mask_gt.sum() == 0:
        return np.nan
    sd = surfdist.compute_surface_distances(mask_gt, mask_pred, spacing_mm=spacing_mm)
    val = surfdist.compute_average_surface_distance(sd)
    if isinstance(val, (tuple, list)):
        val = 0.5 * (float(val[0]) + float(val[1]))
    return float(val)


def _hd95_volume(mask_pred, mask_gt, spacing_mm=(1.0, 1.0, 1.0)):
    """体数据 3D HD95（使用真实 spacing）；任一方为空时返回 NaN。"""
    mask_pred = np.asarray(mask_pred, dtype=bool)
    mask_gt = np.asarray(mask_gt, dtype=bool)
    if mask_pred.sum() == 0 or mask_gt.sum() == 0:
        return np.nan
    sd = surfdist.compute_surface_distances(mask_gt, mask_pred, spacing_mm=spacing_mm)
    val = surfdist.compute_robust_hausdorff(sd, 95)
    if isinstance(val, (tuple, list)):
        val = 0.5 * (float(val[0]) + float(val[1]))
    return float(val)


def _model_logits(model, image):
    out = model(image)
    if isinstance(out, dict):
        return out['out']
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


def collect_predictions_mms(model, val_loader, skip_empty_slices=True):
    """MMS：dict sample，返回逐 volume 的 logits [C,H,W,D]、GT [1,H,W,D] 与 spacing。"""
    model.eval()
    pred_results_list = []
    gt_segs_list = []
    spacing_list = []
    with torch.no_grad():
        for sample in val_loader:
            image = sample['image'].cuda()
            label = sample['label'].cuda().long()

            spacing = sample.get('spacing', None)
            if spacing is not None:
                spacing = np.asarray(
                    spacing.detach().cpu() if torch.is_tensor(spacing) else spacing,
                    dtype=np.float64,
                ).reshape(-1)[:3]
                spacing = tuple(float(v) for v in spacing)

            if image.dim() == 5:
                B, C, D, H, W = image.shape
                image = image.permute(0, 2, 1, 3, 4).contiguous().view(B * D, C, H, W)
                label = label.permute(0, 2, 1, 3, 4).contiguous().view(B * D, 1, H, W)

            predictions = _model_logits(model, image)
            preds, targets = [], []
            for i in range(predictions.shape[0]):
                if skip_empty_slices and label[i].sum() == 0:
                    continue
                preds.append(predictions[i].detach().cpu())
                targets.append(label[i].detach().cpu())

            if len(preds) == 0:
                continue
            pred_results_list.append(torch.stack(preds, dim=-1))
            gt_segs_list.append(torch.stack(targets, dim=-1))

            if skip_empty_slices:
                # 丢弃空 slice 后 z 轴不再等距，真实 spacing 失效
                if spacing is not None:
                    print('[collect_predictions_mms] WARNING: skip_empty_slices=True, '
                          'spacing is not valid for the collapsed z-axis; fallback to (1,1,1).')
                spacing_list.append(None)
            else:
                spacing_list.append(spacing)

    model.train()
    return pred_results_list, gt_segs_list, spacing_list


def _extract_batch(sample):
    """兼容 dict / tuple 两种 dataloader 返回格式。"""
    if isinstance(sample, dict):
        return (sample['image'], sample['label'],
                sample.get('img_name', sample.get('case_name')),
                sample.get('spacing'))
    image, label = sample[0], sample[1]
    names = sample[2] if len(sample) > 2 else None
    spacing = sample[3] if len(sample) > 3 else None
    return image, label, names, spacing


def _as_spacing(spacing):
    if spacing is None:
        return None
    if torch.is_tensor(spacing):
        spacing = spacing.detach().cpu().numpy()
    try:
        spacing = np.asarray(spacing, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if spacing.size < 3:
        return None
    return tuple(float(v) for v in spacing[:3])


_SLICE_RE = re.compile(r'^(?P<case>.+)_(?P<idx>\d+)$')


def _parse_case_slice(name):
    """把切片名解析成 (病例名, 切片序号)。

    - ct_train_1003_image_0000.npy -> ('ct_1003', 0)   # MM-WHS
    - 0002_23.npz                  -> ('0002', 23)     # Abdomen
    - 其他无法解析的名字            -> (stem, 0)
    """
    stem = os.path.basename(str(name))
    for ext in ('.npy', '.npz'):
        if stem.endswith(ext):
            stem = stem[:-len(ext)]
            break
    parts = stem.split('_')
    if len(parts) >= 5 and parts[3] == 'image':
        try:
            return '{}_{}'.format(parts[0], parts[2]), int(parts[4])
        except ValueError:
            pass
    m = _SLICE_RE.match(stem)
    if m:
        return m.group('case'), int(m.group('idx'))
    return stem, 0


def _collect_predictions_by_case(model, val_loader, skip_empty_slices=True):
    """按病例把 2D 切片预测拼回 3D volume（MM-WHS / Abdomen 共用）。

    返回 (pred_list, gt_list, spacing_list)：
    - pred: [C, H, W, D] logits
    - gt:   [H, W, D] 整数标签图
    - spacing: [H, W, D] 轴序的 (sp_y, sp_x, sp_z)，未知时为 None

    数据集按 2D 切片返回，需要根据 img_name 里的患者 ID 与切片序号把切片
    重新拼回 volume，并按 slice_idx 排序，不能依赖 batch 内顺序。
    """
    model.eval()
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    case_slices = {}    # case_name -> [(slice_idx, pred, gt), ...]
    case_spacing = {}

    with torch.no_grad():
        for sample in val_loader:
            image, label, names, spacing = _extract_batch(sample)
            if names is None:
                names = [str(i) for i in range(image.shape[0])]
            elif isinstance(names, str):
                names = [names]

            spacing = _as_spacing(spacing)
            is_volume = image.dim() == 5
            if is_volume:
                B, C, D, H, W = image.shape
                image = image.permute(0, 2, 1, 3, 4).contiguous().view(B * D, C, H, W)
                if label.dim() == 5:
                    label = label.permute(0, 2, 1, 3, 4).contiguous().view(B * D, H, W)
                else:
                    label = label.reshape(B * D, H, W)
            else:
                B, D = image.shape[0], 1

            predictions = _model_logits(model, image.to(device)).detach().cpu()
            target_map = label.detach().cpu().long()

            for b in range(B):
                case_name, base_idx = _parse_case_slice(names[b])
                case_spacing.setdefault(case_name, spacing)
                for d in range(D):
                    flat = b * D + d
                    if skip_empty_slices and target_map[flat].sum() == 0:
                        continue
                    idx = base_idx + d if is_volume else base_idx
                    case_slices.setdefault(case_name, []).append(
                        (idx, predictions[flat], target_map[flat]))

    pred_results_list = []
    gt_segs_list = []
    spacing_list = []
    for case_name in sorted(case_slices):
        slices = sorted(case_slices[case_name], key=lambda item: item[0])
        pred_results_list.append(torch.stack([item[1] for item in slices], dim=-1))
        gt_segs_list.append(torch.stack([item[2] for item in slices], dim=-1))
        spacing_list.append(case_spacing.get(case_name))

    model.train()
    return pred_results_list, gt_segs_list, spacing_list


def collect_predictions_mmwhs(model, val_loader, skip_empty_slices=True):
    """MM-WHS：按病例拼回 3D volume 后评估。"""
    return _collect_predictions_by_case(model, val_loader, skip_empty_slices)


def collect_predictions_abdomen(model, val_loader, skip_empty_slices=True):
    """Abdomen：按患者把 2D 切片拼回 3D volume，与 SFDA 的 3D 评估口径一致。"""
    return _collect_predictions_by_case(model, val_loader, skip_empty_slices)


def _to_index_volume(pred, gt):
    if torch.is_tensor(pred):
        pred = pred.detach().cpu()
        if pred.dim() == 4:
            pred = pred.argmax(dim=0)
        pred = pred.numpy()
    else:
        pred = np.asarray(pred)
        if pred.ndim == 4:
            pred = pred.argmax(axis=0)

    if torch.is_tensor(gt):
        gt = gt.detach().cpu().numpy()
    else:
        gt = np.asarray(gt)
    while gt.ndim > 3 and gt.shape[0] == 1:
        gt = gt[0]
    return pred, gt


def evaluate(model, val_loader, num_classes, names, skip_empty_slices=True,
             collect_fn=collect_predictions_mms):
    """统一评估入口，由 collect_fn 负责各数据集的预测收集。

    collect_fn(model, val_loader, skip_empty_slices) ->
        (pred_list, gt_list) 或 (pred_list, gt_list, spacing_list)。
    每个元素是一个 volume：pred 为 [C,H,W,D] logits 或 [D,H,W] 索引，
    gt 为 [1,H,W,D] 或 [D,H,W]；spacing 为 [H,W,D] 轴序的 (sp_y, sp_x, sp_z)。
    """
    model.eval()
    NUM_CLASSES = num_classes
    NAMES = names
    val_dice = {name: [] for name in NAMES[1:]}
    val_assd = {name: [] for name in NAMES[1:]}
    val_hd95 = {name: [] for name in NAMES[1:]}

    collected = collect_fn(model, val_loader, skip_empty_slices)
    if len(collected) == 3:
        pred_results_list, gt_segs_list, spacing_list = collected
    else:
        pred_results_list, gt_segs_list = collected
        spacing_list = [None] * len(pred_results_list)

    for idx, (pred, gt) in enumerate(zip(pred_results_list, gt_segs_list)):
        pred, gt = _to_index_volume(pred, gt)       # [H,W,D] and [H,W,D]
        spacing = spacing_list[idx] if idx < len(spacing_list) else None
        spacing_mm = tuple(spacing) if spacing is not None else (1.0, 1.0, 1.0)
        for c in range(1, NUM_CLASSES):
            name = NAMES[c]
            p_mask = pred == c
            g_mask = gt == c
            val_dice[name].append(_dice_volume(p_mask, g_mask))
            val_assd[name].append(_assd_volume(p_mask, g_mask, spacing_mm))
            val_hd95[name].append(_hd95_volume(p_mask, g_mask, spacing_mm))

    dice_means = np.array([np.nanmean(val_dice[name]) for name in val_dice], dtype=np.float64)
    dice_stds = np.array([np.nanstd(val_dice[name]) for name in val_dice], dtype=np.float64)
    assd_means = np.array([np.nanmean(val_assd[name]) for name in val_assd], dtype=np.float64)
    assd_stds = np.array([np.nanstd(val_assd[name]) for name in val_assd], dtype=np.float64)
    hd95_means = np.array([np.nanmean(val_hd95[name]) for name in val_hd95], dtype=np.float64)
    hd95_stds = np.array([np.nanstd(val_hd95[name]) for name in val_hd95], dtype=np.float64)

    mean_dice = float(np.nanmean(dice_means))
    mean_dice_std = float(np.nanstd(dice_means))
    mean_assd = float(np.nanmean(assd_means))
    mean_assd_std = float(np.nanstd(assd_means))
    mean_hd95 = float(np.nanmean(hd95_means))
    mean_hd95_std = float(np.nanstd(hd95_means))
    return (NAMES, dice_means, dice_stds, assd_means, assd_stds, hd95_means, hd95_stds,
            mean_dice, mean_dice_std, mean_assd, mean_assd_std, mean_hd95, mean_hd95_std)
