import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from utils.tools import str2bool

parser = argparse.ArgumentParser()
parser.add_argument('-g', '--gpu', type=str, default='0')
parser.add_argument('--source', type=str, default='mr', choices=['ct', 'mr'])
parser.add_argument('--split', type=str, default='test', choices=['train', 'test'],
                    help='Abdomen only provides train/test splits')
parser.add_argument('--data-dir', type=str, default='/data0/grchen/Data/Abdomen')
parser.add_argument('--model-file', type=str, default=None,
                    help='override source checkpoint; by default uses logs_train/abdomen/<SOURCE>/...')
parser.add_argument('--out-stride', type=int, default=16)
parser.add_argument('--sync-bn', type=str2bool, default=True)
parser.add_argument('--freeze-bn', type=str2bool, default=False)
parser.add_argument('--batch-size', type=int, default=24)
parser.add_argument('--num-workers', type=int, default=4)
parser.add_argument('--skip-empty-slices', type=str2bool, default=False,
                    help='skip slices without foreground GT during evaluation')
args = parser.parse_args()

import os

os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import os.path as osp
import sys

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader

import networks.deeplabv3 as netd
from dataloaders.abdomen_dataloader import AbdomenDataset
from utils.metrics import (
    collect_predictions_abdomen,
    evaluate,
    format_result,
)

cudnn.benchmark = False
cudnn.deterministic = True

NUM_CLASSES = 5
NAMES = ['BG', 'Spleen', 'R.Kidney', 'L.Kidney', 'Liver']
SOURCE_CKPT = {'ct': 'checkpoint_100.pth.tar', 'mr': 'checkpoint_160.pth.tar'}


def load_source_model(model, model_file):
    checkpoint = torch.load(model_file, map_location='cpu')
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    state_dict = {k.replace('module.', '') if k.startswith('module.') else k: v
                  for k, v in state_dict.items()}

    model_state = model.state_dict()
    filtered_state_dict = {k: v for k, v in state_dict.items() if k in model_state}
    missing_keys = [k for k in model_state if k not in filtered_state_dict]
    unexpected_keys = [k for k in state_dict if k not in model_state]
    model.load_state_dict(filtered_state_dict, strict=False)
    return checkpoint, missing_keys, unexpected_keys


def main():
    here = osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))

    if args.model_file is None:
        args.model_file = osp.join(here, 'logs_train', 'abdomen',
                                   args.source.upper(), SOURCE_CKPT[args.source])

    out_dir = osp.join(here, 'logs_target', 'abdomen', 'supervised_check',
                       '{}_{}'.format(args.source, args.split))
    os.makedirs(out_dir, exist_ok=True)
    out_file = open(osp.join(out_dir, 'result.txt'), 'w')

    def log(message):
        print(message)
        out_file.write(message + '\n')
        out_file.flush()

    log(' '.join(sys.argv))
    log('==> Source model: {}'.format(args.model_file))
    log('==> Dataset: {} (source={}, split={})'.format(args.data_dir,
                                                       args.source, args.split))

    dataset = AbdomenDataset(rootdir=args.data_dir, sites=args.source.upper(),
                             phase=args.split, mode='adapt')
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        drop_last=False, num_workers=args.num_workers,
                        pin_memory=torch.cuda.is_available())

    model = netd.DeepLab(num_classes=NUM_CLASSES, backbone='mobilenet',
                         output_stride=args.out_stride, sync_bn=args.sync_bn,
                         freeze_bn=args.freeze_bn)
    if torch.cuda.is_available():
        model = model.cuda()

    checkpoint, missing_keys, unexpected_keys = load_source_model(model, args.model_file)
    log('==> Loaded checkpoint: epoch={}, best_mean_dice={}'.format(
        checkpoint.get('epoch', 'N/A'), checkpoint.get('best_mean_dice', 'N/A')))
    log('==> Missing keys: {}, unexpected keys: {}'.format(
        len(missing_keys), len(unexpected_keys)))
    if missing_keys:
        log('    missing: {}'.format(', '.join(missing_keys[:10])))
    if unexpected_keys:
        log('    unexpected: {}'.format(', '.join(unexpected_keys[:10])))

    model.eval()
    res_str = format_result('Supervised', 0, *evaluate(
        model, loader, NUM_CLASSES, NAMES,
        skip_empty_slices=args.skip_empty_slices,
        collect_fn=collect_predictions_abdomen,
    ))
    log(res_str)
    out_file.close()


if __name__ == '__main__':
    main()
