import torch.utils.data as data
import os
import torch
import numpy as np
import albumentations
from albumentations.pytorch.transforms import ToTensorV2

'''
| 通道 | 内容 | 原始标签值 | 取值 |
| ---: | --- | ---: | --- |
| 0 | 灰度图像 | – | 连续值，已最大最小归一化到 `[0, 1]` |
| 1 | BG（背景） | 0 | 0/1 |
| 2 | MYO（左心室心肌） | 205 | 0/1 |
| 3 | LA（左心房血腔） | 420 | 0/1 |
| 4 | LV（左心室血腔） | 500 | 0/1 |
| 5 | AA（升主动脉） | 820 | 0/1 |
'''
def get_transform(applied_types = None, New_size=(256,256)):
	if applied_types == None:
		data_transforms = albumentations.Compose([
		    albumentations.Resize(New_size[0], New_size[1]),
		    ToTensorV2()
		    ])

	elif applied_types == "train":
		data_transforms = albumentations.Compose([
			albumentations.Resize(New_size[0], New_size[1]),
			albumentations.RandomResizedCrop(size=(New_size[0], New_size[1]), scale=(0.9, 1.0), ratio=(0.9, 1.1), p=0.25),
			albumentations.ShiftScaleRotate(shift_limit=0.0625,
										scale_limit=0.05,
										rotate_limit=15,
										p=0.25),
			albumentations.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.25),
			albumentations.RandomGamma(gamma_limit=(60,140),p=0.25),
			albumentations.GaussNoise(std_range = (0.1, 0.3), p=0.25),
			albumentations.ElasticTransform(p=0.25),
			ToTensorV2()])
 
	elif applied_types == "val" or applied_types == "test":
		data_transforms = albumentations.Compose([
			albumentations.Resize(New_size[0], New_size[1]),
			ToTensorV2()
			])

	return data_transforms

def get_transform_adapt(applied_types = None, New_size=(256,256)):
    if applied_types == None:
        data_transforms = albumentations.Compose([
            albumentations.Resize(New_size[0], New_size[1]),
            ToTensorV2()
            ])
    
    elif applied_types == "train":
        data_transforms = albumentations.Compose([
            albumentations.Resize(New_size[0], New_size[1]),
            albumentations.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.25),
            albumentations.RandomGamma(gamma_limit=(80,120),p=0.25),
            albumentations.GaussNoise(std_range = (0.01, 0.05),p=0.25),
            ToTensorV2()])
    
    elif applied_types == "val" or applied_types == "test":
        data_transforms = albumentations.Compose([
            albumentations.Resize(New_size[0], New_size[1]),
            ToTensorV2()
            ])

    return data_transforms

class MMWHSDataset(data.Dataset):
    def __init__(self, rootdir, sites, phase='train',mode = 'source'):
        '''
        rootdir: the root dir of the dataset
        sites: ct or mr or other modalities name
        dataset_name: dataset name, used for sepecific preprocessing (because different dataset has already preprocessed in different ways)
                    abdominal: not normalized yet
                    cardiac: normalized already
        phase: train or val
        split_train: whether to split train dataset
        '''

        self.rootdir = rootdir
        self.sites = [sites] if isinstance(sites, str) else list(sites)
        self.phase = phase
        self.mode = mode
        self.all_data_path = []
        self.name_list = []

        self.augmenter = get_transform(self.phase, New_size=(256,256))

        for site in self.sites:
            data_dir = os.path.join(self.rootdir,f'{site}_{phase}')
            for data_name in os.listdir(data_dir):
                self.name_list.append(data_name)
                self.all_data_path.append(os.path.join(data_dir,data_name))

        print('before remove empty foreground, len of all_data_path: ', len(self.all_data_path))
        self.all_data_path = self.remove_empty_foreground(self.all_data_path)
        print('after remove empty foreground, len of all_data_path: ', len(self.all_data_path))

    def remove_empty_foreground(self, all_data_paths):
        new_data_paths = []
        for path in all_data_paths:
            data = np.load(path)
            seg = data[:, :, 2:] # non foreground labels
            if np.sum(seg) > 0:
                new_data_paths.append(path)
        return new_data_paths

    def __getitem__(self, index):
        data = np.load(self.all_data_path[index])
        name = os.path.basename(self.all_data_path[index])

        img = (data[:, :, 0]).astype(np.float32)
        img = img[None, ...]
        img = img
        img = np.repeat(img, 3, axis=0).transpose((1,2,0))
        
        seg = data[:, :, 1:]
        for i in range(seg.shape[2]):
            a = seg[:,:,i]
            a[a == 1] = i
        seg = seg.sum(axis=-1)

        if self.phase == 'train' and self.mode == 'source':
            transformed = self.augmenter(image=img, mask=seg)
            img = transformed['image']
            img = img.to(torch.float32)
            seg = transformed['mask']
            seg = seg.to(torch.long)
        else:
            img = torch.tensor(img.transpose(2, 0, 1), dtype=torch.float32)
            seg = torch.tensor(seg, dtype=torch.long)

        sample = {
            'image': img,
            'label': seg,
            'img_name': name
        }

        return sample
     
    def __len__(self):
        return len(self.all_data_path)


class MMWHSDataset_2transform(data.Dataset):
    def __init__(self, rootdir, sites, phase='train',mode = 'adapt'):
        '''
        rootdir: the root dir of the dataset
        sites: ct or mr or other modalities name
        dataset_name: dataset name, used for sepecific preprocessing (because different dataset has already preprocessed in different ways)
                    abdominal: not normalized yet
                    cardiac: normalized already
        phase: train or val
        split_train: whether to split train dataset
        '''

        self.rootdir = rootdir
        self.sites = [sites] if isinstance(sites, str) else list(sites)
        self.phase = phase
        self.mode = mode
        self.all_data_path = []
        self.name_list = []

        self.augmenter = get_transform_adapt(self.phase, New_size=(256,256))

        for site in self.sites:
            data_dir = os.path.join(self.rootdir,f'{site}_{phase}')
            for data_name in os.listdir(data_dir):
                self.name_list.append(data_name)
                self.all_data_path.append(os.path.join(data_dir,data_name))

        print('before remove empty foreground, len of all_data_path: ', len(self.all_data_path))
        self.all_data_path = self.remove_empty_foreground(self.all_data_path)
        print('after remove empty foreground, len of all_data_path: ', len(self.all_data_path))

    def remove_empty_foreground(self, all_data_paths):
        new_data_paths = []
        for path in all_data_paths:
            data = np.load(path)
            seg = data[:, :, 2:] # non foreground labels
            if np.sum(seg) > 0:
                new_data_paths.append(path)
        return new_data_paths

    def __getitem__(self, index):
        data = np.load(self.all_data_path[index])
        name = os.path.basename(self.all_data_path[index])

        img = (data[:, :, 0]).astype(np.float32)
        img = img[None, ...]
        img = img

        img = np.repeat(img, 3, axis=0).transpose((1,2,0))
        
        seg = data[:, :, 1:]
        for i in range(seg.shape[2]):
            a = seg[:,:,i]
            a[a == 1] = i
        seg = seg.sum(axis=-1)

        img_w = torch.tensor(img.transpose(2, 0, 1), dtype=torch.float32)
        seg_w = torch.tensor(seg, dtype=torch.long)

        transformed = self.augmenter(image=img, mask=seg)
        img = transformed['image']
        img = img.to(torch.float32)
        seg = transformed['mask']
        seg = seg.to(torch.long)

        sample_w = {
            'image': img_w,
            'label': seg_w,
            'img_name': name
        }

        sample_s = {
            'image': img,
            'label': seg,
            'img_name': name
        }

        return sample_w, sample_s
     
    def __len__(self):
        return len(self.all_data_path)

