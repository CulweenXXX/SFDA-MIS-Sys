import torch.utils.data as data
import os
import torch
import numpy as np
import albumentations
from albumentations.pytorch.transforms import ToTensorV2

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
			ToTensorV2()])
        
	elif applied_types == "val" or applied_types == "test":
		data_transforms = albumentations.Compose([
			albumentations.Resize(New_size[0], New_size[1]),
			ToTensorV2()
			])
	return data_transforms

'''
Organs: 
    1 spleen 
    2 right kidney 
    3 left kidney 
    4 liver
'''

class AbdomenDataset(data.Dataset):
    def __init__(self, rootdir, sites, phase='train', mode = 'source'):

        self.rootdir = rootdir
        self.sites = [sites] if isinstance(sites, str) else list(sites)
        self.phase = phase
        self.mode = mode
        self.all_data_path = []
        self.name_list = []
        self.site_list = []
        self.augmenter = get_transform(self.phase,New_size=(256,256))

        for site in self.sites:
            data_dir = os.path.join(self.rootdir,site,self.phase)
            for data_name in sorted(os.listdir(data_dir)):
                self.name_list.append(data_name[:-4])
                self.all_data_path.append(os.path.join(data_dir,data_name))
                self.site_list.append(site)

                
    def __getitem__(self, index):
        data = np.load(self.all_data_path[index])
        name = self.name_list[index]
        img = data['image'].astype(np.float32)
        seg = data['label']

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



class AbdomenDataset_2transform(data.Dataset):
    def __init__(self, rootdir, sites, phase='train', mode = 'source'):

        self.rootdir = rootdir
        self.sites = [sites] if isinstance(sites, str) else list(sites)
        self.phase = phase
        self.mode = mode
        self.all_data_path = []
        self.name_list = []
        self.site_list = []
        self.augmenter = get_transform_adapt(self.phase,New_size=(256,256))

        for site in self.sites:
            data_dir = os.path.join(self.rootdir,site,self.phase)
            for data_name in sorted(os.listdir(data_dir)):
                self.name_list.append(data_name[:-4])
                self.all_data_path.append(os.path.join(data_dir,data_name))
                self.site_list.append(site)

                
    def __getitem__(self, index):
        data = np.load(self.all_data_path[index])
        name = self.name_list[index]
        img = data['image'].astype(np.float32)
        seg = data['label']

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
