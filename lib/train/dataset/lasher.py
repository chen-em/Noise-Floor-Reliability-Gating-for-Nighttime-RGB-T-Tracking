import os
import os.path
import numpy as np
import torch
import csv
import pandas
import glob
import random
from collections import OrderedDict
from .base_video_dataset import BaseVideoDataset
from lib.train.admin import env_settings
from lib.train.dataset.depth_utils import get_x_frame


class LasHeR(BaseVideoDataset):
    """ LasHeR dataset(aligned version).

    Publication:
        A Large-scale High-diversity Benchmark for RGBT Tracking
        Chenglong Li, Wanlin Xue, Yaqing Jia, Zhichen Qu, Bin Luo, Jin Tang, and Dengdi Sun
        https://arxiv.org/pdf/2104.13202.pdf

    Download dataset from https://github.com/BUGPLEASEOUT/LasHeR
    """

    def __init__(self, root=None, split='train', dtype='rgbrgb', seq_ids=None, data_fraction=None):
        """
        args:
            root - path to the LasHeR trainingset.
            image_loader (jpeg4py_loader) -  The function to read the images. jpeg4py (https://github.com/ajkxyz/jpeg4py)
                                            is used by default.
            seq_ids - List containing the ids of the videos to be used for training. Note: Only one of 'split' or 'seq_ids'
                        options can be used at the same time.
            data_fraction - Fraction of dataset to be used. The complete dataset is used by default
        """
        root = env_settings().lasher_dir if root is None else root
        assert split in ['train', 'val','all'], 'Only support all, train or val split in LasHeR, got {}'.format(split)
        super().__init__('LasHeR', root)
        self.dtype = dtype
        # all folders inside the root
        self.sequence_list = self._get_sequence_list(split)

        # seq_id is the index of the folder inside the got10k root path
        if seq_ids is None:
            seq_ids = list(range(0, len(self.sequence_list)))

        self.sequence_list = [self.sequence_list[i] for i in seq_ids]

        if data_fraction is not None:
            self.sequence_list = random.sample(self.sequence_list, int(len(self.sequence_list)*data_fraction))

    def get_name(self):
        return 'lasher'

    def has_class_info(self):
        return True

    def has_occlusion_info(self):
        return True # w=h=0 in visible.txt and infrared.txt is occlusion/oov

    def _get_sequence_list(self, split):
        ltr_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..')
        file_path = os.path.join(ltr_path, 'data_specs', 'lasher_{}.txt'.format(split))
        with open(file_path, 'r') as f:
            dir_list = f.read().splitlines()
        return dir_list

    def _read_bb_anno(self, seq_path):
        # in lasher dataset, visible.txt is same as infrared.txt
        rgb_bb_anno_file = os.path.join(seq_path, "visible.txt")
        # ir_bb_anno_file = os.path.join(seq_path, "infrared.txt")
        rgb_gt = pandas.read_csv(rgb_bb_anno_file, delimiter=',', header=None, dtype=np.float32, na_filter=False, low_memory=False).values
        # ir_gt = pandas.read_csv(ir_bb_anno_file, delimiter=',', header=None, dtype=np.float32, na_filter=False, low_memory=False).values
        return torch.tensor(rgb_gt)

    def _get_sequence_path(self, seq_id):
        return os.path.join(self.root, self.sequence_list[seq_id])

    def get_sequence_info(self, seq_id):
        """2022/8/10 ir and rgb have synchronous w=h=0 frame_index"""
        seq_path = self._get_sequence_path(seq_id)
        bbox = self._read_bb_anno(seq_path)
        valid = (bbox[:, 2] > 0) & (bbox[:, 3] > 0)
        visible = valid.clone().byte()
        return {'bbox': bbox, 'valid': valid, 'visible': visible}

    def _get_frame_path(self, seq_path, frame_id):
        # Note original filename is chaotic, we rename them
        #rgb_frame_path1 = os.path.join(seq_path, 'visible', '{:06d}.jpg'.format(frame_id))  # frames start from 0
        #ir_frame_path1 = os.path.join(seq_path, 'infrared', '{:06d}.jpg'.format(frame_id))
        pattern = '*{}.jpg'.format(frame_id)
        rgb_frame_path = glob.glob(os.path.join(seq_path, 'visible', pattern))[0]
        ir_frame_path = glob.glob(os.path.join(seq_path, 'infrared', pattern))[0]
        return (rgb_frame_path, ir_frame_path)  # jpg jpg

    def _get_frame(self, seq_path, frame_id):
        rgb_frame_path, ir_frame_path = self._get_frame_path(seq_path, frame_id)
        img = get_x_frame(rgb_frame_path, ir_frame_path, dtype=self.dtype)
        return img  # (h,w,6)

    def get_frames(self, seq_id, frame_ids, anno=None):
        seq_path = self._get_sequence_path(seq_id)

        frame_list = [self._get_frame(seq_path, f_id) for f_id in frame_ids]

        if anno is None:
            anno = self.get_sequence_info(seq_id)

        anno_frames = {}
        for key, value in anno.items():
            anno_frames[key] = [value[f_id, ...].clone() for f_id in frame_ids]

        object_meta = OrderedDict({'object_class_name': None,
                                   'motion_class': None,
                                   'major_class': None,
                                   'root_class': None,
                                   'motion_adverb': None})

        return frame_list, anno_frames, object_meta


class NOT156(LasHeR):
    """NOT-156 train split, converted into the LasHeR directory layout.

    Reuses LasHeR's pair sampling / annotation logic; only the sequence spec
    file name differs. Dataset root is pointed at NOT156_train_lasher via
    env_settings().lasher_dir (set in lib/train/admin/local.py).
    """

    # Hard attributes that drive up-weighting (official NOT-156 attribute names)
    HARD_ATTRS = ['Thermal Crossover', 'Noise', 'Illumination Variation',
                  'High Illumination Overexposure', 'Total Occlusion', 'Fast Motion']

    def __init__(self, root=None, split='train', dtype='rgbrgb', seq_ids=None, data_fraction=None,
                 attr_json=None, hard_boost=2.0, attribute_sampling=True):
        """attr_json: sequence-level attribute annotation (NOT-156 official json).
        Defaults to $NOT156_ATTR_JSON or <repo>/not156_attributes.json."""
        if attr_json is None:
            _here = os.path.dirname(os.path.realpath(__file__))
            _cands = [os.path.normpath(os.path.join(_here, *(['..'] * k), 'not156_attributes.json'))
                      for k in (3, 4)]
            attr_json = os.environ.get('NOT156_ATTR_JSON') or next(
                (p for p in _cands if os.path.isfile(p)), None)
            if attr_json is None:
                raise FileNotFoundError(
                    'not156_attributes.json not found next to the repository; '
                    'put it at the repo root or set NOT156_ATTR_JSON. Tried: %s' % _cands)
        super().__init__(root=root, split=split, dtype=dtype, seq_ids=seq_ids, data_fraction=data_fraction)
        self.seq_attrs = {}
        self.seq_sample_weights = None
        if attribute_sampling:
            import json, os as _os
            if _os.path.isfile(attr_json):
                with open(attr_json, 'r', encoding='utf-8') as f:
                    all_attrs = json.load(f)
                split_key = 'train' if split in ('train', 'all') else 'test'
                raw = all_attrs.get(split_key, {})
                weights = []
                for seq in self.sequence_list:
                    attrs = raw.get(seq, [])
                    self.seq_attrs[seq] = attrs
                    n_hard = sum(1 for a in attrs if a in self.HARD_ATTRS)
                    # base 1.0, + (hard_boost-1) per hard attribute, capped
                    weights.append(min(1.0 + (hard_boost - 1.0) * n_hard, hard_boost * 3))
                self.seq_sample_weights = weights
                print(f'[NOT156] attribute-guided sampling: {len(weights)} seqs, '
                      f'weight range [{min(weights):.1f}, {max(weights):.1f}]')

    def get_name(self):
        return 'not156'

    def get_sequence_attributes(self, seq_id):
        seq = self.sequence_list[seq_id]
        return self.seq_attrs.get(seq, [])

    def _get_sequence_list(self, split):
        ltr_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..')
        file_path = os.path.join(ltr_path, 'data_specs', 'not156_{}.txt'.format(split))
        with open(file_path, 'r') as f:
            dir_list = f.read().splitlines()
        return [d for d in dir_list if d.strip()]
