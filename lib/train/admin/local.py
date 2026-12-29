import os

# Repository root = the directory that contains lib/ (this file lives in lib/train/admin).
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))


class EnvironmentSettings:
    def __init__(self):
        self.workspace_dir = os.environ.get('SEATRACK_WORKSPACE', os.path.join(_ROOT, 'output'))    # Base directory for saving network checkpoints.
        self.tensorboard_dir = os.path.join(self.workspace_dir, 'tensorboard')
        self.pretrained_networks = os.path.join(self.workspace_dir, 'pretrained_networks')
        self.got10k_val_dir = '/data/got10k/val'
        self.lasot_lmdb_dir = '/data/lasot_lmdb'
        self.got10k_lmdb_dir = '/data/got10k_lmdb'
        self.trackingnet_lmdb_dir = '/data/trackingnet_lmdb'
        self.coco_lmdb_dir = '/data/coco_lmdb'
        self.coco_dir = '/data/coco'
        self.lasot_dir = '/data/lasot'
        self.got10k_dir = '/data/got10k/train'
        self.trackingnet_dir = '/data/trackingnet'
        self.depthtrack_dir = '/data/depthtrack/trainingset'
        # NOT-156 training split converted to the LasHeR layout (see README).
        self.lasher_dir = os.environ.get('NOT156_TRAIN_DIR', os.path.join(_ROOT, 'data', 'NOT156_train_lasher'))
        self.visevent_dir = '/data/visevent/trainingset'