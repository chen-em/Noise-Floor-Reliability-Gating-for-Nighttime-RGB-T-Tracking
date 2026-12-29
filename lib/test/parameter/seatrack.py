from lib.test.utils import TrackerParams
import os
from lib.test.evaluation.environment import env_settings
from lib.config.seatrack.config import cfg, update_config_from_file


def parameters(yaml_name: str, epoch=None, variants=None):
    params = TrackerParams()
    prj_dir = env_settings().prj_dir
    save_dir = env_settings().save_dir
    # update default config from yaml file
    yaml_file = os.path.join(prj_dir, 'experiments/seatrack/%s.yaml' % yaml_name)
    update_config_from_file(yaml_file)
    # Inference-time ablation switch: GATE_GUIDANCE=0 disables modulation of
    # cross-modal guidance by the reliability gate ("w/o NFRG").
    _gate = os.environ.get('GATE_GUIDANCE', '')
    if _gate != '':
        cfg.MODEL.GATE_GUIDANCE = _gate not in ('0', 'false', 'False')
    params.cfg = cfg
    print("test config: ", cfg)

    # template and search region
    params.template_factor = cfg.TEST.TEMPLATE_FACTOR
    params.template_size = cfg.TEST.TEMPLATE_SIZE
    params.search_factor = cfg.TEST.SEARCH_FACTOR
    params.search_size = cfg.TEST.SEARCH_SIZE

    # Network checkpoint path
    if yaml_name == 'rgbt': 
        # variants = os.environ['VARIANTS']
        # params.checkpoint = os.path.join(save_dir, f"checkpoints/{variants}/{epoch}.pth.tar")
        params.checkpoint = os.path.join(save_dir, "checkpoints/rgbt/SEATrack_ep0060.pth.tar")

    elif yaml_name == 'rgbd':
        # variants = os.environ['VARIANTS']   
        # params.checkpoint = os.path.join(save_dir, f"checkpoints/rgbd_random/SEATrack_{variants}_ep0025.pth.tar")
        params.checkpoint = os.path.join(save_dir, "checkpoints/rgbd/SEATrack_ep0025.pth.tar")

    elif yaml_name == 'rgbe':
        # variants = os.environ['VARIANTS']
        # params.checkpoint = os.path.join(save_dir, f"checkpoints/{variants}/{epoch}.pth.tar")
        params.checkpoint = os.path.join(save_dir, "checkpoints/rgbe/SEATrack_ep0045.pth.tar")

    else:
        # custom yaml (e.g. rgbt_full) needs an explicit checkpoint
        params.checkpoint = os.environ.get('TEST_CKPT', '')

    # Allow overriding the checkpoint for any yaml (fine-tuned weights).
    _ckpt_override = os.environ.get('TEST_CKPT', '')
    if _ckpt_override:
        params.checkpoint = _ckpt_override

    # whether to save boxes from all queries
    params.save_all_boxes = False
    # params.debug = 1
    params.task = yaml_name if yaml_name in ('rgbt', 'rgbd', 'rgbe') else 'rgbt'
    return params
