import math
from lib.models.seatrack import build_seatrack
from lib.test.tracker.basetracker import BaseTracker
import torch
from lib.test.tracker.vis_utils import gen_visualization
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target
# for debug
import cv2
from lib.test.tracker.data_utils import PreprocessorMM
from lib.utils.box_ops import clip_box
from lib.utils.ce_utils import generate_mask_cond
import matplotlib.pyplot as plt
import numpy as np
from lib.models.layers.attn import MergedLinear
from lib.utils.quality_gate import ReliabilityQualityGate

class SEATrack(BaseTracker):
    def __init__(self, params, mode=None):
        super(SEATrack, self).__init__(params)
        network = build_seatrack(params.cfg, training=False)
        # PyTorch >= 2.6 defaults to weights_only=True; official SEATrack checkpoints
        # embed lightweight training-state objects (e.g. AverageMeter), so opt out.
        _ckpt = torch.load(self.params.checkpoint, map_location='cpu', weights_only=False)
        _state = _ckpt['net'] if 'net' in _ckpt else _ckpt
        # strict=False keeps older checkpoints (e.g. trained with the previous
        # learnable reliability head) usable with the current architecture.
        _missing, _unexpected = network.load_state_dict(_state, strict=False)
        _missing = [k for k in _missing if 'reliability' not in k]
        if _missing or _unexpected:
            print(f'[SEATrack] checkpoint load: missing={len(_missing)} unexpected={len(_unexpected)}', flush=True)
        self.cfg = params.cfg
        # RQG is inference-only and off by default; the official checkpoint
        # weights are reused untouched.
        self.rqg_enabled = bool(getattr(params, 'rqg', False))
        self.rqg_mode = getattr(params, 'rqg_mode', 'stat')
        self.quality_gate = ReliabilityQualityGate() if self.rqg_enabled else None
        self.mod_conf = None  # EMA of per-modality response peak (score mode)
        if self.rqg_enabled:
            network.backbone.rqg_enabled = True
        self.network = network.cuda()
        if self.params.task in ['rgbt', 'rgbd']:
            with torch.no_grad():
                for name, module in self.network.named_modules():
                    if isinstance(module, MergedLinear):  # 对于有val的数据集,lora 权重已经合并，因此先要进行分离
                        module.merged = True
                self.network.train()
        self.network.eval()
        self.preprocessor = PreprocessorMM()
        self.state = None
        self.mode = mode
        self.feat_sz = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.BACKBONE.STRIDE
        # motion constrain
        self.output_window = hann2d(torch.tensor([self.feat_sz, self.feat_sz]).long(), centered=True).cuda()
        # for debug
        if getattr(params, 'debug', None) is None:
            setattr(params, 'debug', 0)
        self.use_visdom = False #params.debug
        self.debug = params.debug
        self.frame_id = 0
        # for save boxes from all queries
        self.save_all_boxes = params.save_all_boxes

    def initialize(self, image, info: dict):
        # forward the template once
        z_patch_arr, resize_factor, z_amask_arr  = sample_target(image, info['init_bbox'], self.params.template_factor,
                                                    output_sz=self.params.template_size)
        self.z_patch_arr = z_patch_arr
        template = self.preprocessor.process(z_patch_arr)
        template = self._mod_ablate(template, seed=0)
        with torch.no_grad():
            self.z_tensor = template

        self.box_mask_z = None
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            template_bbox = self.transform_bbox_to_crop(info['init_bbox'], resize_factor,
                                                        template.device).squeeze(1)
            self.box_mask_z = generate_mask_cond(self.cfg, 1, template.device, template_bbox)

        # save states
        self.state = info['init_bbox']
        self.frame_id = 0
        if self.save_all_boxes:
            '''save all predicted boxes'''
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}

    def track(self, image, dataset_name=None, save_name=None, seq_name=None, info: dict = None):
        H, W, _ = image.shape
        self.frame_id += 1
        x_patch_arr, resize_factor, x_amask_arr = sample_target(image, self.state, self.params.search_factor,
                                                                output_sz=self.params.search_size)  # (x1, y1, w, h)
        search = self.preprocessor.process(x_patch_arr)
        search = self._mod_ablate(search, seed=self.frame_id)

        if self.rqg_enabled:
            if self.rqg_mode == 'stat':
                q_rgb, q_tir, w_rgb, w_tir = self.quality_gate(x_patch_arr, focus=0.5)
            else:
                if self.mod_conf is None:
                    q_rgb = q_tir = 0.5
                    w_rgb = w_tir = 0.5
                else:
                    q_rgb, q_tir = self.mod_conf
                    w_rgb, w_tir = self.score_weights(q_rgb, q_tir)
            _parts = __import__('os').environ.get('RQG_PARTS', 'both')
            if _parts == 'guidance':
                w_rgb, w_tir = 0.5, 0.5
            _guid = (1.0, 1.0) if _parts == 'fusion' else (max(q_rgb, 0.25), max(q_tir, 0.25))
            self.network.backbone.rqg_weights = (w_rgb, w_tir)
            self.network.backbone.rqg_guidance = _guid
            if self.rqg_mode == 'score' and __import__('os').environ.get('RQG_DEBUG') and self.frame_id % 20 == 0:
                print(f'RQGDBG frame={self.frame_id} s=({q_rgb:.4f},{q_tir:.4f}) w_rgb={w_rgb:.3f}', flush=True)

        with torch.no_grad():
            x_tensor = search
            # merge the template and the search
            # run the transformer
            out_dict = self.network.forward(
                template=self.z_tensor, search=x_tensor, ce_template_mask=self.box_mask_z)

        # update EMA of per-modality response confidence for the next frame
        if self.rqg_enabled and self.rqg_mode == 'score' and 'modality_score' in out_dict:
            s = out_dict['modality_score']
            if self.mod_conf is None:
                self.mod_conf = s
            else:
                self.mod_conf = tuple(0.7 * a + 0.3 * b for a, b in zip(self.mod_conf, s))

        # add hann windows
        pred_score_map = out_dict['score_map']
        response = self.output_window * pred_score_map
        pred_boxes, best_score = self.network.box_head.cal_bbox(response, out_dict['size_map'], out_dict['offset_map'], return_score=True)
        max_score = best_score[0][0].item()
        pred_boxes = pred_boxes.view(-1, 4)
        # Baseline: Take the mean of all pred boxes as the final result
        pred_box = (pred_boxes.mean(
            dim=0) * self.params.search_size / resize_factor).tolist()  # (cx, cy, w, h) [0,1]
        # get the final box result
        self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)
        
        # for debug
        self.debug = 0
        if self.debug == 1:
            # (B=1, H=12, 320, 320) -> (H=12, 320, 320)
            rgb2_weight = out_dict['attns'][11][0].squeeze()[:, 64:, 64:].cpu().numpy().mean(axis=0).mean(axis=0).reshape(16, 16)
            tir2_weight = out_dict['attns'][11][2].squeeze()[:, 64:, 64:].cpu().numpy().mean(axis=0).mean(axis=0).reshape(16, 16)

            '''
            visualization of attention / cross-attention map
            '''
            # plt.imshow(rgb_weight, cmap='viridis', interpolation='nearest')
            # plt.axis('off')
            # # plt.savefig(r"C:\Users\Sue\Desktop\heatmap.png", bbox_inches='tight', pad_inches=0)
            # plt.show()

            '''
            visualization of overlay        
            '''
            rgb2_weight_resized = cv2.resize(cv2.normalize(rgb2_weight, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), (256, 256), interpolation=cv2.INTER_LINEAR_EXACT)
            rgb2_colored = cv2.applyColorMap(rgb2_weight_resized, cv2.COLORMAP_JET)
            rgb2_BGR = cv2.cvtColor(rgb2_colored, cv2.COLOR_RGB2BGR)

            tir2_weight_resized = cv2.resize(cv2.normalize(tir2_weight, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), (256, 256), interpolation=cv2.INTER_LINEAR_EXACT)
            tir2_colored = cv2.applyColorMap(tir2_weight_resized, cv2.COLORMAP_JET)
            tir2_BGR = cv2.cvtColor(tir2_colored, cv2.COLOR_RGB2BGR)    

            overlay_inputr2 = cv2.addWeighted(x_patch_arr[:,:,:3], 0.5, rgb2_BGR, 0.5, 0)
            if self.mode is not None:
                overlay_inputt2 = cv2.addWeighted(x_patch_arr[:,:,3:], 0.4, tir2_BGR, 0.6, 0)
            else:
                overlay_inputt2 = cv2.addWeighted(x_patch_arr[:,:,3:], 0.5, tir2_BGR, 0.5, 0)

            '''
            visualization of multiple images by subplots
            '''
            fig, axes = plt.subplots(1, 4, figsize=(12, 8)) # 创建一个1行3列的子图窗口
            # 设置窗口左上角标题栏文本
            fig.canvas.manager.set_window_title(f"Frame ID: {self.frame_id} - amglora")
            # column 0
            axes[0].imshow(x_patch_arr[:,:,:3])
            axes[0].axis('off')  # 移除坐标轴
            # column 1
            axes[1].imshow(x_patch_arr[:,:,3:])#, cmap='viridis', interpolation='nearest')
            axes[1].axis('off')
            # column 2
            axes[2].imshow(overlay_inputr2)
            axes[2].axis('off')
            # column 3
            axes[3].imshow(overlay_inputt2)#, cmap='viridis', interpolation='nearest')
            axes[3].axis('off')
            plt.tight_layout()  # 自动调整子图间的间距
            # print(self.frame_id)
            if self.frame_id>=40:
                plt.show()  
            # plt.show()
            plt.close()

        if self.save_all_boxes:
            '''save all predictions'''
            all_boxes = self.map_box_back_batch(pred_boxes * self.params.search_size / resize_factor, resize_factor)
            all_boxes_save = all_boxes.view(-1).tolist()  # (4N, )
            return {"target_bbox": self.state,
                    "all_boxes": all_boxes_save,
                    "best_score": max_score}
        else:
            return {"target_bbox": self.state,
                    "best_score": max_score}

    @staticmethod
    def _mod_ablate(t, seed=0):
        """Inference-time modality ablation, controlled by env MOD_ABLATE.

        Modes: '' (none), 'drop_vis', 'drop_tir' (channels set to the
        normalized mean, i.e. 0), 'noise_vis_<sigma>', 'noise_tir_<sigma>'
        (additive Gaussian noise on the normalized channels), and three
        realistic low-light proxies applied to the visible stream in pixel
        space before re-normalization:
          'gamma_vis_<g>'    underexposure p -> p**g (structure preserved),
          'poisson_vis_<n>'  photon-limited noise, Poisson(p*n)/n,
          'lowlight_vis'     gamma 4.0 followed by Poisson(8) (both).
        """
        import os
        mode = os.environ.get('MOD_ABLATE', '')
        if not mode:
            return t
        t = t.clone()
        try:
            if mode == 'drop_vis':
                t[:, :3] = 0.0
            elif mode == 'drop_tir':
                t[:, 3:] = 0.0
            elif mode.startswith('noise_vis_') or mode.startswith('noise_tir_'):
                sigma = float(mode.split('_')[-1])
                g = torch.Generator(device=t.device)
                g.manual_seed(1234 + int(seed))
                noise = sigma * torch.randn(t[:, :3].shape, generator=g, device=t.device, dtype=t.dtype)
                if mode.startswith('noise_vis_'):
                    t[:, :3] = t[:, :3] + noise
                else:
                    t[:, 3:] = t[:, 3:] + noise
            elif mode.startswith('gamma_vis_') or mode.startswith('poisson_vis_') or mode == 'lowlight_vis':
                mean = torch.tensor([0.485, 0.456, 0.406], device=t.device, dtype=t.dtype).view(1, 3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225], device=t.device, dtype=t.dtype).view(1, 3, 1, 1)
                g = torch.Generator(device=t.device)
                g.manual_seed(1234 + int(seed))
                p = (t[:, :3] * std + mean).clamp(0.0, 1.0)
                if mode.startswith('gamma_vis_'):
                    p = p.pow(float(mode.split('_')[-1]))
                elif mode.startswith('poisson_vis_'):
                    n_ph = float(mode.split('_')[-1])
                    p = torch.poisson(p * n_ph, generator=g) / n_ph
                elif mode == 'lowlight_vis':
                    p = p.pow(4.0)
                    p = torch.poisson(p * 8.0, generator=g) / 8.0
                p = p.clamp(0.0, 1.0)
                t[:, :3] = (p - mean) / std
        except Exception as e:  # pragma: no cover
            print(f'[MOD_ABLATE] failed for mode={mode}: {e}', flush=True)
        return t

    @staticmethod
    def score_weights(s_rgb, s_tir, temperature=0.05, floor=0.35):
        """Map two modality peak scores into bounded fusion weights."""
        import numpy as _np
        logits = _np.array([s_rgb, s_tir], dtype=_np.float64) / temperature
        logits -= logits.max()
        w = _np.exp(logits)
        w /= w.sum()
        w_rgb = floor + (1.0 - 2.0 * floor) * float(w[0])
        return w_rgb, 1.0 - w_rgb

    def map_box_back(self, pred_box: list, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

    def map_box_back_batch(self, pred_box: torch.Tensor, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box.unbind(-1) # (N,4) --> (N,)
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return torch.stack([cx_real - 0.5 * w, cy_real - 0.5 * h, w, h], dim=-1)


def get_tracker_class():
    return SEATrack
