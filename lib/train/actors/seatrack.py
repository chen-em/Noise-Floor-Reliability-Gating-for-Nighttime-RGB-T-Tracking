import pdb

from . import BaseActor
from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy
import torch
import torch.nn.functional as F
from ...utils.heapmap_utils import generate_heatmap
from ...utils.ce_utils import generate_mask_cond, adjust_keep_rate
from lib.train.admin import multigpu


class SEATrackActor(BaseActor):
    """ Actor for training seatrack models """

    def __init__(self, net, objective, loss_weight, settings, cfg=None):
        super().__init__(net, objective)
        self.loss_weight = loss_weight
        self.settings = settings
        self.bs = self.settings.batchsize  # batch size
        self.cfg = cfg
        self.baseline_aug = str(getattr(cfg.TRAIN, 'BASELINE_AUG', '') or '')
        if self.baseline_aug:
            print(f"[BASELINE_AUG] mode={self.baseline_aug} "
                  f"prob={getattr(cfg.TRAIN, 'BASELINE_AUG_PROB', 0.5)} "
                  f"noise_max={getattr(cfg.TRAIN, 'BASELINE_AUG_NOISE_MAX', 2.0)}", flush=True)

    def _baseline_augment(self, template, search):
        """Training-only robustness baselines (issue 4 controls).

        Operates on normalized inputs exactly as the inference-time stress
        tests do: Gaussian noise is added in normalized RGB units, and a
        dropped modality is set to 0 (the normalized mean).
        """
        mode = self.baseline_aug
        if not mode:
            return template, search
        p = float(getattr(self.cfg.TRAIN, 'BASELINE_AUG_PROB', 0.5))
        B = search.shape[0]
        dev = search.device
        templates = template if isinstance(template, (list, tuple)) else [template]

        if mode == 'noise_vis':
            sigma_max = float(getattr(self.cfg.TRAIN, 'BASELINE_AUG_NOISE_MAX', 2.0))
            sel = (torch.rand(B, 1, 1, 1, device=dev) < p).to(search.dtype)
            sigma = torch.rand(B, 1, 1, 1, device=dev) * sigma_max * sel
            search = search.clone()
            search[:, :3] = search[:, :3] + sigma * torch.randn_like(search[:, :3])
            templates_out = []
            for t in templates:
                t = t.clone()
                t[:, :3] = t[:, :3] + sigma * torch.randn_like(t[:, :3])
                templates_out.append(t)
        elif mode == 'modality_dropout':
            r = torch.rand(B, device=dev)
            drop_vis = (r < p / 2.0).to(search.dtype).view(B, 1, 1, 1)
            drop_tir = ((r >= p / 2.0) & (r < p)).to(search.dtype).view(B, 1, 1, 1)
            keep_vis = 1.0 - drop_vis
            keep_tir = 1.0 - drop_tir
            search = search.clone()
            search[:, :3] = search[:, :3] * keep_vis
            search[:, 3:] = search[:, 3:] * keep_tir
            templates_out = []
            for t in templates:
                t = t.clone()
                t[:, :3] = t[:, :3] * keep_vis
                t[:, 3:] = t[:, 3:] * keep_tir
                templates_out.append(t)
        else:
            raise ValueError(f"Unknown TRAIN.BASELINE_AUG mode: {mode}")

        if isinstance(template, (list, tuple)):
            return templates_out, search
        return templates_out[0], search

    def fix_bns(self):
        net = self.net.module if multigpu.is_multi_gpu(self.net) else self.net
        net.box_head.apply(self.fix_bn)

    def fix_bn(self, m):
        classname = m.__class__.__name__
        if classname.find('BatchNorm') != -1:
            m.eval()

    def __call__(self, data):
        """
        args:
            data - The input data, should contain the fields 'template', 'search', 'gt_bbox'.
            template_images: (N_t, batch, 3, H, W)
            search_images: (N_s, batch, 3, H, W)
        returns:
            loss    - the training loss
            status  -  dict containing detailed losses
        """
        # forward pass
        out_dict = self.forward_pass(data)

        # compute losses
        loss, status = self.compute_losses(out_dict, data)

        return loss, status

    def forward_pass(self, data):
        # currently only support 1 template and 1 search region
        assert len(data['template_images']) == 1
        assert len(data['search_images']) == 1

        template_list = []
        for i in range(self.settings.num_template):
            template_img_i = data['template_images'][i].view(-1,
                                                             *data['template_images'].shape[2:])  # (batch, 6, 128, 128)
            template_list.append(template_img_i)

        search_img = data['search_images'][0].view(-1, *data['search_images'].shape[2:])  # (batch, 6, 320, 320)

        box_mask_z = None
        ce_keep_rate = None
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            box_mask_z = generate_mask_cond(self.cfg, template_list[0].shape[0], template_list[0].device,
                                            data['template_anno'][0])

            ce_start_epoch = self.cfg.TRAIN.CE_START_EPOCH
            ce_warm_epoch = self.cfg.TRAIN.CE_WARM_EPOCH
            ce_keep_rate = adjust_keep_rate(data['epoch'], warmup_epochs=ce_start_epoch,
                                                total_epochs=ce_start_epoch + ce_warm_epoch,
                                                ITERS_PER_EPOCH=1,
                                                base_keep_rate=self.cfg.MODEL.BACKBONE.CE_KEEP_RATIO[0])

        if len(template_list) == 1:
            template_list = template_list[0]

        template_list, search_img = self._baseline_augment(template_list, search_img)

        out_dict = self.net(template=template_list,
                            search=search_img,
                            ce_template_mask=box_mask_z,
                            ce_keep_rate=ce_keep_rate,
                            return_last_attn=False)

        return out_dict

    def compute_losses(self, pred_dict, gt_dict, return_status=True):
        # gt gaussian map
        gt_bbox = gt_dict['search_anno'][-1]  # (Ns, batch, 4) (x1,y1,w,h) -> (batch, 4)
        gt_gaussian_maps = generate_heatmap(gt_dict['search_anno'], self.cfg.DATA.SEARCH.SIZE, self.cfg.MODEL.BACKBONE.STRIDE)
        gt_gaussian_maps = gt_gaussian_maps[-1].unsqueeze(1)  # (B,1,H,W)
        
        # import ipdb; ipdb.set_trace()
        # Get boxes
        pred_boxes = pred_dict['pred_boxes']
        if torch.isnan(pred_boxes).any():
            raise ValueError("Network outputs is NAN! Stop Training")
        num_queries = pred_boxes.size(1)
        pred_boxes_vec = box_cxcywh_to_xyxy(pred_boxes).view(-1, 4)  # (B,N,4) --> (BN,4) (x1,y1,x2,y2)
        gt_boxes_vec = box_xywh_to_xyxy(gt_bbox)[:, None, :].repeat((1, num_queries, 1)).view(-1, 4).clamp(min=0.0,
                                                                                                           max=1.0)  # (B,4) --> (B,1,4) --> (BN,4)
        # compute giou and iou
        try:
            giou_loss, iou = self.objective['giou'](pred_boxes_vec, gt_boxes_vec)  # (BN,4) (BN,4)
        except:
            giou_loss, iou = torch.tensor(0.0).cuda(), torch.tensor(0.0).cuda()
        # compute l1 loss
        l1_loss = self.objective['l1'](pred_boxes_vec, gt_boxes_vec)  # (BN,4) (BN,4)
        # compute location loss
        if 'score_map' in pred_dict:
            location_loss = self.objective['focal'](pred_dict['score_map'], gt_gaussian_maps)
        else:
            location_loss = torch.tensor(0.0, device=l1_loss.device)
        # weighted sum
        loss = self.loss_weight['giou'] * giou_loss + self.loss_weight['l1'] * l1_loss + self.loss_weight['focal'] * location_loss
        # Innovation 1: optional self-supervised noise-decoupling regulariser.
        # Disabled (weight 0) in the final recipe: the ablation showed no gain.
        noise_stats = {}
        dec_weight = getattr(self.cfg.MODEL, 'NOISE_LOSS_WEIGHT', 0.0)
        if pred_dict.get('noise_list') and dec_weight > 0:
            from lib.models.layers.noise_decoupling import decoupling_loss
            dec_loss, noise_stats = decoupling_loss(pred_dict['noise_list'], pred_dict['signal_list'])
            loss = loss + dec_weight * dec_loss
            noise_stats['Loss/noise_total'] = dec_loss.item() * dec_weight
        # Innovation 3: modality-attention consistency (attribute-guided;
        # thermal-crossover sequences are over-sampled so their gradient
        # contribution is automatically amplified).
        if pred_dict.get('mod_attn') is not None:
            a_rgb, a_ir = pred_dict['mod_attn']
            cons_weight = getattr(self.cfg.MODEL, 'ATTR_CONSISTENCY_WEIGHT', 0.05)
            log_rgb = F.log_softmax(a_rgb, dim=-1)
            log_ir = F.log_softmax(a_ir, dim=-1)
            p_rgb = log_rgb.exp().detach()
            p_ir = log_ir.exp().detach()
            kl = 0.5 * (F.kl_div(log_rgb, p_ir, reduction='batchmean') +
                        F.kl_div(log_ir, p_rgb, reduction='batchmean'))
            loss = loss + cons_weight * kl
            noise_stats['Loss/mod_consistency'] = kl.item() * cons_weight
        # ce_dte2r = []
        # ce_r2dte = []
        # for i in [11]:
        #     ce_dte2r_i = self.objective['ce'](F.log_softmax(pred_dict['attns'][i][1], dim=-1), F.softmax(pred_dict['attns'][i][0], dim=-1))
        #     ce_dte2r.append(ce_dte2r_i)
        #     ce_r2dte_i = self.objective['ce'](F.log_softmax(pred_dict['attns'][i][0], dim=-1), F.softmax(pred_dict['attns'][i][1], dim=-1))
        #     ce_r2dte.append(ce_r2dte_i)
        # ce_dte2r = sum(ce_dte2r) / len(ce_dte2r)
        # ce_r2dte = sum(ce_r2dte) / len(ce_r2dte)
        # ce_loss = 0.7 * ce_dte2r + 0.3 * ce_r2dte
        # loss = 0.9 * loss + 0.1 * ce_loss
        if return_status:
            # status for log
            mean_iou = iou.detach().mean()
            status = {"Loss/total": loss.item(),
                      "Loss/giou": giou_loss.item(),
                      "Loss/l1": l1_loss.item(),
                      "Loss/location": location_loss.item(),
                    #   "Loss/ce_loss": ce_loss.item(),
                      "IoU": mean_iou.item()}
            status.update(noise_stats)
            return loss, status
        else:
            return loss