# 评测时仅需 depth_utils，训练数据集类的顶层 import 做容错处理，
# 避免缺少 pycocotools 等可选依赖导致评测脚本无法启动。
def _safe_import(module, name):
    try:
        m = __import__('lib.train.dataset.' + module, fromlist=[name])
        globals()[name] = getattr(m, name)
    except Exception:
        globals()[name] = None

for _mod, _name in [
    ('lasot', 'Lasot'),
    ('got10k', 'Got10k'),
    ('tracking_net', 'TrackingNet'),
    ('imagenetvid', 'ImagenetVID'),
    ('coco', 'MSCOCO'),
    ('coco_seq', 'MSCOCOSeq'),
    ('got10k_lmdb', 'Got10k_lmdb'),
    ('lasot_lmdb', 'Lasot_lmdb'),
    ('imagenetvid_lmdb', 'ImagenetVID_lmdb'),
    ('coco_seq_lmdb', 'MSCOCOSeq_lmdb'),
    ('tracking_net_lmdb', 'TrackingNet_lmdb'),
    ('lasher', 'LasHeR'),
    ('lasher', 'NOT156'),
    ('depthtrack', 'DepthTrack'),
    ('visevent', 'VisEvent'),
]:
    _safe_import(_mod, _name)
