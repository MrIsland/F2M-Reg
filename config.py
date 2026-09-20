import argparse
import copy
from pathlib import Path
import yaml

def update_recursive(target, source):
    for key, value in source.items():
        if isinstance(value, dict):
            if not isinstance(target.get(key), dict):
                target[key] = {}
            update_recursive(target[key], value)
        else:
            target[key] = copy.deepcopy(value)

def load_config(path, default_path=None, _seen=None):
    path = Path(path).resolve()
    seen = set() if _seen is None else set(_seen)
    if path in seen:
        raise ValueError('Cyclic configuration inheritance: ' + str(path))
    seen.add(path)
    with path.open() as stream:
        current = yaml.safe_load(stream)
    if not isinstance(current, dict):
        raise ValueError('Configuration must be a mapping: ' + str(path))
    parent = current.pop('inherit_from', None)
    cfg = {}
    if parent:
        parent = Path(parent)
        if not parent.is_absolute():
            parent = path.parent / parent
        cfg = load_config(parent, _seen=seen)
    elif default_path:
        cfg = load_config(default_path, _seen=seen)
    update_recursive(cfg, current)
    return cfg

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='F2M-Reg training and evaluation')
    parser.add_argument('--cfg', required=True)
    parser.add_argument('--ckpt_path')
    parser.add_argument('--ckpt_name')
    parser.add_argument('--data-root')
    parser.add_argument('--train-index')
    parser.add_argument('--valid-index')
    parser.add_argument('--test-index')
    parser.add_argument('--output-dir')
    parser.add_argument('--device')
    parser.add_argument('--view-spacing', type=int)
    parser.add_argument('--estimator', choices=['ransac', 'refined_sc2'])
    args = parser.parse_args(argv)
    if bool(args.ckpt_path) != bool(args.ckpt_name):
        parser.error('--ckpt_path and --ckpt_name must be supplied together')
    cfg = load_config(args.cfg)
    for split in ('train', 'valid', 'test'):
        if split in cfg.get('pkl', {}):
            if args.data_root:
                cfg['pkl'][split]['data_path'] = args.data_root
            index = getattr(args, split + '_index')
            if index:
                cfg['pkl'][split]['path'] = index
    if args.ckpt_path:
        cfg['ckpt'].update(load_ckpt=True, ckpt_path=args.ckpt_path, ckpt_name=args.ckpt_name)
    if args.output_dir:
        cfg['data']['output'] = args.output_dir
    if args.device:
        cfg['matching']['device'] = args.device
    if args.view_spacing is not None:
        if args.view_spacing <= 0:
            parser.error('--view-spacing must be positive')
        cfg['hybrid_matching']['view_spacing'] = args.view_spacing
    if args.estimator:
        cfg.setdefault('evaluation', {})['estimator'] = args.estimator
    args.cfg = cfg
    return args
