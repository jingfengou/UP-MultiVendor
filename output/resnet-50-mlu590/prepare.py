from pathlib import Path
from copy import deepcopy
import yaml

run = Path('/runup')
dataset = Path('/imagenet')
base = yaml.safe_load(Path('configs/benchmarks/three_vendor/resnet50.yaml').read_text())
base['runtime']['platform'] = 'cambricon_mlu'
# CNNL on this SDK reports benchmark unavailable. Retain the supported policies.
base['runtime']['dnn'].pop('benchmark')
for key, split in [('train', 'train'), ('test', 'val')]:
    kwargs = base['dataset'][key]['dataset']['kwargs']
    kwargs['meta_file'] = str(dataset / 'meta' / (split + '.txt'))
    kwargs['image_reader']['kwargs']['image_dir'] = str(dataset / split)
    lines = (dataset / 'meta' / (split + '.txt')).read_text().splitlines()
    subset = [lines[i * len(lines) // 64] for i in range(64)]
    for line in subset:
        image, label = line.rsplit(' ', 1)
        assert (dataset / split / image).is_file() and 0 <= int(label) < 1000
    (run / (split + '_smoke.txt')).write_text('\n'.join(subset) + '\n')
for name, cards in [('single', 1), ('double', 2), ('full', 4)]:
    config = deepcopy(base)
    config['runtime']['expected_world_size'] = cards
    config['saver'].update(pretrain_model='/runup/resnet50-seed131.pth',
                           save_dir=f'/runup/{name}/checkpoints',
                           results_dir=f'/runup/{name}/results')
    if name != 'full':
        config['runtime']['fp16'] = name == 'double'
        config['trainer']['max_epoch'] = 1
        config['trainer']['lr_scheduler'].update(warmup_iter=0)
        config['trainer']['lr_scheduler']['kwargs']['milestones'] = [1]
        for key, split in [('train', 'train'), ('test', 'val')]:
            config['dataset'][key]['dataset']['kwargs']['meta_file'] = f'/runup/{split}_smoke.txt'
            config['dataset'][key]['batch_sampler']['kwargs']['batch_size'] = 8
            config['dataset'][key]['dataloader']['kwargs']['num_workers'] = 0
    (run / (name + '.yaml')).write_text(yaml.safe_dump(config, sort_keys=False))
