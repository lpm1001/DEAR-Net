from __future__ import print_function
import datetime
import logging
import math
import os
import time
import sys
import numpy as np
import random
import torch
import torch.utils.data
from torch.utils.data.dataloader import default_collate
from torch import nn
import torch.nn.functional as F
import torchvision
from torchvision import transforms
import utils
from scheduler import WarmupMultiStepLR
from datasets.active import ACTIVESubject
from datasets.hmpear import HmPEARDataset
from datasets.jrdb_act import JRDBActDataset
import models.active_pc as Models


def build_datasets(args):
    """Return (dataset_train, dataset_test) for the requested benchmark."""
    name = args.dataset.lower()
    if name == 'active':
        train_set = ACTIVESubject(
            root=args.data_path, meta=args.data_meta,
            frames_per_clip=args.clip_len, step_between_clips=args.clip_step,
            num_points=args.num_points, train=True)
        test_set = ACTIVESubject(
            root=args.data_path, meta=args.data_meta,
            frames_per_clip=args.clip_len, step_between_clips=args.clip_step,
            num_points=args.num_points, train=False)
    elif name == 'hmpear':
        train_set = HmPEARDataset(
            root=args.data_path, split='train',
            frames_per_clip=args.clip_len, step_between_clips=args.clip_step,
            num_points=args.num_points)
        test_set = HmPEARDataset(
            root=args.data_path, split='test',
            frames_per_clip=args.clip_len, step_between_clips=args.clip_step,
            num_points=args.num_points)
    elif name == 'jrdb_act':
        train_set = JRDBActDataset(
            root=args.data_path, split='train',
            frames_per_clip=args.clip_len, step_between_clips=args.clip_step,
            num_points=args.num_points,
            label_mode=getattr(args, 'jrdb_label_mode', 'primary'))
        test_set = JRDBActDataset(
            root=args.data_path, split='val',
            frames_per_clip=args.clip_len, step_between_clips=args.clip_step,
            num_points=args.num_points,
            label_mode=getattr(args, 'jrdb_label_mode', 'primary'))
    else:
        raise ValueError(f'Unknown --dataset {args.dataset!r}')
    return train_set, test_set



def setup_logging(output_dir):
    logging.basicConfig(
        level=logging.INFO,  
        format='%(asctime)s - %(levelname)s - %(message)s', 
        handlers=[
            logging.FileHandler(os.path.join(output_dir, "training.log")),  
            logging.StreamHandler(sys.stdout)  
        ]
    )


def train_one_epoch(model, criterion, optimizer, lr_scheduler, data_loader, device, epoch, print_freq, lb_weight=0.01):

    model.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value}'))
    metric_logger.add_meter('clips/s', utils.SmoothedValue(window_size=10, fmt='{value:.3f}'))

    raw_model_outer = model.module if hasattr(model, 'module') else model
    track_router = hasattr(raw_model_outer, '_last_router_stats')

    header = 'Epoch: [{}]'.format(epoch)
    for clip, target, _ in metric_logger.log_every(data_loader, print_freq, header):
        start_time = time.time()
        clip, target = clip.to(device), target.to(device)
        model_output = model(clip)

        # ACTIVEPC_MoE returns (output, lb_loss); ACTIVEPC returns output only
        if isinstance(model_output, tuple):
            output, lb_loss = model_output
            # DataParallel gathers scalar lb_loss from each GPU into a vector; reduce it
            if lb_loss.dim() > 0:
                lb_loss = lb_loss.mean()
            loss = criterion(output, target) + lb_weight * lb_loss
            ce_loss_val = (loss - lb_weight * lb_loss).item()
            metric_logger.update(ce=ce_loss_val, aux=lb_loss.item())
        else:
            output = model_output
            loss = criterion(output, target)

        optimizer.zero_grad()
        loss.backward()
        if epoch == 0 and not getattr(optimizer, '_first_step_checked', False):
            grads = [p.grad.detach().norm() for p in model.parameters() if p.grad is not None]
            grad_norm = torch.stack(grads).norm().item()
            if not math.isfinite(loss.item()) or not math.isfinite(grad_norm) or grad_norm == 0:
                raise RuntimeError(f'Invalid first step: loss={loss.item()}, grad_norm={grad_norm}')
            logging.info('First step: loss=%.6f grad_norm=%.6f', loss.item(), grad_norm)
            optimizer._first_step_checked = True
        optimizer.step()

        acc1, acc5 = utils.accuracy(output, target, topk=(1, 5))
        batch_size = clip.shape[0]
        metric_logger.update(loss=loss.item(), lr=optimizer.param_groups[0]["lr"])
        metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)

        # ---- per-step router-level diagnostics (v39) -----------------------
        if track_router:
            raw = model.module if hasattr(model, 'module') else model
            stats = getattr(raw, '_last_router_stats', None)
            if isinstance(stats, list) and len(stats) == 3:
                # average across the 3 layers for a single per-step scalar each
                Hs, peaks, acts, msks, taus, lstds, useMs = [], [], [], [], [], [], []
                for st in stats:
                    K = float(st['level_K'])
                    Hs.append(float(st['mean_token_entropy']) / max(math.log(K), 1e-6))
                    peaks.append(float(st['peak_frac']))
                    acts.append(float(st['active_cluster_mean']) / K)
                    msks.append(float(st['mask_scale_eff']))
                    taus.append(float(st['tau']))
                    lstds.append(float(st['logits_std']))
                    useMs.append(float(st['usage_max']))
                metric_logger.update(
                    H_norm=float(np.mean(Hs)),                  # 0=peaked, 1=uniform
                    peak=float(np.mean(peaks)),                 # 1.0 = collapsed
                    active=float(np.mean(acts)),                # 1.0 = all clusters used
                    mask_s=float(np.mean(msks)),                # mask_scale_eff
                    tau=float(np.mean(taus)),                   # gumbel temperature
                    logit_std=float(np.mean(lstds)),            # logits magnitude
                    use_max=float(np.mean(useMs)),              # max cluster usage
                )
            rl_sum = getattr(raw, '_last_router_loss_sum', None)
            sl = getattr(raw, '_last_spec_loss', None)
            if rl_sum is not None and sl is not None:
                metric_logger.update(
                    spec=float(sl.item() if torch.is_tensor(sl) else sl),
                    rloss=float(rl_sum.item() if torch.is_tensor(rl_sum) else rl_sum),
                )

        metric_logger.meters['clips/s'].update(batch_size / (time.time() - start_time))
        lr_scheduler.step()
        sys.stdout.flush()

def evaluate(model, criterion, data_loader, device):
    model.eval()
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'
    video_prob = {}
    video_label = {}
    all_gate_weights = []
    all_cross_attn = []
    # v39: aggregate per-layer router health under EVAL (argmax) path
    eval_router_active = [[], [], []]   # mean #active clusters per sample
    eval_router_peak = [[], [], []]     # peak fraction per batch
    eval_router_use_max = [[], [], []]  # max usage per batch
    eval_router_K = [None, None, None]
    with torch.no_grad():
        for clip, target, video_idx in metric_logger.log_every(data_loader, 100, header):
            clip = clip.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            model_output = model(clip)

            # ACTIVEPC_MoE returns (output, lb_loss); ACTIVEPC returns output only
            if isinstance(model_output, tuple):
                output, _ = model_output
            else:
                output = model_output

            # Collect monitoring stats
            raw_model = model.module if hasattr(model, 'module') else model
            if hasattr(raw_model, '_last_gate_weights'):
                all_gate_weights.append(raw_model._last_gate_weights.cpu())
            if hasattr(raw_model, '_last_cross_attn'):
                all_cross_attn.append(raw_model._last_cross_attn.cpu())
            # v39: per-layer router stats (eval path uses hard argmax, this is
            # the strictest collapse test).
            rstats = getattr(raw_model, '_last_router_stats', None)
            if isinstance(rstats, list) and len(rstats) == 3:
                for li, st in enumerate(rstats):
                    eval_router_active[li].append(float(st['active_cluster_mean']))
                    eval_router_peak[li].append(float(st['peak_frac']))
                    eval_router_use_max[li].append(float(st['usage_max']))
                    eval_router_K[li] = int(st['level_K'])

            loss = criterion(output, target)

            acc1, acc5 = utils.accuracy(output, target, topk=(1, 5))
            prob = F.softmax(input=output, dim=1)

            batch_size = clip.shape[0]
            target = target.cpu().numpy()
            video_idx = video_idx.cpu().numpy()
            prob = prob.cpu().numpy()
            for i in range(batch_size):
                idx = video_idx[i]
                if idx in video_prob:
                    video_prob[idx] += prob[i]
                else:
                    video_prob[idx] = prob[i]
                    video_label[idx] = target[i]
            metric_logger.update(loss=loss.item())
            metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)
            metric_logger.meters['acc5'].update(acc5.item(), n=batch_size)
    metric_logger.synchronize_between_processes()

    logging.info(' * Clip Acc@1 {top1.global_avg:.3f} Clip Acc@5 {top5.global_avg:.3f}'.format(
        top1=metric_logger.acc1, top5=metric_logger.acc5))

    video_pred = {k: np.argmax(v) for k, v in video_prob.items()}
    pred_correct = [video_pred[k] == video_label[k] for k in video_pred]
    total_acc = np.mean(pred_correct)

    class_count = [0] * data_loader.dataset.num_classes
    class_correct = [0] * data_loader.dataset.num_classes

    for k, v in video_pred.items():
        label = video_label[k]
        class_count[label] += 1
        class_correct[label] += (v == label)
    class_acc = [c / float(s) if s > 0 else 0 for c, s in zip(class_correct, class_count)]

    logging.info(' * Video Acc@1 %f' % total_acc)
    logging.info(' * Class Acc@1 %s' % str(class_acc))

    # v39: print router health under EVAL path (where argmax is brittle).
    # active = mean #unique clusters that any token argmax-hits per sample.
    # If active == 1.0 / K -> SA-MR has collapsed (the v38 failure mode).
    if any(eval_router_K):
        for li in range(3):
            if eval_router_K[li] is None or not eval_router_active[li]:
                continue
            K = eval_router_K[li]
            a = float(np.mean(eval_router_active[li]))
            p = float(np.mean(eval_router_peak[li]))
            um = float(np.mean(eval_router_use_max[li]))
            status = 'OK'
            if a < 1.5:
                status = 'COLLAPSED'      # eval picks <2 clusters on avg
            elif p > 0.8 or um > 0.8:
                status = 'NEAR-COLLAPSE'
            logging.info(
                ' * [router-eval] L%d K=%d  active=%.2f/%d  peak=%.2f  usage_max=%.2f  -> %s'
                % (li + 1, K, a, K, p, um, status)
            )

    # Print MoE gate statistics
    if all_gate_weights:
        gw = torch.cat(all_gate_weights, dim=0)           # [N_total, num_experts]
        gw_mean = gw.mean(dim=0).numpy()                  # avg weight per expert
        gw_std = gw.std(dim=0).numpy()                    # spread per expert
        top1_choices = gw.argmax(dim=1)                    # which expert is top-1
        num_experts = gw.shape[1]
        top1_ratio = [(top1_choices == i).float().mean().item() for i in range(num_experts)]
        expert_labels = ['T-fine', 'T-med', 'T-coarse', 'Mamba'][:num_experts]
        logging.info(' * Gate weights mean=%s  std=%s  experts=%s' % (
            np.array2string(gw_mean, precision=4), np.array2string(gw_std, precision=4),
            expert_labels))
        logging.info(' * Gate top-1 selection ratio=%s' % (
            np.array2string(np.array(top1_ratio), precision=4)))

    # Print cross-expert attention matrix (for v8)
    if all_cross_attn:
        ca = torch.cat(all_cross_attn, dim=0)  # [N_total, 3, 3]
        ca_mean = ca.mean(dim=0).numpy()        # avg 3x3 attention matrix
        logging.info(' * Cross-Expert Attention (row=query, col=key):')
        labels = ['fine', 'medium', 'coarse']
        for i, label in enumerate(labels):
            logging.info('     %s → %s' % (label,
                np.array2string(ca_mean[i], precision=4)))

    return total_acc

def main(args):

    # setup_seed(3407)
    if args.output_dir:
        utils.mkdir(args.output_dir)
        setup_logging(args.output_dir) 

    logging.info(args)
    logging.info("torch version: %s", torch.__version__)
    logging.info("torchvision version: %s", torchvision.__version__)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda')

    logging.info("Loading data")
    dataset, dataset_test = build_datasets(args)

    data_loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True)
    data_loader_test = torch.utils.data.DataLoader(
        dataset_test, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True)

    logging.info("Creating model")
    Model = getattr(Models, args.model)
    if args.model == 'ACTIVEPC_MoE_v13':
        model = Model(
            radius=args.radius, nsamples=args.nsamples, spatial_stride=args.spatial_stride,
            temporal_kernel_size=args.temporal_kernel_size, temporal_stride=args.temporal_stride,
            dim=args.dim, depth=args.depth, heads=args.heads, dim_head=args.dim_head, dropout1=args.dropout1,
            mlp_dim=args.mlp_dim, num_classes=dataset.num_classes, dropout2=args.dropout2,
            num_tokens_1=args.num_tokens_1, num_tokens_2=args.num_tokens_2, num_tokens_3=args.num_tokens_3,
            enable_mask_routing=bool(args.enable_mask_routing),
            enable_residual_routing=bool(args.enable_residual_routing),
            enable_lb_loss=bool(args.enable_lb_loss),
        )
    else:
        model = Model(
            radius=args.radius, nsamples=args.nsamples, spatial_stride=args.spatial_stride,
            temporal_kernel_size=args.temporal_kernel_size, temporal_stride=args.temporal_stride,
            dim=args.dim, depth=args.depth, heads=args.heads, dim_head=args.dim_head, dropout1=args.dropout1,
            mlp_dim=args.mlp_dim, num_classes=dataset.num_classes, dropout2=args.dropout2,
            num_tokens_1=args.num_tokens_1, num_tokens_2=args.num_tokens_2, num_tokens_3=args.num_tokens_3,
        )

    model.tube_embedding1.geometry_mode = args.geometry
    model.routing_mode = args.routing
    model.use_bsl = args.bsl
    if args.bsl and args.routing != 'sample':
        raise ValueError('BSL requires sample-adaptive routing')
    for branch in (model.transformer1, model.transformer2, model.transformer3):
        branch.disable_token_mask = args.routing == 'none'

    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)

    warmup_iters = args.lr_warmup_epochs * len(data_loader)
    lr_milestones = [len(data_loader) * m for m in args.lr_milestones]
    lr_scheduler = WarmupMultiStepLR(optimizer, milestones=lr_milestones, gamma=args.lr_gamma,
                                     warmup_iters=warmup_iters, warmup_factor=1e-5)

    acc = -1.0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
        args.start_epoch = checkpoint['epoch'] + 1
        acc = checkpoint['best_accuracy']
        torch.set_rng_state(checkpoint['torch_rng'])
        torch.cuda.set_rng_state(checkpoint['cuda_rng'])
        np.random.set_state(checkpoint['numpy_rng'])
        random.setstate(checkpoint['python_rng'])

    logging.info("Start training")
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        # v39: anneal gumbel-softmax tau (no-op for other models)
        raw_for_anneal = model.module if hasattr(model, 'module') else model
        if hasattr(raw_for_anneal, 'set_routing_state'):
            cur_tau = raw_for_anneal.set_routing_state(epoch, args.epochs)
            logging.info(f'[router] epoch {epoch}: gumbel tau set to {cur_tau:.3f}')

        train_one_epoch(model, criterion, optimizer, lr_scheduler, data_loader, device, epoch, args.print_freq, lb_weight=args.lb_weight)

        # v39: post-epoch router health summary (using last training-step stats)
        if hasattr(raw_for_anneal, 'summarize_router_health'):
            logging.info(f'[router] epoch {epoch} health: {raw_for_anneal.summarize_router_health()}')

        score = evaluate(model, criterion, data_loader_test, device=device)
        improved = score > acc
        acc = max(acc, score)

        if args.output_dir:
            checkpoint = {
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'lr_scheduler': lr_scheduler.state_dict(),
                'epoch': epoch,
                'args': args, 'best_accuracy': acc,
                'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state(),
                'numpy_rng': np.random.get_state(),
                'python_rng': random.getstate(),
            }
            latest = os.path.join(args.output_dir, 'checkpoint.pth')
            torch.save(checkpoint, latest + '.tmp')
            if improved:
                best = os.path.join(args.output_dir, 'best.pth')
                os.link(latest + '.tmp', best + '.tmp')
                os.replace(best + '.tmp', best)
            os.replace(latest + '.tmp', latest)

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    logging.info(f'Training time {total_time_str}')
    logging.info(f'Best Accuracy {acc}')


def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description='ACTIVE-PC Model Training')

    parser.add_argument('--data-path', default='./data/ACTIVE', type=str, help='dataset')
    parser.add_argument('--data-meta', default='datasets/active.list', help='dataset')
    parser.add_argument('--dataset', default='active', type=str,
                        choices=['active', 'hmpear', 'jrdb_act'],
                        help='which dataset to train on')
    parser.add_argument('--jrdb-label-mode', default='primary', type=str,
                        choices=['primary', 'multi'])
    parser.add_argument('--seed', default=0, type=int, help='random seed')
    parser.add_argument('--model', default='ACTIVEPC_MoE_v39_nogate_special_loss', type=str, help='model')
    parser.add_argument('--clip-len', default=12, type=int, metavar='N', help='number of frames per clip')
    parser.add_argument('--clip-step', default=1, type=int, metavar='N', help='steps between frame sampling')
    parser.add_argument('--num-points', default=768, type=int, metavar='N', help='number of points per frame')
    parser.add_argument('--radius', default=0.2, type=float, help='radius for the ball query')
    parser.add_argument('--nsamples', default=32, type=int, help='number of neighbors for the ball query')
    parser.add_argument('--spatial-stride', default=32, type=int, help='spatial subsampling rate')
    parser.add_argument('--temporal-kernel-size', default=3, type=int, help='temporal kernel size')
    parser.add_argument('--temporal-stride', default=2, type=int, help='temporal stride')
    parser.add_argument('--dim', default=512, type=int, help='transformer dim')  
    parser.add_argument('--depth', default=5, type=int, help='transformer depth')
    parser.add_argument('--heads', default=8, type=int, help='transformer head')
    parser.add_argument('--dim-head', default=160, type=int, help='transformer dim for each head') 
    parser.add_argument('--mlp-dim', default=1024, type=int, help='transformer mlp dim')           
    parser.add_argument('--dropout1', default=0.0, type=float, help='transformer dropout')
    parser.add_argument('--dropout2', default=0.5, type=float, help='classifier dropout')
    parser.add_argument('--num-tokens-1', default=16, type=int, help='number of routing tokens for level 1 (finest, 96 pts)')
    parser.add_argument('--num-tokens-2', default=8, type=int, help='number of routing tokens for level 2 (medium, 48 pts)')
    parser.add_argument('--num-tokens-3', default=4, type=int, help='number of routing tokens for level 3 (coarsest, 24 pts)')
    parser.add_argument('--lb-weight', default=0.01, type=float, help='load balancing loss weight for MoE gate')
    parser.add_argument('--enable-mask-routing', default=1, type=int, choices=[0, 1],
                        help='1 to enable mask routing (default), 0 to disable')
    parser.add_argument('--enable-residual-routing', default=0, type=int, choices=[0, 1],
                        help='1 to enable residual routing (default), 0 to disable')
    parser.add_argument('--enable-lb-loss', default=1, type=int, choices=[0, 1],
                        help='1 to enable load-balance loss for ACTIVEPC_MoE_v13, 0 to disable (default)')
    parser.add_argument('-b', '--batch-size', default=16, type=int)
    parser.add_argument('--epochs', default=50, type=int, metavar='N', help='number of total epochs to run')
    parser.add_argument('-j', '--workers', default=24, type=int, metavar='N', help='number of data loading workers (default: 16)')
    parser.add_argument('--lr', default=0.01, type=float, help='initial learning rate') 
    parser.add_argument('--momentum', default=0.9, type=float, metavar='M', help='momentum')
    parser.add_argument('--wd', '--weight-decay', default=1e-4, type=float, metavar='W', help='weight decay (default: 1e-4)', dest='weight_decay')
    parser.add_argument('--lr-milestones', nargs='+', default=[20, 30], type=int, help='decrease lr on milestones')
    parser.add_argument('--lr-gamma', default=0.1, type=float, help='decrease lr by a factor of lr-gamma')
    parser.add_argument('--lr-warmup-epochs', default=10, type=int, help='number of warmup epochs')
    parser.add_argument('--print-freq', default=100, type=int, help='print frequency')
    parser.add_argument('--output-dir', default='output/active_moev39_nogate_lb_1', type=str, help='path where to save')
    parser.add_argument('--resume', default='', help='resume from checkpoint')
    parser.add_argument('--start-epoch', default=0, type=int, metavar='N', help='start epoch')
    parser.add_argument('--geometry', choices=('fixed','dp_only','ls_only','full'), default='full')
    parser.add_argument('--routing', choices=('none','token','sample'), default='sample')
    parser.add_argument('--bsl', action='store_true')
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    main(args)

