# 运行命令:
#   cd /workspace/MoleculeFormer && nohup python train_main.py > /dev/null 2>&1 &
#
# 修改数据集: 编辑下方 path 即可（dataset_tag 自动派生）
# 所有日志（INFO / DEBUG / console）统一输出到 log/ 目录

from argparse import Namespace
from logging import Logger
import numpy as np
import os, sys, torch

from model.train import fold_train
from model.tool import set_log, set_train_argument, get_task_name, mkdir
from model.train import training
import time

if __name__ == '__main__':
    args = set_train_argument()  # 命令行参数优先，未传的用 argparse 默认值

    # ============================================================
    # 实验配置 — PPB(RAT) FPonly (回归 RMSE)
    # 169 样本，预估 ~2 min
    # ============================================================
    args.num_folds = 10
    args.epochs = 20
    args.dataset_type = 'regression'
    args.model_type = 'FPonly'
    args.metric = 'rmse'
    args.split_type = 'ratio_random'
    args.dropout = 0
    args.hidden_size = 100
    args.seed = 0

    path = 'Data/ADME/split_results/LOG PLASMA PROTEIN BINDING (RAT) (% unbound).csv'
    # dataset_tag 自动从 path 派生，避免手动不同步导致日志覆盖
    dataset_tag = path.rsplit('.', 1)[0].replace('/', '_').replace(' ', '_')
    args.data_path = path
    # ============================================================

    # 日志/模型保存路径（包含模型+数据集，并行跑互不冲突）
    args.save_path = f'model_save_{args.model_type}_{args.split_type}_{args.metric}_{args.seed}_{args.force_field}_{dataset_tag}'
    args.log_path = f'log/{args.model_type}_{args.split_type}_{args.metric}_{args.seed}_{args.force_field}_{dataset_tag}'

    log = set_log('', args.log_path)

    # 控制台输出也捕获到 log/ 目录（tqdm 进度条等）
    console_log_path = f'{args.log_path}-console.log'
    sys.stdout = type('_Tee', (object,), {
        '__init__': lambda self, a, b: setattr(self, '_f', open(b, 'w', buffering=1)) or setattr(self, '_o', a),
        'write': lambda self, s: (self._o.write(s), self._f.write(s)),
        'flush': lambda self: (self._o.flush(), self._f.flush()),
    })(sys.stdout, console_log_path)

    start_time = time.time()
    start_time_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start_time))
    log.info(f"Training starts at {start_time_str, path}")
    training(args, log)

    end_time = time.time()
    elapsed_time = end_time - start_time
    end_time_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(end_time))
    log.info(f"Training ends at {end_time_str, path}")
    log.info(f"Training for dataset {path} took {elapsed_time:.2f} seconds.")

    torch.cuda.empty_cache()
