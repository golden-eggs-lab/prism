import pandas as pd
from prism import Prism
import argparse
import torch
import torch.multiprocessing as mp
import gc
from metadata import _get_original_data

if __name__ == '__main__':
    mp.set_start_method('spawn')

    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher_epochs", type=int, default=300)
    parser.add_argument("--num_teachers", type=int, default=1000)
    parser.add_argument("--dataset_name", type=str, default="adult")
    parser.add_argument("--min_noise_multiplier", type=float, default=70.0)
    parser.add_argument("--max_noise_multiplier", type=float, default=110.0)
    parser.add_argument("--mapping_method", type=str, default="linear")
    parser.add_argument("--target_epsilon", type=float, default=6.8)
    args = parser.parse_args()
    
    data = pd.read_csv(_get_original_data(args.dataset_name)).dropna()

    prism = Prism(
        llm="distilgpt2",
        num_teachers=args.num_teachers,
        data=data,
        dataset_name=args.dataset_name,
        teacher_epochs=args.teacher_epochs,
    )

    # Sample synthetic data from teacher models
    prism.sample_from_teachers(
        target_epsilon=args.target_epsilon,
        mapping_method=args.mapping_method,
        min_noise_multiplier=args.min_noise_multiplier,
        max_noise_multiplier=args.max_noise_multiplier
    )
    del prism
    torch.cuda.empty_cache()
    gc.collect()
