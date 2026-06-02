import pandas as pd
from prism import Prism
import argparse
import warnings
import torch
import torch.multiprocessing as mp
import gc
from metadata import _get_original_data

warnings.filterwarnings("ignore")
if __name__ == '__main__':
    mp.set_start_method('spawn')

    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher_epochs", type=int, default=300)
    parser.add_argument("--num_teachers", type=int, default=1000)
    parser.add_argument("--dataset_name", type=str, default="adult")
    
    args = parser.parse_args()
    data = pd.read_csv(_get_original_data(args.dataset_name)).dropna()

    prism = Prism(
        llm="distilgpt2",
        num_teachers=args.num_teachers,
        data=data,
        dataset_name=args.dataset_name,
        teacher_epochs=args.teacher_epochs,
    )
    prism.prepare_data_for_teachers()
    prism.train_teacher_models_in_parallel()
    del prism
    torch.cuda.empty_cache()
    gc.collect()
