import os
import logging
import warnings
import time
import gc
import random
import re
import math
import sqlite3
import h5py
import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.cuda.amp import GradScaler, autocast
from multiprocessing import Process, Queue
from collections import defaultdict
from typing import List, Optional, Dict, Any, Set, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from tqdm.auto import tqdm
from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    logging as hf_logging
)
from datasets import Dataset, DatasetDict
from accelerate import Accelerator
from opacus.accountants import RDPAccountant
from trienode import TrieNode
from metadata import _get_bin_info, _get_order, _get_dc_string
from privacy_accounting import compute_epsilon_opacus, find_max_queries_opacus
import psutil
import GPUtil

os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", category=UserWarning)

logging.basicConfig(
    level=logging.INFO,  # Set the base logging level to INFO
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
    force=True,
)

def gpu_worker(gpu_id, model_paths, llm, pad_token_id, task_queue, result_queue):
    """
    Worker process that runs on a specific GPU and handles sampling tasks.
    """

    device = torch.device(f'cuda:{gpu_id}')
    models = []
    for model_path in model_paths:
        if not os.path.exists(model_path):
            logging.error(f"Model file {model_path} does not exist. Skipping.")
            continue
        model = AutoModelForCausalLM.from_pretrained(
            llm,
            pad_token_id=pad_token_id
        )
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.half()
        model.eval()
        models.append(model)
        logging.info(f"GPU{gpu_id} loaded model {model_path.split('/')[-1]}")
    logging.info(f"GPU{gpu_id} loaded {len(models)} models.")
    get_gpu_info(gpu_id)
    while True:
        task = task_queue.get()
        if task == 'STOP':
            break
        input_ids, temperature = task
        input_ids = input_ids.to(device)
        sampled_tokens = []
        with torch.inference_mode():
            for model in models:
                outputs = model(input_ids=input_ids)
                logits = outputs.logits[:, -1, :] / temperature
                probs = torch.nn.functional.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).item()
                sampled_tokens.append(next_token)
        result_queue.put(sampled_tokens)

def gpu_train_worker(
    gpu_id: int,
    model_indices: List[int],
    llm: str,
    tokenizer: AutoTokenizer,
    config: AutoConfig,
    teacher_dataset_dict: DatasetDict,
    teacher_save_path: str,
    teacher_epochs: int,
    **train_kwargs
):
    """
    Worker function to train a subset of teacher models on a specific GPU.

    Args:
        gpu_id (int): ID of the GPU to use.
        model_indices (List[int]): List of teacher model indices to train.
        llm (str): Identifier for the language model.
        tokenizer (AutoTokenizer): Tokenizer instance.
        config (AutoConfig): Configuration for the model.
        teacher_dataset_dict (DatasetDict): Dictionary containing datasets for each teacher.
        teacher_save_path (str): Directory path to save trained models.
        teacher_epochs (int): Number of training epochs.
        **train_kwargs: Additional keyword arguments for TrainingArguments.
    """
    device = torch.device(f'cuda:{gpu_id}')
    torch.cuda.set_device(device)
    logging.info(f"GPU{gpu_id}: Training worker started with models {model_indices}")

    for model_id in model_indices:
        try:
            logging.info(f"GPU{gpu_id}: Loading model teacher_id{model_id}.pt")
            model = AutoModelForCausalLM.from_pretrained(
                llm,
                pad_token_id=tokenizer.pad_token_id
            ).to(device)

            model_path = os.path.join(teacher_save_path, f"teacher_id{model_id}.pt")
            if os.path.exists(model_path):
                model.load_state_dict(torch.load(model_path, map_location=device))
                logging.info(f"GPU{gpu_id}: Loaded existing state for teacher_id{model_id}.pt")
            else:
                logging.warning(f"GPU{gpu_id}: Model file {model_path} does not exist. Initializing.")

            model.train()

            dataset_key = f"teacher_{model_id}"
            if dataset_key not in teacher_dataset_dict:
                logging.error(f"GPU{gpu_id}: Dataset {dataset_key} not found. Skipping model {model_id}.")
                continue

            dataset = teacher_dataset_dict[dataset_key]

            data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
            training_args = TrainingArguments(
                output_dir=teacher_save_path,
                num_train_epochs=teacher_epochs,
                per_device_train_batch_size=32,
                save_strategy="no",
                logging_dir=os.path.join(teacher_save_path, f"logs_teacher_{model_id}"),
                logging_steps=100,
                disable_tqdm=True,  # Disable the progress bar
                **train_kwargs,
            )

            trainer = Trainer(
                args=training_args,
                model=model,
                train_dataset=dataset,
                data_collator=data_collator,
            )

            logging.info(f"GPU{gpu_id}: Starting training for teacher_id{model_id}.pt")
            trainer.train()
            logging.info(f"GPU{gpu_id}: Finished training for teacher_id{model_id}.pt")

            model.eval()
            save_path = os.path.join(teacher_save_path, f"teacher_id{model_id}.pt")
            torch.save(model.state_dict(), save_path)
            logging.info(f"GPU{gpu_id}: Saved trained model to {save_path}")

            # Clean up
            del model
            torch.cuda.empty_cache()
            gc.collect()

        except Exception as e:
            logging.error(f"GPU{gpu_id}: Error training teacher_id{model_id}.pt - {e}")

    logging.info(f"GPU{gpu_id}: Training worker completed.")


def get_gpu_info(gpu_id: int):
    gpus = GPUtil.getGPUs()
    if gpu_id >= len(gpus):
        logging.error(f"Invalid GPU ID: {gpu_id}. Only {len(gpus)} GPUs available.")
        return
    gpu = gpus[gpu_id]
    logging.info(f"GPU ID: {gpu.id}")
    logging.info(f"GPU Name: {gpu.name}")
    logging.info(f"Total Memory: {gpu.memoryTotal:.2f} MB")
    logging.info(f"Used Memory: {gpu.memoryUsed:.2f} MB")
    logging.info(f"Free Memory: {gpu.memoryFree:.2f} MB")
    logging.info(f"GPU Load: {gpu.load * 100:.2f}%")
    logging.info(f"GPU Temperature: {gpu.temperature} °C")
    logging.info("-" * 40)

class Prism:
    def __init__(
        self,
        llm: str,
        num_teachers: int,
        data: pd.DataFrame,
        dataset_name: str,
        teacher_epochs: int,
        data_bin: bool = True,
        pretrained: bool = True,
        experiment_dir: str = "exp",
        home_dir: str = ".",
    ): 
        print('------------------------------------------------------')
        logging.info("------------------------------------------------------")
        logging.info(f"* Creating Prism object with {num_teachers} teachers")
        logging.info(f"* Teacher epochs: {teacher_epochs}")

        # Model and tokenizer for student and teachers
        self.llm = llm
        self.tokenizer = AutoTokenizer.from_pretrained(self.llm)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Update model configuration with pad_token_id
        self.config = AutoConfig.from_pretrained(self.llm)
        self.config.pad_token_id = self.tokenizer.pad_token_id
        self.config.eos_token_id = self.tokenizer.eos_token_id
        
        # Bin data
        self.dataset_name = dataset_name
        logging.info(self.dataset_name)
        logging.info(data_bin)
        self.data = data
        if data_bin:
            self.bin_info = _get_bin_info(self.dataset_name)
            self.data, self.bin_metadata = self.bin_data(self.bin_info, data)
        else:
            self.bin_info = {}
        self.order_data()
        self.max_length = self.get_max_length()
        self.value_token_list_length = self.get_value_token_list_length()
        self.columns: List[str] = self.data.columns.to_list()
        self.token_tries: List[TrieNode] = []
        self.build_token_tries()
        # Initialize numerical columns
        self.int_cols = data.select_dtypes(include=[np.int64]).columns.tolist()
        self.float_cols = data.select_dtypes(include=[np.float64]).columns.tolist()
        self.non_num_cols = data.select_dtypes(exclude=[np.number]).columns.tolist()
        # Model training parameters
        self.pretrained = pretrained
        self.num_teachers = num_teachers
        self.teacher_epochs = teacher_epochs
        # Experiment path construction
        self.experiment_dir = home_dir + "/" + experiment_dir
        self.experiment_path = os.path.join(
            self.experiment_dir,
            self.dataset_name,
            f"{self.llm}_teacher{self.num_teachers}_teacherEpochs{int(self.teacher_epochs)}",
        )

        paths = ["data", "teachers", "student"]
        self.df_save_path, self.teacher_save_path, self.student_save_path = [
            os.path.join(self.experiment_path, path) for path in paths
        ]
        for path in [self.df_save_path, self.teacher_save_path, self.student_save_path]:
            os.makedirs(path, exist_ok=True)

        self.dc_string = _get_dc_string(self.dataset_name)
        self.map_columns_to_dcs()        

    def bin_data(
        self, 
        bin_info: Dict[str, List[Any]], 
        df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, Dict[str, Dict[Any, List[Any]]]]:
        """
        Bins numerical columns in the dataframe based on bin_info.

        Parameters:
        - bin_info: Dictionary containing binning information for each column.
        - df: pandas DataFrame to be binned.

        Returns:
        - binned_df: DataFrame with binned numerical columns.
        - metadata: Dictionary containing bin mappings for recovery.
        """
        binned_df = df.copy()
        metadata = {}

        for column, info in bin_info.items():
            special_values, method, num_bins, round_rule = info
            metadata[column] = {}

            # Preserve special values
            is_special = binned_df[column].isin(special_values)

            # Values to bin
            to_bin = binned_df.loc[~is_special, column]

            # Determine bin edges
            if method == "quantile":
                try:
                    bin_edges = to_bin.quantile(q=np.linspace(0, 1, num_bins + 1)).unique()
                    bin_edges = np.unique(bin_edges)  # Remove duplicates
                    actual_bins = len(bin_edges) - 1
                    if actual_bins < num_bins:
                        print(f"Warning: Not enough unique quantiles for column '{column}'. Expected {num_bins} bins, but got {actual_bins} bins.")
                        num_bins = actual_bins
                except ValueError:
                    # If there are not enough unique values for quantiles
                    bin_edges = np.linspace(to_bin.min(), to_bin.max(), num_bins + 1)
            elif method == "bucket":
                bin_edges = np.linspace(to_bin.min(), to_bin.max(), num_bins + 1)
            else:
                raise ValueError(f"Unknown binning method '{method}' for column '{column}'.")

            # Assign bins
            binned_series = pd.cut(to_bin, bins=bin_edges, include_lowest=True, duplicates='drop')

            # Group by bins and compute average of original values
            bin_means = to_bin.groupby(binned_series).mean()

            # Initialize bin_means DataFrame to ensure all bins are present
            bin_means = bin_means.reindex(binned_series.cat.categories)

            # Apply rounding rules
            if pd.api.types.is_integer_dtype(df[column]):
                # Rounding to nearest multiple of 10^round_rule
                factor = 10 ** round_rule
                bin_means_non_nan = bin_means.dropna()
                bin_means_non_nan = (bin_means_non_nan / factor).round() * factor
                bin_means_non_nan = bin_means_non_nan.astype(int)
            else:
                # Rounding to specified number of decimal places
                bin_means_non_nan = bin_means.dropna().round(round_rule)

            # Initialize bin_means_updated with appropriate dtype
            if pd.api.types.is_integer_dtype(df[column]):
                bin_means_updated = pd.Series(index=bin_means.index, dtype=int)
            else:
                bin_means_updated = pd.Series(index=bin_means.index, dtype=float)

            # Prepare metadata and handle empty bins
            for interval in binned_series.cat.categories:
                if interval in bin_means.index:
                    mean_value = bin_means.loc[interval]
                else:
                    mean_value = np.nan

                if pd.notna(mean_value):
                    original_values = to_bin[binned_series == interval].tolist()
                    if original_values:
                        if pd.api.types.is_integer_dtype(df[column]):
                            bin_avg = int(round(mean_value / factor) * factor)
                        else:
                            bin_avg = float(round(mean_value, round_rule))  # Ensure float
                        metadata[column][bin_avg] = original_values
                    else:
                        bin_low = interval.left
                        bin_high = interval.right
                        median = (bin_low + bin_high) / 2
                        if pd.api.types.is_integer_dtype(df[column]):
                            median = int(round(median / factor) * factor)
                        else:
                            median = float(round(median, round_rule))  # Ensure float
                        bin_avg = median
                        metadata[column][bin_avg] = []
                    bin_means_updated.loc[interval] = bin_avg
                else:
                    bin_low = interval.left
                    bin_high = interval.right
                    median = (bin_low + bin_high) / 2
                    if pd.api.types.is_integer_dtype(df[column]):
                        median = int(round(median / factor) * factor)
                    else:
                        median = float(round(median, round_rule))  # Ensure float
                    bin_avg = median
                    metadata[column][bin_avg] = []
                    bin_means_updated.loc[interval] = bin_avg

            # Replace original values with bin averages
            if pd.api.types.is_integer_dtype(df[column]):
                binned_df.loc[~is_special, column] = binned_series.map(bin_means_updated).astype(int)
            else:
                binned_df.loc[~is_special, column] = binned_series.map(bin_means_updated).astype(float)

            # Convert bin_means_updated to integer if necessary, ensuring no NaNs exist
            if pd.api.types.is_integer_dtype(df[column]):
                binned_df[column] = binned_df[column].astype(int)
        return binned_df, metadata



    def init_sqlite_db(self):
        self.conn = sqlite3.connect(':memory:')
        self.cursor = self.conn.cursor()

        columns_definition = []
        for col in self.columns:
            if col in self.int_cols:
                columns_definition.append(f'"{col}" INTEGER')
            elif col in self.float_cols:
                columns_definition.append(f'"{col}" REAL')
            else: 
                columns_definition.append(f'"{col}" TEXT')
        
        columns_definition_str = ", ".join(columns_definition)
        create_table_query = f'CREATE TABLE IF NOT EXISTS generated_data (tid INTEGER PRIMARY KEY AUTOINCREMENT, {columns_definition_str})'
        self.cursor.execute(create_table_query)
        self.conn.commit()

        for column in self.columns_to_dcs.keys():
            index_query = f'CREATE INDEX IF NOT EXISTS idx_{column} ON generated_data("{column}")'
            self.cursor.execute(index_query)
        self.conn.commit()

    def close_sqlite_db(self):
        self.conn.close()

    def get_memory_info(self):
        memory_info = psutil.virtual_memory()
        logging.info(f"Total memory: {memory_info.total / (1024 ** 3):.2f} GB")
        logging.info(f"Used memory: {memory_info.used / (1024 ** 3):.2f} GB")
        logging.info(f"Available memory: {memory_info.available / (1024 ** 3):.2f} GB")
        logging.info(f"Memory usage: {memory_info.percent}%")
    
    def order_data(self) -> None:
        column_order = _get_order(self.dataset_name)
        self.data = self.data.reindex(columns=column_order)
        self.columns = self.data.columns.tolist()
        logging.info(f"Data columns reordered: {self.columns}")

    def get_max_length(self) -> int:
        def tuple_into_sentence(sample):
            sentence = ", ".join([f"{col} is {str(sample[col]).strip()}" for col in self.columns]) + ","
            return {"sentence": sentence}

        all_sentences = self.data.apply(tuple_into_sentence, axis=1).tolist()

        tokenized_sentences = [self.tokenizer(sentence['sentence'])['input_ids'] for sentence in all_sentences]
        max_length = max(len(tokens) for tokens in tokenized_sentences)
        logging.info(f"Max token length of tokenized sentences: {max_length}")
        return max_length

    def build_token_tries(self) -> None:
        """
        Builds a token trie for each column value and stores them in self.token_tries.
        Each trie is an instance of TrieNode.
        """
        logging.info("------------------------------------------------------")
        logging.info("* Building token tries for each column")
        self.columns_to_unique_values = {}
        for idx, column in enumerate(self.columns):
            trie = TrieNode()
            logging.info(f"Building token trie for column: {column}")
            
            self.columns_to_unique_values[column] = set(self.data[column].unique())
            unique_values = self.data[column].astype(str).unique()

            for value in unique_values:
                tokens = self.tokenizer.encode(" " + value + ",", add_special_tokens=False)
                trie.insert(tokens)
            
            self.token_tries.append(trie)
            logging.info(f"Token trie for column '{column}' built with {len(unique_values)} unique values.")
        logging.info("* All token tries have been built successfully.")

    def prepare_data_for_teachers(self) -> None:
        """
        Prepares the input pandas DataFrame for training by tokenizing and splitting it into
        disjoint partitions for each teacher. This version first generates a unified dataset
        containing all sentences, then randomly splits it into the specified number of teachers,
        and adds each split to the DatasetDict.
        """
        logging.info("------------------------------------------------------")
        logging.info("* Start preparing data for teachers")
        # Step 1: Shuffle the data to ensure randomness
        data_shuffled = self.data.sample(frac=1).reset_index(drop=True)
        logging.info("Data shuffled successfully.")

        # Step 2: Convert the shuffled pandas DataFrame to a Hugging Face Dataset
        dataset = Dataset.from_pandas(data_shuffled)
        logging.info("Converted DataFrame to Hugging Face Dataset.")


        logging.info("Mapping tuples into sentences.")

        # Step 2a: Define a function to convert each row into a sentence
        def tuple_into_sentence(sample):
            sentence = ", ".join([f"{col} is {str(sample[col]).strip()}" for col in self.columns]) + ","
            return {"sentence": sentence}

        # Step 2b: Apply the mapping function to the entire dataset
        dataset = dataset.map(tuple_into_sentence)
        dataset = dataset.remove_columns(self.columns)
        logging.info("Tuples converted to sentences.")

        # Step 2c: Tokenize the entire dataset
        logging.info("Tokenizing the dataset.")
        dataset = dataset.map(
            lambda batch: self.tokenizer(
                batch['sentence'],
                padding="max_length",
                max_length=self.max_length,
                truncation=True  # Ensure that sentences longer than max_length are truncated
            ),
            batched=True,
            num_proc=4,
            remove_columns=["sentence"]  # Remove the raw sentence after tokenization
        )
        logging.info("Tokenization completed.")

        # Step 3: Shuffle the tokenized dataset before splitting to ensure randomness across teachers
        dataset = dataset.shuffle()
        logging.info("Dataset shuffled before splitting into teacher partitions.")

        # Step 4: Initialize the DatasetDict to store each teacher's dataset
        self.teacher_dataset_dict = DatasetDict()

        # Step 5: Split the dataset into 'num_teachers' disjoint subsets
        logging.info(f"Splitting dataset into {self.num_teachers} teacher partitions.")
        for i in range(self.num_teachers):
            # Use the `shard` method to split the dataset into disjoint subsets
            teacher_dataset = dataset.shard(num_shards=self.num_teachers, index=i, contiguous=True)
            self.teacher_dataset_dict[f"teacher_{i}"] = teacher_dataset
            logging.info(f"Teacher {i} dataset created with {len(teacher_dataset)} samples.")

        logging.info("* Data preparation for teachers completed.")
    
    def train_teacher_models_in_parallel(self, **train_kwargs):
        """
        Train teacher models in parallel across multiple GPUs.

        Args:
            **train_kwargs: Additional keyword arguments for TrainingArguments.
        """
        logging.info("------------------------------------------------------")
        logging.info(f"Training {self.num_teachers} teacher models in parallel across GPUs")

        # Determine the number of available GPUs
        num_gpus = torch.cuda.device_count()
        if num_gpus == 0:
            logging.error("No GPUs available for training. Exiting training process.")
            return

        logging.info(f"Number of GPUs available: {num_gpus}")

        # Assign models to GPUs
        models_per_gpu = math.ceil(self.num_teachers / num_gpus)
        gpu_model_mapping = defaultdict(list)

        for model_id in range(self.num_teachers):
            gpu_id = model_id % num_gpus
            gpu_model_mapping[gpu_id].append(model_id)

        for gpu_id, models in gpu_model_mapping.items():
            logging.info(f"Assigning models {models} to GPU{gpu_id}")

        # Launch training processes
        processes = []
        for gpu_id, models in gpu_model_mapping.items():
            p = mp.Process(
                target=gpu_train_worker,
                args=(
                    gpu_id,
                    models,
                    self.llm,
                    self.tokenizer,
                    self.config,
                    self.teacher_dataset_dict,
                    self.teacher_save_path,
                    self.teacher_epochs,
                ),
                kwargs=train_kwargs
            )
            p.start()
            processes.append(p)
            logging.info(f"Launched training process for GPU{gpu_id} with models {models}")

        # Wait for all processes to finish
        for p in processes:
            p.join()
            logging.info("A training process has completed.")

        logging.info("All teacher models have been trained in parallel.")

    def get_value_token_list_length(self):
        value_token_list_length = []
        for var in self.columns:
            values = self.data[var].astype(str).str.strip().apply(lambda x: ' ' + x + ',').tolist()
            tokenized_values = self.tokenizer(values, add_special_tokens=False)["input_ids"]
            max_len = max(len(l) for l in tokenized_values)
            value_token_list_length.append(max_len)
        logging.info("Value token list length:")
        for i, var in enumerate(self.columns):
            logging.info(f"{var}: {value_token_list_length[i]}")
        return value_token_list_length

    def distribute_models_across_gpus(self) -> Dict[int, List[int]]:
        """
        Distributes teacher models evenly across available GPUs.
        
        Returns:
            Dict[int, List[int]]: Mapping from GPU ID to list of model indices assigned to it.
        """
        num_gpus = torch.cuda.device_count()
        if num_gpus == 0:
            raise ValueError("No GPUs available. At least one GPU is required.")
        
        logging.info(f"Distributing {self.num_teachers} teacher models across {num_gpus} GPUs.")
        
        models_per_gpu = math.ceil(self.num_teachers / num_gpus)
        gpu_model_mapping = {}  # Dict mapping GPU id to list of model indices
        
        for gpu_id in range(num_gpus):
            start_idx = gpu_id * models_per_gpu
            end_idx = min(start_idx + models_per_gpu, self.num_teachers)
            if start_idx >= end_idx:
                break  # No more models to assign
            gpu_model_mapping[gpu_id] = list(range(start_idx, end_idx))
            logging.info(f"GPU{gpu_id} assigned models {start_idx} to {end_idx - 1}")
        
        self.gpu_model_mapping = gpu_model_mapping
        return gpu_model_mapping

    def load_models_on_gpus(self):
        """
        Starts worker processes on each GPU and loads teacher models.
        """
        if not hasattr(self, 'gpu_model_mapping'):
            self.distribute_models_across_gpus()

        self.gpu_workers = {}  # Dict mapping GPU id to worker process and queues

        for gpu_id, model_indices in self.gpu_model_mapping.items():
            device = torch.device(f'cuda:{gpu_id}')
            model_paths = [
                os.path.join(self.teacher_save_path, f"teacher_id{idx}.pt")
                for idx in model_indices
            ]
            # Create queues for communication
            task_queue = mp.Queue()
            result_queue = mp.Queue()
            # Start the worker process
            p = mp.Process(target=gpu_worker, args=(
                gpu_id,
                model_paths,
                self.llm,
                self.tokenizer.pad_token_id,
                task_queue,
                result_queue
            ))
            p.start()
            self.gpu_workers[gpu_id] = {'process': p, 'task_queue': task_queue, 'result_queue': result_queue}
            logging.info(f"Started worker on GPU{gpu_id} with models {model_indices}")

    def sample_from_teachers(
        self, 
        target_epsilon=6.8,
        target_delta=1e-5,
        noise_multiplier=60,
        temperature=1.0, 
        sensitivity=math.sqrt(2),
        useThreshold=True,
        threshold_multiplier=2,
        trie_enforced=True,
        data_dependent=True,
        mapping_method="linear",
        min_noise_multiplier=80,
        max_noise_multiplier=130,
        kamino=False,
        max_vote=False,
    ):
        """
        Generates synthetic data by sampling from teacher models.

        Args:
            target_epsilon (float): Target privacy budget epsilon.
            noise_multiplier (float): Standard deviation for Gaussian noise.
            temperature (float): Sampling temperature.
            sensitivity (float): Sensitivity parameter.
            useThreshold (bool): Whether to apply thresholding on counts.
            threshold_multiplier (float): Multiplier for the threshold.
            trie_enforced (bool): Whether to enforce trie constraints.
            data_dependent (bool): Whether to use data-dependent privacy accounting.
            min_noise_multiplier (float): Minimum noise multiplier for data-dependent sampling.
            max_noise_multiplier (float): Maximum noise multiplier for data-dependent sampling.
            kamino (bool): Enables additional sampling behavior related to Kamino.
            max_vote (bool): If True, selects the token with the highest probability instead of sampling.
        """

        self.init_sqlite_db()
        if data_dependent:
            accountant = RDPAccountant()
            current_epsilon = accountant.get_epsilon(delta=target_delta)
            logging.info(f"Current epsilon: {current_epsilon}")
            global_range = defaultdict(lambda: {"min": None, "max": None})
        else:
            max_k_rdp, corresponding_epsilon, _ = find_max_queries_opacus(
                target_epsilon=target_epsilon,
                delta=target_delta,
                sensitivity=sensitivity,
                base_noise_multiplier=noise_multiplier,
                sample_rate=1
            )
            logging.info(f"Using RDP method, with σ={noise_multiplier} and ε={target_epsilon},")
            logging.info(f"the maximum number of queries k ≈ {max_k_rdp}")
            logging.info(f"Achieved epsilon ≈ {corresponding_epsilon:.4f} for delta = {target_delta}")
            n_queries = max_k_rdp
            
        # Initialize list to collect generated rows
        generated_rows = []
        if not data_dependent and useThreshold:
            threshold = threshold_multiplier * noise_multiplier
            logging.info(f"Using threshold {threshold} for sampling")

        # Get comma token id
        comma_token_id = self.tokenizer.encode(',', add_special_tokens=False)[0]

        # Load models and start worker processes
        self.load_models_on_gpus()

        # Initialize the progress bar
        if data_dependent:
            pbar = tqdm(total=target_epsilon, desc="Generating Samples", unit="epsilon")
        else:
            pbar = tqdm(total=n_queries, desc="Generating Samples", unit="query")
        sample_count = 0
        try:
            total_queries = 0
            while True:
                if kamino:
                    column_values = {}
                prompt = f"{self.columns[0]} is"
                input_ids = self.tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=False)
                current_node = self.token_tries[0]  # Initialize trie node for the first column

                # Initialize a list to keep track of all generated tokens for this sample
                all_generated_tokens = input_ids.clone().squeeze().tolist()

                for idx_col, column in enumerate(self.columns):
                    value_tokens = []
                    if idx_col > 0:
                        # Append ', {column} is' to input_ids
                        next_column_prompt = f" {column} is"
                        next_column_prompt_ids = self.tokenizer.encode(next_column_prompt, add_special_tokens=False)
                        input_ids = torch.cat([input_ids, torch.tensor(next_column_prompt_ids).unsqueeze(0)], dim=-1)
                        all_generated_tokens.extend(next_column_prompt_ids)

                        # Reset trie node for the new column
                        if not kamino or column not in self.columns_to_dcs:
                            current_node = self.token_tries[idx_col]
                        else:
                            valid_values = self.columns_to_unique_values[column].copy()
                            invalid_values = set()
                            max_value = max(valid_values)
                            min_value = min(valid_values)
                            dcs = self.columns_to_dcs[column]

                            for dc, last_operation, related_columns in dcs:
                                relevant_column_values = {rel_col: column_values[rel_col] for rel_col in related_columns}
                                if last_operation == "IQ":
                                    valid_values = valid_values.intersection(
                                        self.IQ_operation(column, dc, relevant_column_values)
                                    )
                                    valid_values = {v for v in valid_values if v not in invalid_values and v >= min_value and v <= max_value}
                                elif last_operation == "EQ":
                                    invalid_values.update(
                                        self.EQ_operation(column, dc, relevant_column_values)
                                    )
                                    valid_values = {v for v in valid_values if v not in invalid_values and v >= min_value and v <= max_value}
                                elif last_operation == "GT":
                                    cur_min_value, cur_max_value = self.GT_operation(column, dc, relevant_column_values)
                                    min_value = max(min_value, cur_min_value)
                                    max_value = min(max_value, cur_max_value)
                                    valid_values = {v for v in valid_values if v not in invalid_values and v >= min_value and v <= max_value}
                                elif last_operation == "LT":
                                    cur_min_value, cur_max_value = self.LT_operation(column, dc, relevant_column_values)
                                    min_value = max(min_value, cur_min_value)
                                    max_value = min(max_value, cur_max_value)
                                    valid_values = {v for v in valid_values if v not in invalid_values and v >= min_value and v <= max_value}
                            
                            current_node = self.build_trie(valid_values)

                    # Generate tokens for the value
                    max_value_length = self.value_token_list_length[idx_col]

                    for i in range(max_value_length):
                        # Check if current trie node has only one possible value
                        if current_node.value == 1:
                            remaining_tokens = current_node.get_remaining_tokens()
                            input_ids = torch.cat([input_ids, torch.tensor([remaining_tokens], dtype=torch.long)], dim=-1)
                            all_generated_tokens.extend(remaining_tokens)
                            value_tokens.extend(remaining_tokens)
                            break

                        if len(current_node.children) == 1:
                            final_token = list(current_node.children.keys())[0]
                            input_ids = torch.cat([
                                input_ids,
                                torch.tensor([[final_token]], dtype=torch.long)
                            ], dim=-1)
                            all_generated_tokens.append(final_token)
                            value_tokens.append(final_token)
                            current_node = current_node.children[final_token]
                            continue

                        # Send tasks to workers
                        for gpu_id, worker in self.gpu_workers.items():
                            worker['task_queue'].put((input_ids.clone(), temperature))

                        # Collect sampled tokens from all GPUs
                        all_sampled_tokens = []
                        for gpu_id, worker in self.gpu_workers.items():
                            sampled = worker['result_queue'].get()
                            all_sampled_tokens.extend(sampled)

                        # Build histogram of sampled tokens
                        token_counts = {token: 0 for token in current_node.children.keys()}
                        for token in all_sampled_tokens:
                            if trie_enforced:
                                if token in current_node.children:
                                    token_counts[token] = token_counts.get(token, 0) + 1
                            else:
                                token_counts[token] = token_counts.get(token, 0) + 1

                        tokens = list(token_counts.keys())
                        counts = list(token_counts.values())

                        # Add Gaussian noise to counts
                        if data_dependent:
                            # Compute variance
                            if len(counts) > 1:
                                value_range = max(counts) - min(counts)
                            else:
                                value_range = 0
                            range_noise_multiplier = 500
                            rounded_range = value_range + np.random.normal(0,range_noise_multiplier)
                            rounded_range = max(0.0, min(float(self.num_teachers), rounded_range))
                            accountant.step(noise_multiplier=range_noise_multiplier / 2.0, sample_rate=1)
                            if global_range[column]["min"] is None:
                                global_range[column]["min"] = rounded_range
                            if global_range[column]["max"] is None:
                                global_range[column]["max"] = rounded_range
                            if global_range[column]["min"] is not None and global_range[column]["max"] is not None:
                                global_range[column] = {
                                    "min": min(global_range[column]["min"], rounded_range),
                                    "max": max(global_range[column]["max"], rounded_range)
                                }
                            if global_range[column]["min"] == global_range[column]["max"]:
                                noise_multiplier = (min_noise_multiplier + max_noise_multiplier) / 2
                            else:
                                if mapping_method == "linear":
                                    noise_multiplier = min_noise_multiplier + (
                                        (rounded_range - global_range[column]["min"])
                                        / (global_range[column]["max"] - global_range[column]["min"])
                                    ) * (max_noise_multiplier - min_noise_multiplier)
                            noise_multiplier = max(min_noise_multiplier, min(max_noise_multiplier, noise_multiplier))
                            threshold = threshold_multiplier * noise_multiplier


                        noisy_counts = {token: count + np.random.normal(0, noise_multiplier) for token, count in token_counts.items()}
                        if data_dependent:
                            accountant.step(noise_multiplier=noise_multiplier / sensitivity, sample_rate=1)
                        # Ensure no negative counts
                        noisy_counts = {token: max(count, 0) for token, count in noisy_counts.items()}
                        
                        # Apply the threshold: retain only tokens with noisy count >= threshold
                        if useThreshold:
                            filtered_counts = {token: count for token, count in noisy_counts.items() if count >= threshold}
                            token_counts = filtered_counts
                        else:
                            token_counts = noisy_counts

                        tokens = list(token_counts.keys())
                        counts = list(token_counts.values())

                        # Avoid division by zero
                        total_counts = sum(counts)
                        if total_counts == 0:
                            final_token = random.choice(list(current_node.children.keys()))
                        else:
                            # Convert counts to probabilities
                            probs = torch.tensor([count / total_counts for count in counts])
                            if max_vote:
                                max_prob_idx = torch.argmax(probs).item()
                                final_token = tokens[max_prob_idx]
                            else:
                                # Sample the final token based on the histogram
                                selected_idx = torch.multinomial(probs, num_samples=1).item()
                                final_token = tokens[selected_idx]
                        # Append the selected token
                        input_ids = torch.cat([input_ids, torch.tensor([[final_token]], dtype=torch.long)], dim=-1)
                        all_generated_tokens.append(final_token)
                        value_tokens.append(final_token)
                        total_queries += 1
                        if not data_dependent:
                            pbar.update(1)

                        # Update the trie node based on the selected token
                        if final_token in current_node.children:
                            current_node = current_node.children[final_token]
                        else:
                            logging.warning(f"Generated token {final_token} not found in trie for column '{column}'.")
                            break

                    # Decode the generated tokens for the current column's value
                    if value_tokens and kamino:
                        generated_value = self.tokenizer.decode(value_tokens, skip_special_tokens=True).strip()
                        column_values[column] = generated_value.split(',')[0]
                    
                # After generating all columns for this sample, decode the entire token sequence
                generated_text = self.tokenizer.decode(all_generated_tokens, skip_special_tokens=True).strip(',')
                # Parse the generated_text into columns (for logging or debugging purposes)
                parts = generated_text.split(', ')
                row = {}
                for part in parts:
                    if ' is ' in part:
                        col_name, value = part.split(' is ', 1)
                        if col_name in self.columns:
                            row[col_name] = value.strip()

                # Add the row to generated_rows
                if all(col in row for col in self.columns):
                    generated_rows.append(row)
                    sample_count += 1
                    if kamino:
                        columns = self.columns
                        values = []
                        for col in columns:
                            value = row.get(col, "")
                            if col in self.int_cols:
                                try:
                                    value = int(value)
                                except (ValueError, TypeError):
                                    value = None
                            elif col in self.float_cols:
                                try:
                                    value = float(value)
                                except (ValueError, TypeError):
                                    value = None
                            values.append(value)
                        
                        placeholders = ", ".join(["?"] * len(columns))
                        quoted_columns = ", ".join([f'"{col}"' for col in columns])
                        insert_query = f'INSERT INTO generated_data ({quoted_columns}) VALUES ({placeholders})'
                        
                        try:
                            self.cursor.execute(insert_query, values)
                            self.conn.commit()
                        except sqlite3.Error as e:
                            logging.error(f"SQLite error occurred while inserting row: {e}")
                if data_dependent and sample_count % 3 == 0:
                    previous_epsilon = current_epsilon
                    current_epsilon = accountant.get_epsilon(delta=target_delta)
                    logging.info(f"Current epsilon: {current_epsilon}")
                    pbar.update(current_epsilon - previous_epsilon)
                if not data_dependent and total_queries >= n_queries:
                    break
                if data_dependent and current_epsilon >= target_epsilon:
                    break
        finally:
            # Stop worker processes
            for gpu_id, worker in self.gpu_workers.items():
                worker['task_queue'].put('STOP')
                worker['process'].join()

        pbar.close()

        # Convert the list of rows to a DataFrame once
        df_gen = pd.DataFrame(generated_rows).dropna()

        # Post-processing: Remove flawed numerical values
        if hasattr(self, 'int_cols') and self.int_cols:
            for int_col in self.int_cols:
                if int_col in df_gen.columns:
                    df_gen[int_col] = pd.to_numeric(df_gen[int_col], errors='coerce').astype('Int64')
                    initial_len = len(df_gen)
                    df_gen = df_gen[df_gen[int_col].notnull()]
                    logging.info(f"Removed {initial_len - len(df_gen)} rows with invalid INTEGER values in column '{int_col}'.")

        if hasattr(self, 'float_cols') and self.float_cols:
            for float_col in self.float_cols:
                if float_col in df_gen.columns:
                    df_gen[float_col] = pd.to_numeric(df_gen[float_col], errors='coerce')
                    initial_len = len(df_gen)
                    df_gen = df_gen[df_gen[float_col].notnull()]
                    logging.info(f"Removed {initial_len - len(df_gen)} rows with invalid REAL values in column '{float_col}'.")

        self.data_student = df_gen

        # Save the generated data to CSV
        if not os.path.exists(self.df_save_path):
            os.makedirs(self.df_save_path, exist_ok=True)
        output_path = os.path.join(
            self.df_save_path, 
            f"df_teacher_query{total_queries}{f'_data_dependent_min{min_noise_multiplier}_max{max_noise_multiplier}_mapping{mapping_method}' if data_dependent else f'_noise_multiplier{noise_multiplier}'}{f'_max_vote{max_vote}_use{threshold_multiplier}Threshold{useThreshold}_trieEnforced{trie_enforced}_kamino{kamino}_targetEpsilon{target_epsilon}_targetDelta{target_delta}.csv'}"
        )
        try:
            df_gen.to_csv(output_path, index=False)
            logging.info(f"* Generated data saved to {output_path}")
            print(output_path)
        except Exception as e:
            logging.error(f"Failed to save generated data to {output_path}: {e}")

    def map_columns_to_dcs(self):
        self.columns_to_dcs = defaultdict(list)
        self.IQ_columns = set()
        for dc in self.dc_string:
            dc_parts = dc.split('&')
            last_operation = dc_parts[-1]
            preconditions = dc_parts[2:-1]

            last_op_type = last_operation.split('(')[0]
            last_op_columns = re.findall(r"t\d\.(\w+)", last_operation)
            if last_op_type == 'IQ':
                self.IQ_columns.add(last_op_columns[-1])
            related_columns = set()
            for pre_op in preconditions:
                related_columns.update(re.findall(r"t\d\.(\w+)", pre_op))

            related_columns -= set(last_op_columns)
            self.columns_to_dcs[last_op_columns[-1]].append([
                dc,
                last_op_type,
                list(related_columns)
            ])

        operation_order = {'IQ': 0, 'EQ': 1, 'LT': 2, 'GT': 3, 'LTE': 4, 'GTE': 5}
        for col in self.columns_to_dcs: 
            self.columns_to_dcs[col] = sorted(self.columns_to_dcs[col], key=lambda x: operation_order.get(x[1], float('inf')))
        
        logging.info(f"columns_to_dcs: {self.columns_to_dcs}")


    def IQ_operation(self, col: str, dc: str, column_values: Dict[str, Any]) -> Set[Any]:
        """
        Determines the valid values for a given column based on the IQ denial constraint.

        Args:
            col (str): The current column name for which to generate a valid value.
            dc (str): The denial constraint string ending with an IQ operation.
            column_values (Dict[str, Any]): A dictionary of relevant column values for the current row.

        Returns:
            Set[Any]: A set of valid values for the current column that satisfy the DC.
        """
        # Initialize the set of valid values
        valid_values = self.columns_to_unique_values[col]
        query, parameters = self.dc_to_query(dc, col, column_values)
        # Execute the query
        self.cursor.execute(query, parameters)
        rows = self.cursor.fetchall()


        if rows:
            valid_values = valid_values.intersection({row[0] for row in rows})
        
        query, parameters = self.dc_to_query(dc, col, column_values, reverse=True)
        self.cursor.execute(query, parameters)
        rows = self.cursor.fetchall()
        if rows:
            valid_values = valid_values.intersection({row[0] for row in rows})
        
        return valid_values
    
    def EQ_operation(self, col: str, dc: str, column_values: Dict[str, Any]) -> Set[Any]:
        """
        Determines the valid values for a given column based on the IQ denial constraint.

        Args:
            col (str): The current column name for which to generate a valid value.
            dc (str): The denial constraint string ending with an IQ operation.
            column_values (Dict[str, Any]): A dictionary of relevant column values for the current row.

        Returns:
            Set[Any]: A set of valid values for the current column that satisfy the DC.
        """
        # Initialize the set of valid values
        invalid_values = set()
        query, parameters = self.dc_to_query(dc, col, column_values)
        self.cursor.execute(query, parameters)
        rows = self.cursor.fetchall()

        if rows:
            invalid_values.update({row[0] for row in rows})

        query, parameters = self.dc_to_query(dc, col, column_values, reverse=True)
        self.cursor.execute(query, parameters)
        rows = self.cursor.fetchall()

        if rows:
            invalid_values.update({row[0] for row in rows})

        return invalid_values
    
    def GT_operation(self, col: str, dc: str, column_values: Dict[str, Any]) -> float:
        """
        Determines the valid values for a given column based on the IQ denial constraint.

        Args:
            col (str): The current column name for which to generate a valid value.
            dc (str): The denial constraint string ending with an IQ operation.
            column_values (Dict[str, Any]): A dictionary of relevant column values for the current row.
        """
        # Initialize the set of valid values
        min_value = min(self.columns_to_unique_values[col])
        max_value = max(self.columns_to_unique_values[col])
        query, parameters = self.dc_to_query(dc, col, column_values)
        # Execute the query
        self.cursor.execute(query, parameters)
        rows = self.cursor.fetchall()

        if rows:
            min_value = max(row[0] for row in rows)

        query, parameters = self.dc_to_query(dc, col, column_values, reverse=True)
        # Execute the query
        self.cursor.execute(query, parameters)
        rows = self.cursor.fetchall()

        if rows:
            max_value = min(row[0] for row in rows)

        return min_value, max_value
    
    def LT_operation(self, col: str, dc: str, column_values: Dict[str, Any]) -> float:
        # Initialize the set of valid values
        max_value = max(self.columns_to_unique_values[col])
        min_value = min(self.columns_to_unique_values[col])
        
        query, parameters = self.dc_to_query(dc, col, column_values)
        # Execute the query
        self.cursor.execute(query, parameters)
        rows = self.cursor.fetchall()

        if rows:
            max_value = min(row[0] for row in rows)
            # logging.info(f"Found {max_value} as the maximum value for column '{col}' based on DC.")
        
        query, parameters = self.dc_to_query(dc, col, column_values, reverse=True)
        # Execute the query
        self.cursor.execute(query, parameters)
        rows = self.cursor.fetchall()

        if rows:
            min_value = max(row[0] for row in rows)
        return min_value, max_value

    def dc_to_query(self, dc, col, column_values, reverse=False):
        # Example DC: "t1&t2&EQ(t1.Zip,t2.Zip)&IQ(t1.City,t2.City)"
        # Step 1: Parse the DC to separate preconditions and IQ condition
        dc_parts = dc.split('&')
        preconditions = dc_parts[2:-1]

        # Build the WHERE clause based on preconditions
        where_clauses = []
        parameters = []
        for pre_op in preconditions:
            # Example pre_op: "EQ(t1.Zip,t2.Zip)"
            match = re.match(r"(\w+)\((t1\.\w+),(t2\.\w+)\)", pre_op)
            operation, left, right = match.groups()
            left_col = left.split('.')[1]
            right_col = right.split('.')[1]

            if operation == 'EQ':
                where_clauses.append(f"{left_col} = ?")
                parameters.append(column_values[right_col])
            elif operation == 'LT':
                where_clauses.append(f"{left_col} < ?" if not reverse else f"{left_col} > ?")
                parameters.append(column_values[right_col])
            elif operation == 'GT':
                where_clauses.append(f"{left_col} > ?" if not reverse else f"{left_col} < ?")
                parameters.append(column_values[right_col])
            elif operation == 'LTE':
                where_clauses.append(f"{left_col} <= ?" if not reverse else f"{left_col} >= ?")
                parameters.append(column_values[right_col])
            elif operation == 'GTE':
                where_clauses.append(f"{left_col} >= ?" if not reverse else f"{left_col} <= ?")
                parameters.append(column_values[right_col])
            elif operation == 'IQ':
                where_clauses.append(f"{left_col} != ?")
                parameters.append(column_values[right_col])

        where_statement = " AND ".join(where_clauses)
        query = f"SELECT {col} FROM generated_data WHERE {where_statement}"
    
        logging.debug(f"Executing query: {query} with parameters {parameters}")
        return query, parameters

    def build_trie(self, valid_values):

        trie = TrieNode()
        for value in valid_values:
            tokens = self.tokenizer.encode(" " + str(value) + ',', add_special_tokens=False)
            trie.insert(tokens)
        return trie