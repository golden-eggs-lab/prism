import os
import logging
import pandas as pd
import torch
import numpy as np
from tqdm import tqdm
import datasets
import transformers
from dataclasses import dataclass, field, asdict
from peft import get_peft_model, LoraConfig
from metadata import _get_order, _get_original_data
import sys

os.environ["TOKENIZERS_PARALLELISM"] = "false"
logger = logging.getLogger(__name__)


@dataclass
class ModelArguments:
    model_name: str = field(default="distilgpt2", metadata={
        "help": "Model name in HuggingFace, e.g. 'distilgpt2'"
    })
    dataset_name: str = field(default="adult", metadata={
        "help": "Dataset name"
    })
    file_name: str = field(default="", metadata={
        "help": "File name"
    })
    enable_train: bool = field(default=False, metadata={
        "help": "Whether to enable training"
    })


@dataclass
class SampleArguments:
    enable_sample: bool = field(default=False, metadata={
        "help": "Whether to enable sample"
    })


@dataclass
class LoraArguments:
    enable_lora: bool = field(default=False, metadata={
        "help": "Whether to enable LoRA"
    })
    lora_dim: int = field(default=8, metadata={
        "help": "LoRA dimension"
    })
    lora_alpha: int = field(default=8, metadata={
        "help": "LoRA alpha"
    })
    lora_dropout: float = field(default=0.0, metadata={
        "help": "LoRA dropout"
    })

    def as_peft_config(self) -> LoraConfig:
        if not self.enable_lora:
            raise ValueError("LoRA is not enabled, cannot convert to LoRA config")
        params = asdict(self)
        params.pop("enable_lora")
        params["r"] = params.pop("lora_dim")
        return LoraConfig(**params)


@dataclass
class Arguments:
    train: transformers.TrainingArguments
    model: ModelArguments
    lora: LoraArguments
    sample: SampleArguments  # Added sample arguments


def main(args: Arguments):
    transformers.set_seed(args.train.seed)

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    log_level = args.train.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    # Log a small summary on each process:
    logger.warning(
        f"Process rank: {args.train.local_rank}, device: {args.train.device}, n_gpu: {args.train.n_gpu}, "
        f"distributed training: {bool(args.train.local_rank != -1)}, 16-bits training: {args.train.fp16}"
    )
    logger.info(f"Training/evaluation parameters {args.train}")

    # Load model
    model = transformers.AutoModelForCausalLM.from_pretrained(args.model.model_name)
    model = model.to(args.train.device)

    # Load tokenizer
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    paths = ["data", "student"]
    print(args.model.file_name)
    df_save_path, model_save_path = [
        os.path.join(os.path.dirname('/'.join(args.model.file_name.split("/")[:5])), path) for path in paths
    ]
    for path in [df_save_path, model_save_path]:
        os.makedirs(path, exist_ok=True)

    model_save_name = (
        f"{args.model.model_name}_{int(args.train.num_train_epochs)}" +
        f"{'_lora' if args.lora.enable_lora else ''}"
    )
    print(model_save_name)

    if args.lora.enable_lora:
        logger.info("Using LoRA")
        model = get_peft_model(model=model, peft_config=args.lora.as_peft_config())
    else:
        logger.info("Not using LoRA")

    # Tokenize data
    with args.train.main_process_first(desc="tokenizing dataset"):
        # Load and preprocess the CSV dataset
        original_len = len(pd.read_csv(_get_original_data(args.model.dataset_name)))
        df = pd.read_csv(args.model.file_name).dropna()
        print(args.model.file_name)
        logger.info(f"Loading dataset, length from {len(df)} to {len(df.dropna())}")
        df.columns = df.columns.str.split(' ').str[0]
        order = _get_order(args.model.dataset_name)
        df = df.reindex(columns=order)

        df_columns = df.columns.tolist()
        ds = datasets.Dataset.from_pandas(df)

        def get_sequence_length() -> (int, int):
            def tuple_into_sentence(sample):
                sentence = ", ".join([f"{col} is {str(sample[col]).strip()}" for col in df_columns]) + ', '
                return {"sentence": sentence}

            all_sentences = df.apply(tuple_into_sentence, axis=1).tolist()
            tokenized_sentences = [tokenizer(sentence['sentence'])['input_ids'] for sentence in all_sentences]
            max_length = max(len(tokens) for tokens in tokenized_sentences)
            min_length = min(len(tokens) for tokens in tokenized_sentences)
            logging.info(f"Max token length of tokenized sentences: {max_length}")
            logging.info(f"Min token length of tokenized sentences: {min_length}")
            return max_length, min_length

        max_length, min_length = get_sequence_length()

        def combine_data_ordered(sample):
            concat = ""
            for col in df_columns:
                concat += "%s is %s, " % (col, str(sample[col]).strip())
            return {"concat": concat}

        combined_ds = ds.map(combine_data_ordered)
        combined_ds = combined_ds.remove_columns(ds.column_names)

        def tokenizer_function(batch):
            result = tokenizer(batch["concat"], truncation=True, padding="max_length", max_length=max_length)
            return result

        dataset = combined_ds.map(
            tokenizer_function,
            batched=True,
            num_proc=1,
            desc="tokenizing dataset",
            remove_columns=combined_ds.column_names
        )

        # dataset = dataset.train_test_split(test_size=0.2, seed=args.train.seed)

    if args.train.local_rank == 0:
        logger.info(f"Total number of parameters of the model: {model.num_parameters(only_trainable=False)}")
        logger.info(f"Fine-tuned number of parameters of the model: {model.num_parameters(only_trainable=True)}")

    model = model.cuda()
    model.train()
    data_collator = transformers.DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    output_dir = os.path.join(model_save_path, "output")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    args.train.output_dir = output_dir

    trainer = transformers.Trainer(
        args=args.train,
        model=model,
        train_dataset=dataset,
        data_collator=data_collator
    )

    if args.model.enable_train:
        # trainer.train()
        try:
            trainer.train()
        finally:
            torch.save(model.state_dict(), os.path.join(model_save_path, model_save_name + ".pt"))

    if args.sample.enable_sample and args.train.local_rank in [-1, 0]:
        with args.train.main_process_first(desc="sampling dataset"):
            # model.load_state_dict(torch.load(os.path.join(model_save_path, model_save_name + ".pt")))
            start_attribute = order[0]
            sample_num = original_len + 10000
            k = 100
            temperature = 0.7
            generated_data = []
            progress_bar = tqdm(range(int(sample_num / k) + 1))
            for i in progress_bar:
                start = [start_attribute + " is" for _ in range(k)]
                start_token = tokenizer(start, padding="longest", return_tensors="pt")["input_ids"].to(args.train.device)

                gens = model.generate(
                    input_ids=start_token, 
                    min_length=max(min_length - 10, 0),
                    max_length=max_length,
                    do_sample=True,
                    temperature=temperature,
                    pad_token_id=50256
                )
                for g in gens:
                    generated_data.append(g)
            progress_bar.close()
            def truncate_after_last_attribute(decoded_string, order):
                last_attr = order[-1]
                marker = f"{last_attr} is"
                last_index = decoded_string.rfind(marker)
                if last_index == -1:
                    return decoded_string
                tail = decoded_string[last_index:].split(',', 1)[0]
                return decoded_string[:last_index] + tail
            
            generated_data = [tokenizer.decode(gen) for gen in generated_data]
            decoded_data = [truncate_after_last_attribute(d, order) for d in generated_data]
            decoded_data = [d.replace("<|endoftext|>", "") for d in decoded_data]
            decoded_data = [d.replace("<s> ", "") for d in decoded_data]
            decoded_data = [d.replace("</s>", "") for d in decoded_data]
            decoded_data = [d.strip() for d in decoded_data]
            decoded_data = [d.replace("\n", " ") for d in decoded_data]
            decoded_data = [d.replace("\r", "") for d in decoded_data]

            df_gen = pd.DataFrame(columns=df_columns)
            progress_bar = tqdm(decoded_data)
            for g in progress_bar:
                features = g.split(",")
                # Create a row dictionary with all columns set to None
                row = {col: None for col in df_columns}
                for f in features:
                    if f:
                        # Limit split to 1 split so that any extra " is " in the value won't break it
                        parts = f.strip().split(" is ", maxsplit=1)
                        if len(parts) == 2:
                            key, value = parts
                            if key in df_columns:
                                row[key] = value
                # Create a one-row dataframe by wrapping the row in a list.
                df_gen = pd.concat([df_gen, pd.DataFrame([row])], ignore_index=True)
            progress_bar.close()
            all_num_attrs = df.select_dtypes(include=np.number).columns.tolist()

            for num_attrs in all_num_attrs:
                df_gen = df_gen[pd.to_numeric(df_gen[num_attrs], errors='coerce').notnull()]

            df_gen = df_gen.dropna().iloc[:original_len]
            df_gen.to_csv(os.path.join(df_save_path, args.model.dataset_name + "_syn.csv"), index=False)

if __name__ == "__main__":
    arg_parser = transformers.HfArgumentParser(
        (transformers.TrainingArguments,
         ModelArguments,
         LoraArguments,
         SampleArguments)
    )
    train_args, model_args, lora_args, sample_args = arg_parser.parse_args_into_dataclasses()
    main(Arguments(train=train_args, model=model_args, lora=lora_args, sample=sample_args))
