num_teachers=1
dataset_name=adult_100
teacher_epochs=1
student_epochs=50
min_noise_multiplier=10
max_noise_multiplier=20

TRAIN_ARGS="--teacher_epochs ${teacher_epochs} \
--dataset_name ${dataset_name} \
--num_teachers ${num_teachers}"

python train.py $TRAIN_ARGS

SAMPLE_ARGS="--teacher_epochs ${teacher_epochs} \
--dataset_name ${dataset_name} \
--num_teachers ${num_teachers} \
--min_noise_multiplier ${min_noise_multiplier} \
--max_noise_multiplier ${max_noise_multiplier}"

DISTILLED_TUPLES=$(python sample.py $SAMPLE_ARGS | tail -n 1)
echo "Generated distilled tuples path: $DISTILLED_TUPLES"

python -m torch.distributed.run --nproc_per_node=8 fine-tune.py \
--model_name distilgpt2 \
--dataset_name "$dataset_name" \
--file_name "$DISTILLED_TUPLES" \
--output_dir ignore \
--per_device_train_batch_size 16 \
--gradient_accumulation_steps 4 \
--log_level info \
--seed 42 \
--remove_unused_columns False \
--logging_steps 5 \
--lora_dim 4 \
--lora_alpha 32 \
--lora_dropout 0.0 \
--disable_tqdm True \
--save_strategy no \
--save_steps 50000 \
--dataloader_num_workers 2 \
--num_train_epochs ${student_epochs} \
--enable_sample \
--enable_train