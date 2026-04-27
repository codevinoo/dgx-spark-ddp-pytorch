# PyTorch DDP on DGX Spark

Train a small Transformer with PyTorch DistributedDataParallel across one or more DGX Spark nodes.

This project uses `torchrun` and NCCL for distributed GPU training. Checkpoints are saved to each node's local disk, so no shared network mount is required.

## How It Works

Each GPU runs one Python process. PyTorch DDP synchronizes gradients across all processes during `loss.backward()`, then each process applies the same optimizer update locally.

```text
torchrun starts processes
        |
init_process_group(backend="nccl") connects them
        |
DistributedDataParallel wraps the model
        |
loss.backward() all-reduces gradients
        |
optimizer.step() updates each replica
```

NCCL handles tensor communication. Local storage handles checkpoints.

## Project Files

- `train.py`: training loop, DDP setup, tokenizer coordination, checkpoint saving.
- `config.py`: default training and path configuration.
- `model.py`: Transformer model definition.
- `dataset.py`: bilingual dataset and masking utilities.
- `requirements.txt`: Python dependencies.

## Setup

Run this on every DGX Spark node:

```bash
cd /home/vinravik/pytorch-ddp-dgx-spark

python3.9 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify PyTorch can see the GPUs:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

If `torchrun` does not resolve from the virtualenv, use:

```bash
python -m torch.distributed.run --help
```

## Single-Node Run

Use this when training on one DGX Spark node. Set `--nproc_per_node` to the number of GPUs you want to use.

```bash
cd /home/vinravik/pytorch-ddp-dgx-spark
source .venv/bin/activate

WANDB_MODE=offline torchrun --nproc_per_node=2 --nnodes=1 \
  --rdzv_id=dgx-spark-transformer \
  --rdzv_backend=c10d \
  --rdzv_endpoint=127.0.0.1:48123 \
  train.py \
  --batch_size 8 \
  --num_epochs 1 \
  --model_folder ./weights
```

## Two-Node Run

Choose the private IP address of node 0. Replace `MASTER_PRIVATE_IP` with that address in both commands.

Run this on node 0:

```bash
cd /home/vinravik/pytorch-ddp-dgx-spark
source .venv/bin/activate

WANDB_MODE=offline torchrun --nproc_per_node=2 --nnodes=2 --node_rank=0 \
  --rdzv_id=dgx-spark-transformer \
  --rdzv_backend=c10d \
  --rdzv_endpoint=MASTER_PRIVATE_IP:48123 \
  train.py \
  --batch_size 8 \
  --num_epochs 1 \
  --model_folder ./weights
```

Run this on node 1:

```bash
cd /home/vinravik/pytorch-ddp-dgx-spark
source .venv/bin/activate

WANDB_MODE=offline torchrun --nproc_per_node=2 --nnodes=2 --node_rank=1 \
  --rdzv_id=dgx-spark-transformer \
  --rdzv_backend=c10d \
  --rdzv_endpoint=MASTER_PRIVATE_IP:48123 \
  train.py \
  --batch_size 8 \
  --num_epochs 1 \
  --model_folder ./weights
```

Start node 0 first, then node 1. Node 0 waits until node 1 joins the rendezvous.

If each node has one visible GPU, use `--nproc_per_node=1` on both nodes.

## Checkpoints

Checkpoints are saved locally on each node:

```text
./weights/tmodel_00.pt
./weights/tmodel_01.pt
./weights/tmodel_02.pt
```

Only `local_rank == 0` writes the checkpoint on each node. The other local processes wait at a distributed barrier before the next epoch starts.

Because DDP keeps model replicas synchronized, each node-local checkpoint contains the same model weights.

To resume from the latest local checkpoint, use the default:

```bash
--preload latest
```

To start from scratch even when checkpoints exist:

```bash
--preload ""
```

## Tokenizers

Tokenizer files are stored locally:

```text
tokenizer_en.json
tokenizer_it.json
```

On each node, `local_rank == 0` creates or loads the tokenizers first. Other local ranks wait, then load the same local files. This avoids multiple processes writing the same tokenizer file at once.

## W&B Logging

Offline logging is enabled in the example commands with:

```bash
WANDB_MODE=offline
```

For online logging, run this on node 0:

```bash
wandb login
```

Then remove `WANDB_MODE=offline` from the launch commands. Only `global_rank == 0` logs metrics.

## Useful Checks

Confirm the command is using the virtualenv:

```bash
which python
which torchrun
```

Confirm the rendezvous endpoint is reachable from node 1:

```bash
nc -vz MASTER_PRIVATE_IP 48123
```

Confirm NCCL sees the expected topology by adding this before `torchrun`:

```bash
NCCL_DEBUG=INFO
```

Example:

```bash
NCCL_DEBUG=INFO WANDB_MODE=offline torchrun --nproc_per_node=2 --nnodes=2 --node_rank=0 \
  --rdzv_id=dgx-spark-transformer \
  --rdzv_backend=c10d \
  --rdzv_endpoint=MASTER_PRIVATE_IP:48123 \
  train.py --batch_size 8 --num_epochs 1 --model_folder ./weights
```
