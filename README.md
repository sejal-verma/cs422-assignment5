# CS422 Assignment 5 – Collective Communication Algorithms

## Overview

This project implements and benchmarks five distributed collective communication algorithms using PyTorch's Gloo backend and non-blocking point-to-point communication.

### AllGather
- Ring
- Recursive Doubling
- Swing

### Broadcast
- Binary Tree
- Binomial Tree

## Environment Setup

Create a Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Testing Gloo

Verify distributed communication with two processes:

```bash
torchrun --standalone --nproc_per_node=2 test_gloo.py
```

Test with eight processes:

```bash
torchrun --standalone --nproc_per_node=8 test_gloo.py
```

If necessary, set the Gloo network interface to the local loopback interface.

macOS:

```bash
export GLOO_SOCKET_IFNAME=lo0
```

Linux:

```bash
export GLOO_SOCKET_IFNAME=lo
```

## Development Workflow

The main branch contains the shared environment, distributed communication setup, and integrated implementations.

Each contributor should develop their assigned algorithm on a separate branch before merging their implementation into main.