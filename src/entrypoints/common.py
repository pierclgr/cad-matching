"""Logging and device of the local and Modal runs."""

import logging

import torch

LOG_FORMAT: str = "%(asctime)s %(name)s %(message)s"


def setup_run() -> torch.device:
    """Turns on INFO logging; returns the GPU if there is one, else the CPU."""
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
