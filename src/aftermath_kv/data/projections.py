"""
PyTorch Dataset classes for learned_qr projection training.

This module provides Dataset implementations and training utilities
for the LearnedQR learned_qr projection method.
"""

import torch
from torch.utils.data import Dataset


class LearnedQRProjectionDataset(Dataset):
    """
    Dataset for learned_qr projection training (single projection matrix).
    
    Used for training the Keys projection which is shared across all heads.
    
    Args:
        X: Input features [nsamples, num_heads * seq_len, head_dim]
        fp_inps: Full precision inputs [nsamples, seq_len, hidden_dim]
        output_hr: Pre-computed high-rank outputs [nsamples, seq_len, hidden_dim]
    """
    def __init__(self, X, fp_inps, output_hr):
        self.X = X
        self.fp_inps = fp_inps
        self.output_hr = output_hr
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return {
            'X': self.X[idx],
            'fp_inp': self.fp_inps[idx],
            'output_hr': self.output_hr[idx]
        }


class MultiHeadProjectionDataset(Dataset):
    """
    Dataset for multi-head joint learned_qr projection training.
    
    Used for training the Values projection which has a separate
    projection matrix for each attention head.
    
    Args:
        X: Input features [num_heads, nsamples, seq_len, head_dim]
        fp_inps: Full precision inputs [nsamples, seq_len, hidden_dim]
        output_hr: Pre-computed high-rank outputs [nsamples, seq_len, hidden_dim]
    """
    def __init__(self, X, fp_inps, output_hr):
        self.X = X
        self.fp_inps = fp_inps
        self.output_hr = output_hr
        self.num_heads = X.shape[0]
        
    def __len__(self):
        return self.X.shape[1]  # nsamples
    
    def __getitem__(self, idx):
        return {
            'X': self.X[:, idx, :, :],  # [num_heads, seq_len, head_dim]
            'fp_inp': self.fp_inps[idx],  # [seq_len, hidden_dim]
            'output_hr': self.output_hr[idx]  # [seq_len, hidden_dim]
        }


class EarlyStopping:
    """
    Early stopping utility following PyTorch conventions.
    
    Monitors a metric and stops training when no improvement is observed
    for a specified number of epochs (patience).
    
    Args:
        patience: Number of epochs with no improvement before stopping
        min_delta: Minimum change to qualify as an improvement
        mode: 'min' or 'max' - whether lower or higher metric is better
        verbose: If True, prints messages when counter increases
    
    Example:
        >>> early_stopping = EarlyStopping(patience=5, mode='min')
        >>> for epoch in range(100):
        ...     loss = train_epoch()
        ...     if early_stopping(loss):
        ...         print("Early stopping triggered")
        ...         break
    """
    def __init__(self, patience=5, min_delta=0.0, mode='min', verbose=True):
        if mode not in ['min', 'max']:
            raise ValueError("mode must be 'min' or 'max'")
        
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        self.monitor_op = torch.lt if mode == 'min' else torch.gt
        self.min_delta *= 1 if mode == 'min' else -1
        
    def __call__(self, metric):
        """
        Check if training should stop.
        
        Args:
            metric: Current metric value (e.g., loss)
            
        Returns:
            bool: True if training should stop
        """
        score = -metric if self.mode == 'min' else metric
        
        if self.best_score is None:
            self.best_score = score
            return False
        
        if score < self.best_score + self.min_delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print('Early stopping triggered')
                return True
        else:
            self.best_score = score
            self.counter = 0
            
        return False
    
    def state_dict(self):
        """Returns the state as a dict for checkpointing."""
        return {
            'counter': self.counter,
            'best_score': self.best_score,
            'early_stop': self.early_stop,
            'patience': self.patience,
            'min_delta': self.min_delta,
            'mode': self.mode
        }
    
    def load_state_dict(self, state_dict):
        """Loads state from a dict."""
        self.counter = state_dict['counter']
        self.best_score = state_dict['best_score']
        self.early_stop = state_dict['early_stop']
        self.patience = state_dict['patience']
        self.min_delta = state_dict['min_delta']
        self.mode = state_dict['mode']
