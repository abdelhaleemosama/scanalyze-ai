"""Checkpoint management utilities."""

import torch
import json
from pathlib import Path
from typing import Dict, Optional, Any, List
import logging
from datetime import datetime
import shutil

logger = logging.getLogger(__name__)


class CheckpointManager:
    """
    Manages model checkpoints with versioning and metadata.
    """
    
    def __init__(
        self,
        checkpoint_dir: str,
        max_to_keep: int = 5,
        keep_best_only: bool = False,
    ):
        """
        Initialize checkpoint manager.
        
        Args:
            checkpoint_dir: Directory to save checkpoints
            max_to_keep: Maximum number of checkpoints to keep
            keep_best_only: Whether to only keep the best checkpoint
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.max_to_keep = max_to_keep
        self.keep_best_only = keep_best_only
        
        # Metadata file
        self.metadata_file = self.checkpoint_dir / 'checkpoint_metadata.json'
        self.metadata = self._load_metadata()
    
    def _load_metadata(self) -> Dict[str, Any]:
        """Load checkpoint metadata."""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        return {
            'checkpoints': [],
            'best_checkpoint': None,
            'best_metric': None,
        }
    
    def _save_metadata(self):
        """Save checkpoint metadata."""
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2)
    
    def save(
        self,
        state_dict: Dict[str, Any],
        epoch: int,
        step: int,
        metric: float,
        is_best: bool = False,
        tag: Optional[str] = None,
    ) -> str:
        """
        Save a checkpoint.
        
        Args:
            state_dict: State dictionary to save
            epoch: Current epoch
            step: Current global step
            metric: Metric value
            is_best: Whether this is the best model so far
            tag: Optional tag for the checkpoint
            
        Returns:
            Path to saved checkpoint
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        if tag:
            filename = f'checkpoint_{tag}.pth'
        else:
            filename = f'checkpoint_epoch{epoch}_step{step}_{timestamp}.pth'
        
        filepath = self.checkpoint_dir / filename
        
        # Add metadata to state dict
        state_dict['checkpoint_metadata'] = {
            'epoch': epoch,
            'step': step,
            'metric': metric,
            'timestamp': timestamp,
            'is_best': is_best,
        }
        
        torch.save(state_dict, filepath)
        logger.info(f"Saved checkpoint: {filepath}")
        
        # Update metadata
        checkpoint_info = {
            'filename': filename,
            'epoch': epoch,
            'step': step,
            'metric': metric,
            'timestamp': timestamp,
        }
        
        self.metadata['checkpoints'].append(checkpoint_info)
        
        # Update best checkpoint
        if is_best:
            # Remove old best
            if self.metadata['best_checkpoint']:
                old_best = self.checkpoint_dir / self.metadata['best_checkpoint']
                if old_best.exists() and old_best.name != filename:
                    # Copy to best.pth
                    pass
            
            self.metadata['best_checkpoint'] = filename
            self.metadata['best_metric'] = metric
            
            # Also save as best.pth
            best_path = self.checkpoint_dir / 'best.pth'
            shutil.copy(filepath, best_path)
            logger.info(f"Updated best checkpoint: {best_path}")
        
        # Cleanup old checkpoints
        self._cleanup()
        
        self._save_metadata()
        
        return str(filepath)
    
    def _cleanup(self):
        """Remove old checkpoints based on keep policy."""
        checkpoints = self.metadata['checkpoints']
        
        if self.keep_best_only:
            # Keep only best and latest
            to_remove = checkpoints[:-1]
            best_file = self.metadata.get('best_checkpoint')
            to_remove = [c for c in to_remove if c['filename'] != best_file]
        else:
            # Keep max_to_keep most recent
            if len(checkpoints) > self.max_to_keep:
                to_remove = checkpoints[:-self.max_to_keep]
                best_file = self.metadata.get('best_checkpoint')
                to_remove = [c for c in to_remove if c['filename'] != best_file]
            else:
                to_remove = []
        
        for checkpoint in to_remove:
            filepath = self.checkpoint_dir / checkpoint['filename']
            if filepath.exists():
                filepath.unlink()
                logger.info(f"Removed old checkpoint: {filepath}")
            self.metadata['checkpoints'].remove(checkpoint)
    
    def load_best(self, map_location: str = 'cpu') -> Optional[Dict[str, Any]]:
        """Load the best checkpoint."""
        best_path = self.checkpoint_dir / 'best.pth'
        
        if best_path.exists():
            return torch.load(best_path, map_location=map_location, weights_only=False)
        
        if self.metadata['best_checkpoint']:
            filepath = self.checkpoint_dir / self.metadata['best_checkpoint']
            if filepath.exists():
                return torch.load(filepath, map_location=map_location, weights_only=False)
        
        return None
    
    def load_latest(self, map_location: str = 'cpu') -> Optional[Dict[str, Any]]:
        """Load the most recent checkpoint."""
        if not self.metadata['checkpoints']:
            return None
        
        latest = self.metadata['checkpoints'][-1]
        filepath = self.checkpoint_dir / latest['filename']
        
        if filepath.exists():
            return torch.load(filepath, map_location=map_location, weights_only=False)
        
        return None
    
    def load(self, filename: str, map_location: str = 'cpu') -> Dict[str, Any]:
        """Load a specific checkpoint."""
        filepath = self.checkpoint_dir / filename
        return torch.load(filepath, map_location=map_location, weights_only=False)
    
    def list_checkpoints(self) -> List[Dict[str, Any]]:
        """List all available checkpoints."""
        return self.metadata['checkpoints']
    
    def get_best_metric(self) -> Optional[float]:
        """Get the best metric value."""
        return self.metadata.get('best_metric')


def _expand_linear(old_weight, old_bias, new_size, dim):
    """Expand a Linear layer's weight/bias along `dim`, zero-initializing new slots."""
    old_size = old_weight.shape[dim]
    if new_size <= old_size:
        return old_weight, old_bias
    pad_size = new_size - old_size
    if dim == 0:
        # Output dimension (rows)
        weight = torch.cat([old_weight, torch.zeros(pad_size, old_weight.shape[1])], dim=0)
        bias = torch.cat([old_bias, torch.zeros(pad_size)]) if old_bias is not None else None
    else:
        # Input dimension (columns)
        weight = torch.cat([old_weight, torch.zeros(old_weight.shape[0], pad_size)], dim=1)
        bias = old_bias
    return weight, bias


def expand_checkpoint_heads(
    checkpoint: Dict[str, Any],
    old_num_findings: int,
    old_num_diagnoses: int,
    new_num_findings: int,
    new_num_diagnoses: int,
) -> Dict[str, Any]:
    """
    Expand finding/diagnosis output heads in a checkpoint state dict.

    Old weights are preserved at their original indices.  New slots are
    zero-initialized so the model starts uncertain about them.

    Handles both the standard Tier1Trainer layout (separate state dicts)
    and the optimized trainer layout (single model_state_dict).
    """
    if new_num_findings == old_num_findings and new_num_diagnoses == old_num_diagnoses:
        return checkpoint

    logger.info(
        f"Expanding checkpoint heads: findings {old_num_findings}→{new_num_findings}, "
        f"diagnoses {old_num_diagnoses}→{new_num_diagnoses}"
    )

    def _expand_state_dict(sd, prefix, old_f, new_f, old_d, new_d):
        expanded = dict(sd)
        for key in list(expanded.keys()):
            full_key = f"{prefix}{key}" if prefix else key
            # FindingClassifier: last Linear output = num_findings
            if "finding_classifier" in full_key or "finding_queries" in full_key:
                if key.endswith(".weight") and expanded[key].shape[0] == old_f:
                    expanded[key], _ = _expand_linear(expanded[key], None, new_f, dim=0)
                elif key.endswith(".bias") and expanded[key].shape[0] == old_f:
                    expanded[key] = torch.cat([expanded[key], torch.zeros(new_f - old_f)])
                elif "finding_queries" in key and expanded[key].shape[0] == old_f:
                    pad = torch.zeros(new_f - old_f, expanded[key].shape[1])
                    torch.nn.init.xavier_uniform_(pad)
                    expanded[key] = torch.cat([expanded[key], pad], dim=0)
            # DiagnosisReasoner: first Linear input = num_findings, last Linear output = num_diagnoses
            if "diagnosis_reasoner" in full_key or "diagnosis" in full_key:
                if key.endswith(".weight") and expanded[key].shape[1] == old_f:
                    expanded[key], _ = _expand_linear(expanded[key], None, new_f, dim=1)
                if key.endswith(".weight") and expanded[key].shape[0] == old_d:
                    expanded[key], _ = _expand_linear(expanded[key], None, new_d, dim=0)
                elif key.endswith(".bias") and expanded[key].shape[0] == old_d:
                    expanded[key] = torch.cat([expanded[key], torch.zeros(new_d - old_d)])
                # finding_proj in DiagnosisReasonerWithFeatures
                if "finding_proj" in key and key.endswith(".weight") and expanded[key].shape[1] == old_f:
                    expanded[key], _ = _expand_linear(expanded[key], None, new_f, dim=1)
                # finding_embeddings
                if "finding_embeddings" in key and expanded[key].shape[0] == old_f:
                    pad = torch.zeros(new_f - old_f, expanded[key].shape[1])
                    torch.nn.init.xavier_uniform_(pad)
                    expanded[key] = torch.cat([expanded[key], pad], dim=0)
        return expanded

    # Standard Tier1Trainer: separate *_state_dict keys
    for sd_key in ["finding_classifier_state_dict", "diagnosis_reasoner_state_dict"]:
        if sd_key in checkpoint:
            checkpoint[sd_key] = _expand_state_dict(
                checkpoint[sd_key], sd_key,
                old_num_findings, new_num_findings,
                old_num_diagnoses, new_num_diagnoses,
            )

    # Optimized trainer: single model_state_dict with dotted keys
    if "model_state_dict" in checkpoint:
        checkpoint["model_state_dict"] = _expand_state_dict(
            checkpoint["model_state_dict"], "",
            old_num_findings, new_num_findings,
            old_num_diagnoses, new_num_diagnoses,
        )

    return checkpoint


def load_partial_checkpoint(
    checkpoint_path: str,
    models: Dict[str, torch.nn.Module],
    strict: bool = False,
    map_location: str = 'cpu',
) -> Dict[str, Any]:
    """
    Load checkpoint into multiple models with flexible key matching.
    
    Args:
        checkpoint_path: Path to checkpoint
        models: Dictionary mapping model names to model instances
        strict: Whether to require all keys to match
        map_location: Device to load to
        
    Returns:
        Checkpoint metadata
    """
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    
    for name, model in models.items():
        key = f'{name}_state_dict'
        
        if key in checkpoint:
            try:
                model.load_state_dict(checkpoint[key], strict=strict)
                logger.info(f"Loaded {name} from checkpoint")
            except Exception as e:
                logger.warning(f"Could not load {name}: {e}")
        else:
            logger.warning(f"No state dict found for {name}")
    
    return checkpoint.get('checkpoint_metadata', {})
