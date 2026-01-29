"""Evaluation metrics for model performance."""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, multilabel_confusion_matrix,
    classification_report
)
import logging

logger = logging.getLogger(__name__)


def calculate_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
    task: str = 'multilabel',
    class_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Calculate comprehensive evaluation metrics.
    
    Args:
        predictions: Model predictions (probabilities for multilabel, logits for multiclass)
        labels: Ground truth labels
        threshold: Threshold for multilabel classification
        task: 'multilabel' or 'multiclass'
        class_names: Names of classes for detailed report
        
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    if task == 'multilabel':
        # Binary predictions
        binary_preds = (predictions > threshold).astype(int)
        
        # Per-class metrics
        metrics['precision_micro'] = precision_score(labels, binary_preds, average='micro', zero_division=0)
        metrics['recall_micro'] = recall_score(labels, binary_preds, average='micro', zero_division=0)
        metrics['f1_micro'] = f1_score(labels, binary_preds, average='micro', zero_division=0)
        
        metrics['precision_macro'] = precision_score(labels, binary_preds, average='macro', zero_division=0)
        metrics['recall_macro'] = recall_score(labels, binary_preds, average='macro', zero_division=0)
        metrics['f1_macro'] = f1_score(labels, binary_preds, average='macro', zero_division=0)
        
        metrics['precision_weighted'] = precision_score(labels, binary_preds, average='weighted', zero_division=0)
        metrics['recall_weighted'] = recall_score(labels, binary_preds, average='weighted', zero_division=0)
        metrics['f1_weighted'] = f1_score(labels, binary_preds, average='weighted', zero_division=0)
        
        # AUC metrics (need probabilities)
        try:
            # Filter out classes with no positive samples
            valid_classes = labels.sum(axis=0) > 0
            if valid_classes.any():
                metrics['auc_micro'] = roc_auc_score(
                    labels[:, valid_classes], 
                    predictions[:, valid_classes], 
                    average='micro'
                )
                metrics['auc_macro'] = roc_auc_score(
                    labels[:, valid_classes], 
                    predictions[:, valid_classes], 
                    average='macro'
                )
                metrics['ap_micro'] = average_precision_score(
                    labels[:, valid_classes], 
                    predictions[:, valid_classes], 
                    average='micro'
                )
        except Exception as e:
            logger.warning(f"Could not compute AUC: {e}")
        
        # Exact match ratio
        metrics['exact_match_ratio'] = (binary_preds == labels).all(axis=1).mean()
        
        # Hamming loss
        metrics['hamming_loss'] = (binary_preds != labels).mean()
        
    elif task == 'multiclass':
        # Get predicted classes
        pred_classes = predictions.argmax(axis=1)
        
        metrics['accuracy'] = accuracy_score(labels, pred_classes)
        metrics['precision_macro'] = precision_score(labels, pred_classes, average='macro', zero_division=0)
        metrics['recall_macro'] = recall_score(labels, pred_classes, average='macro', zero_division=0)
        metrics['f1_macro'] = f1_score(labels, pred_classes, average='macro', zero_division=0)
        
        metrics['precision_weighted'] = precision_score(labels, pred_classes, average='weighted', zero_division=0)
        metrics['recall_weighted'] = recall_score(labels, pred_classes, average='weighted', zero_division=0)
        metrics['f1_weighted'] = f1_score(labels, pred_classes, average='weighted', zero_division=0)
        
        # AUC (one-vs-rest)
        try:
            probs = torch.softmax(torch.tensor(predictions), dim=1).numpy()
            metrics['auc_macro'] = roc_auc_score(labels, probs, multi_class='ovr', average='macro')
        except Exception as e:
            logger.warning(f"Could not compute AUC: {e}")
    
    return metrics


def calculate_per_class_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    threshold: float = 0.5,
) -> Dict[str, Dict[str, float]]:
    """
    Calculate per-class metrics for detailed analysis.
    
    Args:
        predictions: Model predictions (probabilities)
        labels: Ground truth labels
        class_names: Names of classes
        threshold: Classification threshold
        
    Returns:
        Dictionary mapping class names to metrics
    """
    binary_preds = (predictions > threshold).astype(int)
    
    per_class = {}
    
    for i, name in enumerate(class_names):
        class_preds = binary_preds[:, i]
        class_labels = labels[:, i]
        
        per_class[name] = {
            'precision': precision_score(class_labels, class_preds, zero_division=0),
            'recall': recall_score(class_labels, class_preds, zero_division=0),
            'f1': f1_score(class_labels, class_preds, zero_division=0),
            'support': int(class_labels.sum()),
        }
        
        # AUC if possible
        if class_labels.sum() > 0 and class_labels.sum() < len(class_labels):
            try:
                per_class[name]['auc'] = roc_auc_score(class_labels, predictions[:, i])
                per_class[name]['ap'] = average_precision_score(class_labels, predictions[:, i])
            except:
                pass
    
    return per_class


def calculate_report_metrics(
    generated: List[str],
    reference: List[str],
) -> Dict[str, float]:
    """
    Calculate metrics for generated reports.
    
    Args:
        generated: Generated reports
        reference: Reference reports
        
    Returns:
        Dictionary of metrics (BLEU, ROUGE, etc.)
    """
    metrics = {}
    
    # Simple metrics that don't require external libraries
    # For full metrics, would use nlgeval, sacrebleu, rouge_score
    
    # Average length
    metrics['avg_generated_length'] = np.mean([len(r.split()) for r in generated])
    metrics['avg_reference_length'] = np.mean([len(r.split()) for r in reference])
    
    # Token overlap (simple metric)
    overlaps = []
    for gen, ref in zip(generated, reference):
        gen_tokens = set(gen.lower().split())
        ref_tokens = set(ref.lower().split())
        
        if len(ref_tokens) > 0:
            overlap = len(gen_tokens & ref_tokens) / len(ref_tokens)
            overlaps.append(overlap)
    
    metrics['token_overlap'] = np.mean(overlaps) if overlaps else 0.0
    
    # Try to import better metrics
    try:
        from rouge_score import rouge_scorer
        
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        
        rouge1_scores = []
        rouge2_scores = []
        rougeL_scores = []
        
        for gen, ref in zip(generated, reference):
            scores = scorer.score(ref, gen)
            rouge1_scores.append(scores['rouge1'].fmeasure)
            rouge2_scores.append(scores['rouge2'].fmeasure)
            rougeL_scores.append(scores['rougeL'].fmeasure)
        
        metrics['rouge1'] = np.mean(rouge1_scores)
        metrics['rouge2'] = np.mean(rouge2_scores)
        metrics['rougeL'] = np.mean(rougeL_scores)
        
    except ImportError:
        logger.warning("rouge_score not installed, skipping ROUGE metrics")
    
    try:
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        
        smoothing = SmoothingFunction().method1
        bleu_scores = []
        
        for gen, ref in zip(generated, reference):
            gen_tokens = gen.split()
            ref_tokens = [ref.split()]
            
            try:
                bleu = sentence_bleu(ref_tokens, gen_tokens, smoothing_function=smoothing)
                bleu_scores.append(bleu)
            except:
                bleu_scores.append(0.0)
        
        metrics['bleu'] = np.mean(bleu_scores)
        
    except ImportError:
        logger.warning("nltk not installed, skipping BLEU metrics")
    
    return metrics


def find_optimal_threshold(
    predictions: np.ndarray,
    labels: np.ndarray,
    metric: str = 'f1',
    thresholds: Optional[List[float]] = None,
) -> Tuple[float, Dict[str, float]]:
    """
    Find optimal classification threshold.
    
    Args:
        predictions: Model predictions (probabilities)
        labels: Ground truth labels
        metric: Metric to optimize ('f1', 'precision', 'recall')
        thresholds: Thresholds to try
        
    Returns:
        Optimal threshold and metrics at that threshold
    """
    if thresholds is None:
        thresholds = np.arange(0.1, 0.9, 0.05)
    
    best_threshold = 0.5
    best_score = 0.0
    best_metrics = {}
    
    for thresh in thresholds:
        metrics = calculate_metrics(predictions, labels, threshold=thresh)
        
        if metric == 'f1':
            score = metrics['f1_macro']
        elif metric == 'precision':
            score = metrics['precision_macro']
        elif metric == 'recall':
            score = metrics['recall_macro']
        else:
            score = metrics.get(metric, 0.0)
        
        if score > best_score:
            best_score = score
            best_threshold = thresh
            best_metrics = metrics
    
    return best_threshold, best_metrics
