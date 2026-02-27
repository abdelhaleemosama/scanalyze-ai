#!/usr/bin/env python3
"""
Main entry point for the CT Scan Analysis Pipeline.

Usage:
    # Full pipeline (preprocessing + Tier 1 + Tier 2)
    python run.py --mode full --data_dir /path/to/data
    
    # Preprocessing only
    python run.py --mode preprocess --data_dir /path/to/data
    
    # Tier 1 training (diagnosis-only)
    python run.py --mode tier1 --data_dir /path/to/preprocessed_data
    
    # Tier 2 training (with reports)
    python run.py --mode tier2 --data_dir /path/to/preprocessed_data --tier1_checkpoint /path/to/checkpoint.pth
    
    # Inference
    python run.py --mode inference --checkpoint /path/to/checkpoint.pth --input /path/to/dicom_dir
"""

import argparse
import sys
from pathlib import Path
import torch
import logging
import yaml
from datetime import datetime

# Setup path
sys.path.insert(0, str(Path(__file__).parent))

from config import get_tier1_config, get_tier2_config
from utils import setup_logger, get_logger
from utils.checkpoint import CheckpointManager


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='CT Scan Analysis Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # Mode selection
    parser.add_argument(
        '--mode',
        type=str,
        required=True,
        choices=['full', 'preprocess', 'tier1', 'tier2', 'inference', 'evaluate'],
        help='Pipeline mode to run'
    )
    
    # Data paths
    parser.add_argument('--data_dir', type=str, help='Input data directory')
    parser.add_argument('--output_dir', type=str, default='./output', help='Output directory')
    parser.add_argument('--preprocessed_dir', type=str, help='Preprocessed data directory')
    
    # Model paths
    parser.add_argument('--tier1_checkpoint', type=str, help='Tier 1 checkpoint for Tier 2 training')
    parser.add_argument('--checkpoint', type=str, help='Checkpoint for inference/evaluation')
    
    # Input for inference
    parser.add_argument('--input', type=str, help='Input DICOM directory for inference')
    
    # Config
    parser.add_argument('--config', type=str, help='Path to config YAML file')
    parser.add_argument('--platform', type=str, default='local', choices=['local', 'kaggle', 'aws'],
                        help='Platform configuration')
    
    # Training parameters (override config)
    parser.add_argument('--epochs', type=int, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, help='Batch size')
    parser.add_argument('--lr', type=float, help='Learning rate')
    
    # Hardware
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda/cpu)')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loader workers')
    parser.add_argument('--mixed_precision', action='store_true', help='Use mixed precision training')
    
    # Optimization flags
    parser.add_argument('--no-optimized', dest='optimized', action='store_false',
                        help='Use standard (non-optimized) trainer')
    parser.add_argument('--no-amp', action='store_true', help='Disable mixed precision')
    parser.add_argument('--accumulation', type=int, default=1, help='Gradient accumulation steps')
    
    # Misc
    parser.add_argument('--resume', type=str, help='Resume training from checkpoint')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--verbose', action='store_true', help='Verbose logging')
    
    return parser.parse_args()


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def run_preprocessing(args, config, logger):
    """Run data preprocessing."""
    from preprocessing import preprocess_dataset, Preprocessor
    
    logger.info("Starting preprocessing...")
    
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir) / 'preprocessed'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Preprocess dataset
    results = preprocess_dataset(
        data_dir=str(data_dir),
        output_dir=str(output_dir),
        dataset_type="tier1",
        target_shape=config.data.target_shape,
        num_workers=args.num_workers,
    )
    
    logger.info(f"Preprocessing complete. {results['success']}/{results['total']} cases successful.")
    logger.info(f"Output saved to: {output_dir}")
    
    return output_dir


def run_tier1_training(args, config, logger):
    """Run Tier 1 training (diagnosis-only)."""
    from data import Tier1Dataset, get_train_transforms, get_val_transforms
    from knowledge_graph import SoftLabelGenerator
    from knowledge_graph.data_registry import DataRegistry
    import torch.utils.data
    
    logger.info("Starting Tier 1 training...")
    
    # Setup device
    device = args.device if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    
    # Choose optimized or standard trainer
    use_optimized = getattr(args, 'optimized', True)
    if use_optimized:
        from training import create_optimized_tier1_trainer
        logger.info("Using OPTIMIZED trainer (AMP, EMA, Adaptive Curriculum)")
    else:
        from training import create_tier1_trainer
        logger.info("Using standard trainer")
    
    # Data directory
    data_dir = Path(args.preprocessed_dir or args.data_dir)
    
    # ---- Build DataRegistry: discover diagnoses from data, findings from KGs ----
    registry_cache = Path(config.cache_dir) / 'data_registry.json'
    if registry_cache.exists():
        logger.info(f"Loading cached DataRegistry from {registry_cache}")
        registry = DataRegistry.load(str(registry_cache))
    else:
        logger.info("Building DataRegistry from data + knowledge graphs...")
        registry = DataRegistry()
        registry.build_from_data(
            tier1_data_dir=str(data_dir),
            tier2_data_dir=config.tier2_data_dir,
            use_online_apis=False,
            kg_cache_path=str(Path(config.cache_dir) / 'kg_cache'),
        )
        # Save for reuse
        registry.save(str(registry_cache))
        logger.info(f"DataRegistry cached to {registry_cache}")
    
    logger.info(f"DataRegistry: {registry.num_findings} findings, {registry.num_diagnoses} diagnoses")
    
    # Populate config from registry
    config.data.num_findings = registry.num_findings
    config.data.num_diagnoses = registry.num_diagnoses
    
    # Create soft label generator using registry
    soft_label_gen = SoftLabelGenerator(registry=registry)
    
    # Create transforms
    train_transform = get_train_transforms(config)
    val_transform = get_val_transforms(config)
    
    # Create datasets with registry
    train_dataset = Tier1Dataset(
        data_dir=str(data_dir / 'train'),
        soft_label_generator=soft_label_gen,
        registry=registry,
        transform=train_transform,
    )
    
    val_dataset = Tier1Dataset(
        data_dir=str(data_dir / 'val'),
        soft_label_generator=soft_label_gen,
        registry=registry,
        transform=val_transform,
    )
    
    logger.info(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Create data loaders
    batch_size = args.batch_size or config.tier1.batch_size
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    
    # Create trainer (optimized or standard)
    if use_optimized:
        trainer = create_optimized_tier1_trainer(config, device=device)
    else:
        trainer = create_tier1_trainer(config, device=device)
    
    # Attach registry so it gets saved with checkpoints
    trainer.registry = registry
    
    # Resume if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
        logger.info(f"Resumed from: {args.resume}")
    
    # Train
    epochs = args.epochs or config.tier1.epochs
    
    # Use adaptive curriculum training if optimized
    if use_optimized and hasattr(trainer, 'fit_with_curriculum'):
        # Try to create separate tier1/tier2 loaders for curriculum
        try:
            tier1_loader = train_loader  # Diagnosis-only data
            tier2_loader = train_loader  # Full label data (same for now)
            history = trainer.fit_with_curriculum(
                tier1_loader=tier1_loader,
                tier2_loader=tier2_loader,
                val_loader=val_loader,
                loss_fn=None,
                epochs=epochs,
                patience=config.tier1.patience,
            )
        except Exception as e:
            logger.warning(f"Curriculum training failed, falling back to standard: {e}")
            history = trainer.fit(
                train_loader=train_loader,
                val_loader=val_loader,
                loss_fn=None,
                epochs=epochs,
                patience=config.tier1.patience,
            )
    else:
        history = trainer.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            loss_fn=None,
            epochs=epochs,
            patience=config.tier1.patience,
        )
    
    logger.info("Tier 1 training complete!")
    logger.info(f"Best validation loss: {trainer.best_val_loss:.4f}")
    
    # Save final model path
    return trainer.checkpoint_dir / 'best.pth'


def run_tier2_training(args, config, logger):
    """Run Tier 2 training (with full labels and reports)."""
    from training import Tier2Trainer, create_tier2_trainer
    from data import Tier2Dataset, get_train_transforms, get_val_transforms
    from knowledge_graph.data_registry import DataRegistry
    import torch.utils.data
    
    logger.info("Starting Tier 2 training...")
    
    # Setup device
    device = args.device if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    
    # Data directory
    data_dir = Path(args.preprocessed_dir or args.data_dir)
    
    # ---- Load or build DataRegistry ----
    registry_cache = Path(config.cache_dir) / 'data_registry.json'
    if registry_cache.exists():
        logger.info(f"Loading cached DataRegistry from {registry_cache}")
        registry = DataRegistry.load(str(registry_cache))
    else:
        logger.info("Building DataRegistry from data + knowledge graphs...")
        registry = DataRegistry()
        registry.build_from_data(
            tier1_data_dir=config.tier1_data_dir,
            tier2_data_dir=str(data_dir),
            use_online_apis=False,
            kg_cache_path=str(Path(config.cache_dir) / 'kg_cache'),
        )
        registry.save(str(registry_cache))
    
    logger.info(f"DataRegistry: {registry.num_findings} findings, {registry.num_diagnoses} diagnoses")
    
    # Populate config from registry
    config.data.num_findings = registry.num_findings
    config.data.num_diagnoses = registry.num_diagnoses
    
    # Create transforms
    train_transform = get_train_transforms(config)
    val_transform = get_val_transforms(config)
    
    # Create datasets with registry
    train_dataset = Tier2Dataset(
        data_dir=str(data_dir / 'train'),
        transform=train_transform,
        registry=registry,
    )
    
    val_dataset = Tier2Dataset(
        data_dir=str(data_dir / 'val'),
        transform=val_transform,
        registry=registry,
    )
    
    logger.info(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Create data loaders
    batch_size = args.batch_size or config.tier2.batch_size
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    
    # Create trainer with Tier 1 weights
    tier1_checkpoint = args.tier1_checkpoint
    if not tier1_checkpoint:
        # Try to find best Tier 1 checkpoint
        tier1_dir = Path(args.output_dir) / 'checkpoints' / 'tier1'
        if (tier1_dir / 'best.pth').exists():
            tier1_checkpoint = str(tier1_dir / 'best.pth')
    
    trainer = create_tier2_trainer(
        config,
        tier1_checkpoint=tier1_checkpoint,
        device=device,
    )
    
    # Attach registry so it gets saved with checkpoints
    trainer.registry = registry
    
    # Resume if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
        logger.info(f"Resumed from: {args.resume}")
    
    # Train
    epochs = args.epochs or config.tier2.epochs
    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=None,  # Uses internal loss
        epochs=epochs,
        patience=config.tier2.patience,
    )
    
    logger.info("Tier 2 training complete!")
    logger.info(f"Best validation loss: {trainer.best_val_loss:.4f}")
    
    return trainer.checkpoint_dir / 'best.pth'


def run_inference(args, config, logger):
    """Run inference on new data."""
    from inference import load_model_for_inference
    
    logger.info("Starting inference...")
    
    # Setup device
    device = args.device if torch.cuda.is_available() else 'cpu'
    
    # Load model
    checkpoint_path = args.checkpoint
    if not checkpoint_path:
        # Try to find best checkpoint
        tier2_dir = Path(args.output_dir) / 'checkpoints' / 'tier2'
        if (tier2_dir / 'best.pth').exists():
            checkpoint_path = str(tier2_dir / 'best.pth')
        else:
            tier1_dir = Path(args.output_dir) / 'checkpoints' / 'tier1'
            if (tier1_dir / 'best.pth').exists():
                checkpoint_path = str(tier1_dir / 'best.pth')
    
    if not checkpoint_path:
        raise ValueError("No checkpoint found. Please specify --checkpoint")
    
    predictor = load_model_for_inference(
        checkpoint_path=checkpoint_path,
        config=config,
        include_report_generator=True,
        device=device,
    )
    
    # Run inference
    input_path = args.input
    if not input_path:
        raise ValueError("Please specify --input for inference")
    
    results = predictor.predict_from_dicom(input_path)
    
    # Print results
    logger.info("=" * 50)
    logger.info("INFERENCE RESULTS")
    logger.info("=" * 50)
    
    logger.info(f"\nPredicted Diagnosis: {results['predicted_diagnosis']}")
    logger.info(f"Confidence: {results['diagnosis_confidence']:.2%}")
    
    logger.info(f"\nPredicted Findings:")
    for finding in results['predicted_findings']:
        logger.info(f"  - {finding}")
    
    if 'generated_report' in results:
        logger.info(f"\nGenerated Report:")
        logger.info(results['generated_report'])
    
    return results


def run_full_pipeline(args, config, logger):
    """Run the complete pipeline."""
    logger.info("Running full pipeline...")
    
    # 1. Preprocessing
    if args.data_dir:
        preprocessed_dir = run_preprocessing(args, config, logger)
        args.preprocessed_dir = str(preprocessed_dir)
    
    # 2. Tier 1 training
    tier1_checkpoint = run_tier1_training(args, config, logger)
    args.tier1_checkpoint = str(tier1_checkpoint)
    
    # 3. Tier 2 training
    tier2_checkpoint = run_tier2_training(args, config, logger)
    
    logger.info("=" * 50)
    logger.info("FULL PIPELINE COMPLETE")
    logger.info("=" * 50)
    logger.info(f"Tier 1 checkpoint: {tier1_checkpoint}")
    logger.info(f"Tier 2 checkpoint: {tier2_checkpoint}")
    
    return tier2_checkpoint


def main():
    """Main entry point."""
    args = parse_args()
    
    # Setup logging
    log_dir = Path(args.output_dir) / 'logs'
    logger = setup_logger(
        name='ct_analysis',
        log_dir=str(log_dir),
        level=logging.DEBUG if args.verbose else logging.INFO,
    )
    
    logger.info(f"CT Scan Analysis Pipeline - Mode: {args.mode}")
    logger.info(f"Arguments: {vars(args)}")
    
    # Set seed
    set_seed(args.seed)
    
    # Load config
    if args.config:
        # Load from YAML
        with open(args.config, 'r') as f:
            config_dict = yaml.safe_load(f)
        # Merge with default config
        config = get_tier1_config(args.platform)  # Start with base
    else:
        # Use default config
        if args.mode in ['tier1', 'full', 'preprocess']:
            config = get_tier1_config(args.platform)
        else:
            config = get_tier2_config(args.platform)
    
    # Override config with CLI args
    if args.output_dir:
        config.output_dir = args.output_dir
        config.checkpoint_dir = str(Path(args.output_dir) / 'checkpoints')
        config.log_dir = str(Path(args.output_dir) / 'logs')
    
    # Create output directories
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    try:
        if args.mode == 'preprocess':
            run_preprocessing(args, config, logger)
        
        elif args.mode == 'tier1':
            run_tier1_training(args, config, logger)
        
        elif args.mode == 'tier2':
            run_tier2_training(args, config, logger)
        
        elif args.mode == 'inference':
            run_inference(args, config, logger)
        
        elif args.mode == 'full':
            run_full_pipeline(args, config, logger)
        
        elif args.mode == 'evaluate':
            logger.error("Evaluate mode not yet implemented")
            sys.exit(1)
        
        else:
            logger.error(f"Unknown mode: {args.mode}")
            sys.exit(1)
        
        logger.info("Pipeline completed successfully!")
        
    except Exception as e:
        logger.exception(f"Pipeline failed with error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
