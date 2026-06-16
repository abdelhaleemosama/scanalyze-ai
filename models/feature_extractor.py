"""3D CNN feature extractor with explicit, verified initialization."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
import logging

from .pretrained import (
    PretrainedArtifactManifest,
    load_verified_pretrained,
    random_initialization_report,
)
from .hierarchical_aggregation import HierarchicalPatchAggregator

logger = logging.getLogger(__name__)


class BasicBlock3D(nn.Module):
    """Basic 3D residual block."""
    expansion = 1
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.conv1 = nn.Conv3d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.downsample = downsample
        self.stride = stride
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        out = self.relu(out)
        
        return out


class Bottleneck3D(nn.Module):
    """Bottleneck 3D residual block."""
    expansion = 4
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(
            out_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.conv3 = nn.Conv3d(
            out_channels, out_channels * self.expansion,
            kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm3d(out_channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        out = self.relu(out)
        
        return out


class ResNet3D(nn.Module):
    """3D ResNet backbone."""
    
    def __init__(
        self,
        block,
        layers: list,
        in_channels: int = 1,
        num_classes: int = 1000,
        zero_init_residual: bool = False,
    ):
        super().__init__()
        self.in_channels = 64
        
        self.conv1 = nn.Conv3d(
            in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        self.retain_feature_maps = False
        self.last_feature_map = None
        
        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck3D):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock3D):
                    nn.init.constant_(m.bn2.weight, 0)
    
    def _make_layer(
        self,
        block,
        out_channels: int,
        blocks: int,
        stride: int = 1,
    ) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv3d(
                    self.in_channels, out_channels * block.expansion,
                    kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm3d(out_channels * block.expansion),
            )
        
        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion
        
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))
        
        return nn.Sequential(*layers)
    
    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features without classification head."""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        self.last_feature_map = x if self.retain_feature_maps else None
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        
        return x
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_features(x)
        x = self.fc(x)
        return x


def _initialize_backbone(
    model: ResNet3D,
    architecture: str,
    initialization_mode: str,
    pretrained_manifest: Optional[PretrainedArtifactManifest],
) -> Dict:
    if initialization_mode == "verified_pretrained":
        if pretrained_manifest is None:
            raise ValueError("verified_pretrained requires a PretrainedArtifactManifest")
        return load_verified_pretrained(model, pretrained_manifest, architecture)
    if initialization_mode == "random_init_for_ablation":
        if pretrained_manifest is not None:
            raise ValueError("random_init_for_ablation cannot use a pretrained manifest")
        return random_initialization_report(architecture)
    raise ValueError(f"Unsupported initialization_mode: {initialization_mode}")


def resnet50_3d(
    initialization_mode: str = "random_init_for_ablation",
    pretrained_manifest: Optional[PretrainedArtifactManifest] = None,
    **kwargs,
) -> Tuple[ResNet3D, Dict]:
    """ResNet-50 3D model."""
    model = ResNet3D(Bottleneck3D, [3, 4, 6, 3], **kwargs)
    report = _initialize_backbone(
        model, "resnet50", initialization_mode, pretrained_manifest
    )
    return model, report


def resnet34_3d(
    initialization_mode: str = "random_init_for_ablation",
    pretrained_manifest: Optional[PretrainedArtifactManifest] = None,
    **kwargs,
) -> Tuple[ResNet3D, Dict]:
    """ResNet-34 3D model."""
    model = ResNet3D(BasicBlock3D, [3, 4, 6, 3], **kwargs)
    report = _initialize_backbone(
        model, "resnet34", initialization_mode, pretrained_manifest
    )
    return model, report


def resnet18_3d(
    initialization_mode: str = "random_init_for_ablation",
    pretrained_manifest: Optional[PretrainedArtifactManifest] = None,
    **kwargs,
) -> Tuple[ResNet3D, Dict]:
    """ResNet-18 3D model."""
    model = ResNet3D(BasicBlock3D, [2, 2, 2, 2], **kwargs)
    report = _initialize_backbone(
        model, "resnet18", initialization_mode, pretrained_manifest
    )
    return model, report


class DualPathCNN(nn.Module):
    """
    Dual-path 3D CNN for processing lung and mediastinum windows.
    """
    
    def __init__(
        self,
        backbone: str = "resnet50",
        initialization_mode: str = "verified_pretrained",
        pretrained_manifest: Optional[PretrainedArtifactManifest] = None,
        output_dim: int = 2048,
    ):
        super().__init__()
        
        # Create two parallel backbones
        if backbone == "resnet50":
            self.lung_path, lung_report = resnet50_3d(
                initialization_mode=initialization_mode,
                pretrained_manifest=pretrained_manifest,
                in_channels=1,
            )
            self.med_path, med_report = resnet50_3d(
                initialization_mode=initialization_mode,
                pretrained_manifest=pretrained_manifest,
                in_channels=1,
            )
            backbone_dim = 2048
        elif backbone == "resnet34":
            self.lung_path, lung_report = resnet34_3d(
                initialization_mode=initialization_mode,
                pretrained_manifest=pretrained_manifest,
                in_channels=1,
            )
            self.med_path, med_report = resnet34_3d(
                initialization_mode=initialization_mode,
                pretrained_manifest=pretrained_manifest,
                in_channels=1,
            )
            backbone_dim = 512
        elif backbone == "resnet18":
            self.lung_path, lung_report = resnet18_3d(
                initialization_mode=initialization_mode,
                pretrained_manifest=pretrained_manifest,
                in_channels=1,
            )
            self.med_path, med_report = resnet18_3d(
                initialization_mode=initialization_mode,
                pretrained_manifest=pretrained_manifest,
                in_channels=1,
            )
            backbone_dim = 512
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        
        # Remove classification heads
        self.lung_path.fc = nn.Identity()
        self.med_path.fc = nn.Identity()
        
        self.backbone_dim = backbone_dim
        self.output_dim = output_dim
        self.initialization_report = {
            "initialization_mode": initialization_mode,
            "backbone": backbone,
            "lung_path": lung_report,
            "mediastinum_path": med_report,
        }
        
        # Optional projection
        if output_dim != backbone_dim * 2:
            self.projection = nn.Linear(backbone_dim * 2, output_dim)
        else:
            self.projection = None
        
        logger.info(f"DualPathCNN: backbone={backbone}, output_dim={output_dim}")
    
    def forward(
        self,
        lung_window: torch.Tensor,
        mediastinum_window: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            lung_window: (B, 1, D, H, W) lung-windowed volume
            mediastinum_window: (B, 1, D, H, W) mediastinum-windowed volume
            
        Returns:
            Combined features (B, output_dim)
        """
        # Ensure channel dimension
        if lung_window.dim() == 4:
            lung_window = lung_window.unsqueeze(1)
        if mediastinum_window.dim() == 4:
            mediastinum_window = mediastinum_window.unsqueeze(1)
        
        # Extract features from both paths
        lung_features = self.lung_path.forward_features(lung_window)
        med_features = self.med_path.forward_features(mediastinum_window)
        
        # Concatenate
        combined = torch.cat([lung_features, med_features], dim=1)
        
        # Optional projection
        if self.projection is not None:
            combined = self.projection(combined)
        
        return combined


class FeatureExtractor(nn.Module):
    """
    Complete feature extractor: Dual-path CNN + Radiomics MLP + Late Fusion.
    """
    
    def __init__(
        self,
        backbone: str = "resnet50",
        initialization_mode: str = "verified_pretrained",
        pretrained_manifest: Optional[PretrainedArtifactManifest] = None,
        cnn_output_dim: int = 4096,
        radiomics_input_dim: int = 1500,
        radiomics_hidden_dim: int = 512,
        radiomics_output_dim: int = 256,
        fused_dim: int = 512,
        dropout: float = 0.3,
        patch_processing_group_size: int = 8,
        radiomics_feature_buckets: int = 8192,
        radiomics_anatomy_buckets: int = 512,
        radiomics_ablation_mode: str = "image_plus_radiomics",
    ):
        super().__init__()
        
        # CNN for image features
        self.cnn = DualPathCNN(
            backbone=backbone,
            initialization_mode=initialization_mode,
            pretrained_manifest=pretrained_manifest,
            output_dim=cnn_output_dim,
        )
        if radiomics_ablation_mode not in {
            "image_plus_radiomics",
            "image_only",
            "radiomics_only",
        }:
            raise ValueError(f"Unsupported radiomics_ablation_mode: {radiomics_ablation_mode}")
        self.radiomics_ablation_mode = radiomics_ablation_mode
        
        # MLP for radiomics features
        from .radiomics_mlp import NamedRadiomicsEncoder, RadiomicsMLP
        self.radiomics_mlp = RadiomicsMLP(
            input_dim=radiomics_input_dim,
            hidden_dims=[radiomics_hidden_dim],
            output_dim=radiomics_output_dim,
            dropout=dropout,
            batch_norm=True,
            input_norm=True,  # Critical for extreme radiomics values
        )
        self.named_radiomics_encoder = NamedRadiomicsEncoder(
            output_dim=radiomics_output_dim,
            feature_buckets=radiomics_feature_buckets,
            anatomy_buckets=radiomics_anatomy_buckets,
            dropout=dropout,
        )
        self.radiomics_gate = nn.Sequential(
            nn.Linear(cnn_output_dim + radiomics_output_dim, 1),
            nn.Sigmoid(),
        )
        
        # Late fusion
        self.fusion = nn.Sequential(
            nn.Linear(cnn_output_dim + radiomics_output_dim, fused_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        
        self.output_dim = fused_dim
        self.patch_processing_group_size = max(1, int(patch_processing_group_size))
        self.enable_multiseries = True
        attention_hidden_dim = max(64, fused_dim // 2)
        self.series_attention = nn.Sequential(
            nn.Linear(fused_dim, attention_hidden_dim),
            nn.Tanh(),
            nn.Linear(attention_hidden_dim, 1),
        )
        self.last_series_attention = None
        self.last_patch_attention = None
        self.last_patch_feature_maps = None
        self.patch_study_aggregator = HierarchicalPatchAggregator(fused_dim)

        logger.info(f"FeatureExtractor: fused_dim={fused_dim}")

    def _forward_single_series(
        self,
        lung_window: torch.Tensor,
        mediastinum_window: torch.Tensor,
        radiomics: Optional[torch.Tensor] = None,
        named_radiomics: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Extract fused features for one CT series per sample."""
        cnn_features = self.cnn(lung_window, mediastinum_window)
        if self.radiomics_ablation_mode == "radiomics_only":
            cnn_features = torch.zeros_like(cnn_features)

        if torch.isnan(cnn_features).any() or torch.isinf(cnn_features).any():
            logger.error(f"Invalid CNN features! NaN: {torch.isnan(cnn_features).any()}, Inf: {torch.isinf(cnn_features).any()}")
            cnn_features = torch.nan_to_num(cnn_features, nan=0.0, posinf=1e6, neginf=-1e6)

        availability_fraction = None
        if named_radiomics is not None:
            radiomics_features, availability_fraction, _ = self.named_radiomics_encoder(
                named_radiomics["feature_ids"],
                named_radiomics["anatomy_ids"],
                named_radiomics["values"],
                named_radiomics["availability"],
                named_radiomics["quality"],
                named_radiomics["mask"],
            )
        elif radiomics is not None:
            radiomics_features = self.radiomics_mlp(radiomics)
        else:
            radiomics_features = cnn_features.new_zeros(
                (cnn_features.shape[0], self.named_radiomics_encoder.output_dim)
            )
            availability_fraction = cnn_features.new_zeros((cnn_features.shape[0],))

        if torch.isnan(radiomics_features).any() or torch.isinf(radiomics_features).any():
            logger.error(f"Invalid radiomics features! NaN: {torch.isnan(radiomics_features).any()}, Inf: {torch.isinf(radiomics_features).any()}")
            radiomics_features = torch.nan_to_num(radiomics_features, nan=0.0, posinf=1e6, neginf=-1e6)
        if self.radiomics_ablation_mode == "image_only":
            radiomics_features = torch.zeros_like(radiomics_features)
            availability_fraction = radiomics_features.new_zeros(
                (radiomics_features.shape[0],)
            )

        if availability_fraction is not None:
            gate = self.radiomics_gate(
                torch.cat([cnn_features, radiomics_features], dim=1)
            )
            gate = gate * availability_fraction.gt(0).float().unsqueeze(-1)
            radiomics_features = radiomics_features * gate
        combined = torch.cat([cnn_features, radiomics_features], dim=1)
        fused = self.fusion(combined)

        if torch.isnan(fused).any() or torch.isinf(fused).any():
            logger.error(f"Invalid fused features! NaN: {torch.isnan(fused).any()}, Inf: {torch.isinf(fused).any()}")
            fused = torch.nan_to_num(fused, nan=0.0, posinf=1e6, neginf=-1e6)

        return fused

    def forward(
        self,
        lung_window: torch.Tensor,
        mediastinum_window: torch.Tensor,
        radiomics: Optional[torch.Tensor] = None,
        series_mask: Optional[torch.Tensor] = None,
        patch_series_index: Optional[torch.Tensor] = None,
        patch_mask: Optional[torch.Tensor] = None,
        radiomics_feature_ids: Optional[torch.Tensor] = None,
        radiomics_anatomy_ids: Optional[torch.Tensor] = None,
        radiomics_values: Optional[torch.Tensor] = None,
        radiomics_availability: Optional[torch.Tensor] = None,
        radiomics_quality: Optional[torch.Tensor] = None,
        radiomics_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Supports legacy single-series tensors and patient-level multi-series tensors.
        """
        self.last_series_attention = None
        self.last_patch_attention = None
        self.last_patch_feature_maps = None
        named_fields = (
            radiomics_feature_ids,
            radiomics_anatomy_ids,
            radiomics_values,
            radiomics_availability,
            radiomics_quality,
            radiomics_mask,
        )
        if any(value is not None for value in named_fields) and not all(
            value is not None for value in named_fields
        ):
            raise ValueError("Named radiomics inputs must be provided as a complete set")

        if patch_series_index is not None:
            if patch_mask is None or series_mask is None:
                raise ValueError(
                    "Patch inputs require patch_mask and series_mask"
                )
            batch_size, patch_count = patch_series_index.shape
            valid = patch_mask.reshape(-1).bool()
            flat_lung = lung_window.reshape(
                batch_size * patch_count, *lung_window.shape[2:]
            )[valid]
            flat_mediastinum = mediastinum_window.reshape(
                batch_size * patch_count, *mediastinum_window.shape[2:]
            )[valid]
            flat_radiomics = (
                radiomics.reshape(batch_size * patch_count, radiomics.shape[-1])[valid]
                if radiomics is not None
                else None
            )
            named_inputs = None
            if radiomics_feature_ids is not None:
                named_inputs = {
                    "feature_ids": radiomics_feature_ids.reshape(
                        batch_size * patch_count, radiomics_feature_ids.shape[-1]
                    )[valid],
                    "anatomy_ids": radiomics_anatomy_ids.reshape(
                        batch_size * patch_count, radiomics_anatomy_ids.shape[-1]
                    )[valid],
                    "values": radiomics_values.reshape(
                        batch_size * patch_count, radiomics_values.shape[-1]
                    )[valid],
                    "availability": radiomics_availability.reshape(
                        batch_size * patch_count, radiomics_availability.shape[-1]
                    )[valid],
                    "quality": radiomics_quality.reshape(
                        batch_size * patch_count, radiomics_quality.shape[-1]
                    )[valid],
                    "mask": radiomics_mask.reshape(
                        batch_size * patch_count, radiomics_mask.shape[-1]
                    )[valid],
                }
            encoded_groups = []
            retained_lung_maps = []
            retained_mediastinum_maps = []
            valid_patch_count = int(valid.sum().item())
            for start in range(0, valid_patch_count, self.patch_processing_group_size):
                end = start + self.patch_processing_group_size
                encoded_groups.append(self._forward_single_series(
                    flat_lung[start:end],
                    flat_mediastinum[start:end],
                    flat_radiomics[start:end] if flat_radiomics is not None else None,
                    {
                        key: value[start:end]
                        for key, value in named_inputs.items()
                    } if named_inputs is not None else None,
                ))
                if self.cnn.lung_path.retain_feature_maps:
                    retained_lung_maps.append(self.cnn.lung_path.last_feature_map)
                    retained_mediastinum_maps.append(self.cnn.med_path.last_feature_map)
            if not encoded_groups:
                raise ValueError("Every study batch must contain at least one valid patch")
            encoded = torch.cat(encoded_groups, dim=0)
            flat_features = encoded.new_zeros(
                (batch_size * patch_count, encoded.shape[-1])
            )
            flat_features[valid] = encoded
            patch_features = flat_features.reshape(batch_size, patch_count, -1)
            study_features, attention = self.patch_study_aggregator(
                patch_features,
                patch_series_index,
                patch_mask,
                series_mask,
            )
            self.last_patch_attention = attention["patch_attention"].detach()
            self.last_series_attention = attention["series_attention"].detach()
            if retained_lung_maps:
                self.last_patch_feature_maps = {
                    "lung": retained_lung_maps,
                    "mediastinum": retained_mediastinum_maps,
                }
            return study_features

        legacy_multiseries = radiomics is not None and radiomics.dim() == 3
        named_multiseries = (
            radiomics_feature_ids is not None and radiomics_feature_ids.dim() == 3
        )
        if legacy_multiseries or named_multiseries:
            batch_size, series_count = (
                radiomics.shape[:2]
                if legacy_multiseries
                else radiomics_feature_ids.shape[:2]
            )
            flat_named = (
                {
                    "feature_ids": radiomics_feature_ids.reshape(
                        batch_size * series_count, radiomics_feature_ids.shape[-1]
                    ),
                    "anatomy_ids": radiomics_anatomy_ids.reshape(
                        batch_size * series_count, radiomics_anatomy_ids.shape[-1]
                    ),
                    "values": radiomics_values.reshape(
                        batch_size * series_count, radiomics_values.shape[-1]
                    ),
                    "availability": radiomics_availability.reshape(
                        batch_size * series_count, radiomics_availability.shape[-1]
                    ),
                    "quality": radiomics_quality.reshape(
                        batch_size * series_count, radiomics_quality.shape[-1]
                    ),
                    "mask": radiomics_mask.reshape(
                        batch_size * series_count, radiomics_mask.shape[-1]
                    ),
                }
                if named_multiseries
                else None
            )
            if not self.enable_multiseries:
                first_lung = lung_window[:, 0]
                first_mediastinum = mediastinum_window[:, 0]
                if first_lung.dim() == 4:
                    first_lung = first_lung.unsqueeze(1)
                    first_mediastinum = first_mediastinum.unsqueeze(1)
                return self._forward_single_series(
                    first_lung,
                    first_mediastinum,
                    radiomics[:, 0] if legacy_multiseries else None,
                    {
                        key: value.reshape(
                            batch_size, series_count, value.shape[-1]
                        )[:, 0]
                        for key, value in flat_named.items()
                    } if flat_named is not None else None,
                )

            if lung_window.dim() == 6:
                flat_lung = lung_window.reshape(batch_size * series_count, *lung_window.shape[2:])
                flat_mediastinum = mediastinum_window.reshape(batch_size * series_count, *mediastinum_window.shape[2:])
            else:
                flat_lung = lung_window.reshape(batch_size * series_count, *lung_window.shape[2:]).unsqueeze(1)
                flat_mediastinum = mediastinum_window.reshape(batch_size * series_count, *mediastinum_window.shape[2:]).unsqueeze(1)
            flat_radiomics = (
                radiomics.reshape(batch_size * series_count, radiomics.shape[-1])
                if legacy_multiseries
                else None
            )

            series_features = self._forward_single_series(
                flat_lung,
                flat_mediastinum,
                flat_radiomics,
                flat_named,
            ).reshape(batch_size, series_count, -1)

            scores = self.series_attention(series_features).squeeze(-1)
            valid_mask = (
                series_mask.to(scores.device).bool()
                if series_mask is not None
                else torch.ones_like(scores, dtype=torch.bool)
            )
            empty_rows = ~valid_mask.any(dim=1)
            if empty_rows.any():
                valid_mask[empty_rows, 0] = True

            mask_value = torch.finfo(scores.dtype).min
            scores = scores.masked_fill(~valid_mask, mask_value)
            weights = torch.softmax(scores, dim=1)
            self.last_series_attention = weights.detach()
            return torch.sum(series_features * weights.unsqueeze(-1), dim=1)

        single_named = (
            {
                "feature_ids": radiomics_feature_ids,
                "anatomy_ids": radiomics_anatomy_ids,
                "values": radiomics_values,
                "availability": radiomics_availability,
                "quality": radiomics_quality,
                "mask": radiomics_mask,
            }
            if radiomics_feature_ids is not None
            else None
        )
        return self._forward_single_series(
            lung_window,
            mediastinum_window,
            radiomics,
            single_named,
        )

    def get_pretrained_initialization_report(self) -> Dict:
        return self.cnn.initialization_report

    def set_visualization_mode(self, enabled: bool) -> None:
        """Retain patch feature maps only when attribution is explicitly requested."""
        self.cnn.lung_path.retain_feature_maps = bool(enabled)
        self.cnn.med_path.retain_feature_maps = bool(enabled)
        if not enabled:
            self.last_patch_feature_maps = None

    def set_pretrained_initialization_report(self, report: Dict) -> None:
        if not isinstance(report, dict) or "initialization_mode" not in report:
            raise ValueError("Checkpoint lacks a valid pretrained initialization report")
        self.cnn.initialization_report = report

    def configure_backbone_trainability(
        self,
        freeze_pretrained_backbone: bool = True,
        unfreeze_layer4: bool = True,
        unfreeze_earlier_layers: bool = False,
    ) -> Dict[str, int]:
        """Apply the controlled backbone freeze/unfreeze policy."""
        for path in [self.cnn.lung_path, self.cnn.med_path]:
            for parameter in path.parameters():
                parameter.requires_grad = not freeze_pretrained_backbone
            if freeze_pretrained_backbone and unfreeze_layer4:
                for parameter in path.layer4.parameters():
                    parameter.requires_grad = True
            if unfreeze_earlier_layers:
                for parameter in path.parameters():
                    parameter.requires_grad = True

        report = self.parameter_trainability_report()
        logger.info("Feature extractor parameter trainability: %s", report)
        return report

    def backbone_parameters(self):
        for path in [self.cnn.lung_path, self.cnn.med_path]:
            yield from path.parameters()

    def non_backbone_parameters(self):
        backbone_ids = {id(parameter) for parameter in self.backbone_parameters()}
        for parameter in self.parameters():
            if id(parameter) not in backbone_ids:
                yield parameter

    def parameter_trainability_report(self) -> Dict[str, int]:
        backbone = list(self.backbone_parameters())
        non_backbone = list(self.non_backbone_parameters())
        return {
            "backbone_trainable": sum(p.numel() for p in backbone if p.requires_grad),
            "backbone_frozen": sum(p.numel() for p in backbone if not p.requires_grad),
            "adapters_and_heads_trainable": sum(
                p.numel() for p in non_backbone if p.requires_grad
            ),
            "adapters_and_heads_frozen": sum(
                p.numel() for p in non_backbone if not p.requires_grad
            ),
        }

    def freeze_early_layers(self) -> None:
        """Compatibility wrapper for controlled layer4-only fine-tuning."""
        self.configure_backbone_trainability(
            freeze_pretrained_backbone=True,
            unfreeze_layer4=True,
            unfreeze_earlier_layers=False,
        )
    
    def unfreeze_all(self) -> None:
        """Unfreeze all parameters."""
        for param in self.parameters():
            param.requires_grad = True
        logger.info("Unfroze all parameters")
