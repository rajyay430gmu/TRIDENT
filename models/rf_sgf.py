import torch
import torch.nn as nn
import torch.nn.functional as F

class SubBandGatedFusionRF(nn.Module):
    def __init__(self, in_channels=3, feat_dim=128, overlap_ratio=0.2, num_bands=3):
        super().__init__()
        self.in_channels = in_channels
        self.feat_dim = feat_dim
        self.overlap_ratio = overlap_ratio
        self.num_bands = num_bands

        # Tiny CNN for feature extraction per band
        self.band_encoder = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, feat_dim)
        )

        # Gating mechanism
        self.gate = nn.Sequential(
            nn.Linear(feat_dim * num_bands, num_bands),
            nn.Softmax(dim=1)
        )

        # Classifier head
        self.fc = nn.Linear(feat_dim, 1)

        # Buffer to store gate weights for diagnostics
        self.register_buffer('mean_gate_weights', torch.zeros(num_bands))
        self.register_buffer('gate_count', torch.zeros(1))

    def _split_subbands(self, x):
        """Splits the input spectrogram into overlapping sub-bands along the frequency axis."""
        _, _, h, w = x.shape
        band_height = h // self.num_bands
        overlap = int(band_height * self.overlap_ratio)

        bands = []
        for i in range(self.num_bands):
            start = i * band_height - (i > 0) * overlap
            end = start + band_height + (i < self.num_bands - 1) * overlap
            start = max(0, start)
            end = min(h, end)
            band = x[:, :, start:end, :]

            # Resize bands to a consistent height for the CNN
            if band.shape[2] != band_height:
                 band = F.interpolate(band, size=(band_height, w), mode='bilinear', align_corners=False)
            bands.append(band)
        return bands

    def forward(self, x):
        sub_bands = self._split_subbands(x)

        band_features = [self.band_encoder(band) for band in sub_bands]

        # Concatenate features for the gating mechanism
        combined_features_for_gate = torch.cat(band_features, dim=1)
        gate_weights = self.gate(combined_features_for_gate)

        # Store gate weights for logging if in evaluation mode
        if not self.training:
            with torch.no_grad():
                self.mean_gate_weights += gate_weights.mean(dim=0)
                self.gate_count += 1

        # Apply gate to band features
        gated_features = torch.stack(band_features, dim=2) * gate_weights.unsqueeze(1)

        # Sum the gated features to get the fused representation
        fused_features = gated_features.sum(dim=2)

        # Classifier
        logits = self.fc(fused_features)

        return logits