import torch.nn as nn


class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=1):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction_ratio, in_channels),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out   = self.fc(self.avg_pool(x).view(x.size(0), -1))
        max_out   = self.fc(self.max_pool(x).view(x.size(0), -1))
        attention = self.sigmoid(avg_out + max_out).view(x.size(0), x.size(1), 1, 1)
        return x * attention.expand_as(x)


class TwoChannelMergeModel(nn.Module):
    def __init__(self, in_channels=2, out_channels=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)
