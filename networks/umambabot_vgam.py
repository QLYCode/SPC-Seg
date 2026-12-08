"""UMambaBot + VGAM: 在解码器各阶段的输出特征上插入 VGAM, 其余结构与 umambabot_2d 完全一致."""
import torch
import torch.nn as nn

from networks.umambabot_2d import UMambaBot, UNetResDecoder
from networks.vgam import VGAM


class UNetResDecoderVGAM(UNetResDecoder):
    def __init__(self, encoder, num_classes, n_conv_per_stage, deep_supervision,
                 vgam_stages=(0, 1, 2), vgam_heads=4, nonlin_first=False):
        super().__init__(encoder, num_classes, n_conv_per_stage, deep_supervision, nonlin_first)
        self.vgam_stages = tuple(vgam_stages)
        # 第 s 个解码阶段的输出通道数 = encoder.output_channels[-(s+2)]
        self.vgam = nn.ModuleDict({
            str(s): VGAM(encoder.output_channels[-(s + 2)], num_classes, heads=vgam_heads)
            for s in self.vgam_stages
        })
        self.aux_logits = []

    def forward(self, skips, prior=None):
        lres_input = skips[-1]
        seg_outputs = []
        self.aux_logits = []
        for s in range(len(self.stages)):
            x = self.upsample_layers[s](lres_input)
            if s < (len(self.stages) - 1):
                x = torch.cat((x, skips[-(s + 2)]), 1)
            x = self.stages[s](x)
            if s in self.vgam_stages:
                x = self.vgam[str(s)](x, prior)
                self.aux_logits.append(self.vgam[str(s)].aux_logits)
            if self.deep_supervision:
                seg_outputs.append(self.seg_layers[s](x))
            elif s == (len(self.stages) - 1):
                seg_outputs.append(self.seg_layers[-1](x))
            lres_input = x
        seg_outputs = seg_outputs[::-1]
        return seg_outputs[0] if not self.deep_supervision else seg_outputs


class UMambaBotVGAM(UMambaBot):
    def __init__(self, *args, vgam_stages=(0, 1, 2), vgam_heads=4, **kwargs):
        super().__init__(*args, **kwargs)
        num_classes = kwargs['num_classes']
        n_dec = kwargs['n_conv_per_stage_decoder']
        self.decoder = UNetResDecoderVGAM(self.encoder, num_classes, n_dec, kwargs.get('deep_supervision', False),
                                          vgam_stages=vgam_stages, vgam_heads=vgam_heads)

    def forward(self, x, prior=None):
        skips = self.encoder(x)
        skips[-1] = self.mamba_layer(skips[-1])
        return self.decoder(skips, prior)

    @property
    def aux_logits(self):
        return self.decoder.aux_logits
