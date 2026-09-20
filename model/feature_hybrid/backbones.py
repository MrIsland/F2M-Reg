import torch
from torch import nn as nn
from torch.nn.init import xavier_uniform_, zeros_
from torchvision.models.resnet import BasicBlock, conv1x1, conv3x3, resnet18
from model.feature_hybrid.block import *
import torch.nn.functional as F
import numpy as np
from monai.networks.nets import UNet
from torchvision.models import resnet, resnet18, resnet34
from model.feature_hybrid.block import gather
from .kpfcn_config import *

class ConvBlock(nn.Module):

    def __init__(self, in_c, out_c, batchnorm=True, activation=True, k=3):
        super().__init__()
        if k == 3:
            self.conv = conv3x3(in_c, out_c)
        elif k == 1:
            self.conv = conv1x1(in_c, out_c)
        else:
            raise ValueError()
        if batchnorm:
            self.gn = nn.GroupNorm(32, out_c)
        else:
            self.bn = nn.Identity()
        if activation:
            self.relu = nn.ReLU()
        else:
            self.relu = nn.Identity()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                xavier_uniform_(m.weight)
                if m.bias is not None:
                    zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv(x)
        x = self.gn(x)
        x = self.relu(x)
        return x

class UpConv(nn.Module):

    def __init__(self, in_c, out_c, upsampling_method):
        super().__init__()
        if upsampling_method == 'conv_transpose':
            self.upsample = nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2)
        elif upsampling_method == 'bilinear':
            self.upsample = nn.Sequential(nn.Upsample(mode='bilinear', scale_factor=2, align_corners=True), nn.Conv2d(in_c, out_c, kernel_size=1, stride=1))

    def forward(self, x):
        return self.upsample(x)

class ResNetEncoder(nn.Module):

    def __init__(self, chan_in=3, chan_out=64, pretrained=True):
        super().__init__()
        resnet = resnet18(pretrained=pretrained)
        self.inconv = ConvBlock(chan_in, 64, k=3)
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer1
        self.outconv = ConvBlock(64, chan_out, k=1, activation=False)

    def forward(self, x):
        x = self.inconv(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.outconv(x)
        return x

class ResNetEncoder_modified(nn.Module):

    def __init__(self, chan_in=3, chan_out=64, pretrained=True):
        super().__init__()
        resnet1 = resnet18(pretrained=pretrained)
        resnet2 = resnet18(pretrained=pretrained)
        self.inconv = ConvBlock(chan_in, 64, k=3)
        self.layer1 = resnet1.layer1
        self.layer2 = resnet2.layer1
        self.outconv = ConvBlock(64, chan_out, k=1, activation=False)

    def forward(self, x):
        x = self.inconv(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.outconv(x)
        return x

class UNetEncoder(nn.Module):

    def __init__(self, chan_in=3, chan_out=64, pretrained=True):
        super().__init__()
        resnet1 = resnet18(pretrained=pretrained)
        chan_lifting = 64
        self.inconv = ConvBlock(chan_in, chan_lifting, k=3)
        self.layer1 = resnet1.layer1
        self.unet = UNet(spatial_dims=2, in_channels=chan_lifting, out_channels=chan_out, channels=(128, 256, 512), strides=(2, 2), num_res_units=3)

    def forward(self, x):
        x = self.inconv(x)
        x = self.layer1(x)
        x = self.unet(x)
        return x

class UpsampleBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super(UpsampleBlock, self).__init__()
        self.conv = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True), nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels), nn.PReLU())

    def forward(self, x):
        return self.conv(x)

class Res18Encoder(nn.Module):

    def __init__(self, chan_in=3, chan_out=64, pretrained=True):
        super().__init__()
        resnet1 = resnet18(pretrained=pretrained)
        chan_lifting = 64
        self.inconv = ConvBlock(chan_in, chan_lifting, k=3)
        self.layer1 = resnet1.layer1
        self.layer2 = resnet1.layer2
        self.layer3 = resnet1.layer3
        self.up1 = UpsampleBlock(256, 128)
        self.up2 = UpsampleBlock(128, 64)
        self.outconv = ConvBlock(64, chan_out, k=1, activation=False)

    def forward(self, x):
        x = self.inconv(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.up1(x)
        x = self.up2(x)
        x = self.outconv(x)
        return x

class Res34Encoder(nn.Module):

    def __init__(self, chan_in=3, chan_out=64, pretrained=True):
        super().__init__()
        resnet1 = resnet34(pretrained=pretrained)
        chan_lifting = 64
        self.inconv = ConvBlock(chan_in, chan_lifting, k=3)
        self.layer1 = resnet1.layer1
        self.layer2 = resnet1.layer2
        self.layer3 = resnet1.layer3
        self.up1 = UpsampleBlock(256, 128)
        self.up2 = UpsampleBlock(128, 64)
        self.outconv = ConvBlock(64, chan_out, k=1, activation=False)

    def forward(self, x):
        x = self.inconv(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.up1(x)
        x = self.up2(x)
        x = self.outconv(x)
        return x

class URes18Encoder1(nn.Module):

    def __init__(self, chan_in=3, chan_out=64, pretrained=True):
        super().__init__()
        resnet1 = resnet18(pretrained=pretrained)
        chan_lifting = 64
        self.inconv = ConvBlock(chan_in, chan_lifting, k=3)
        self.layer1 = resnet1.layer1
        self.layer2 = resnet1.layer2
        self.layer3 = resnet1.layer3
        self.up1 = nn.Sequential(nn.Conv2d(256 + 128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.PReLU())
        self.up2 = nn.Sequential(nn.Conv2d(128 + 64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.PReLU())
        self.outconv = ConvBlock(64, chan_out, k=1, activation=False)

    def forward(self, x):
        x = self.inconv(x)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x3_up = F.interpolate(x3, scale_factor=2.0, mode='bilinear', align_corners=True)
        x = torch.cat((x3_up, x2), dim=1)
        x = self.up1(x)
        x2_up = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=True)
        x = torch.cat((x2_up, x1), dim=1)
        x = self.up2(x)
        x = self.outconv(x)
        return x

class URes18Encoder2(nn.Module):

    def __init__(self, chan_in=3, chan_out=64, pretrained=True):
        super().__init__()
        resnet1 = resnet18(pretrained=pretrained)
        chan_lifting = 64
        self.inconv = ConvBlock(chan_in, chan_lifting, k=3)
        self.layer1 = resnet1.layer1
        self.layer2 = resnet1.layer2
        self.layer3 = resnet1.layer3
        self.up1 = nn.Sequential(nn.Conv2d(256 + 128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.PReLU(), nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.PReLU())
        self.up2 = nn.Sequential(nn.Conv2d(128 + 64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.PReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.PReLU())
        self.outconv = ConvBlock(64, chan_out, k=1, activation=False)

    def forward(self, x):
        x = self.inconv(x)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x3_up = F.interpolate(x3, scale_factor=2.0, mode='bilinear', align_corners=True)
        x = torch.cat((x3_up, x2), dim=1)
        x = self.up1(x)
        x2_up = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=True)
        x = torch.cat((x2_up, x1), dim=1)
        x = self.up2(x)
        x = self.outconv(x)
        return x

class URes18EncoderD1(nn.Module):

    def __init__(self, chan_in=3, chan_out=64, pretrained=True):
        super().__init__()
        resnet1 = resnet18(pretrained=pretrained)
        chan_lifting = 64
        self.inconv = ConvBlock(chan_in, chan_lifting, k=3)
        self.layer1 = resnet1.layer1
        self.layer2 = resnet1.layer2
        self.layer3 = resnet1.layer3
        self.layer4 = resnet1.layer4
        self.up1 = nn.Sequential(nn.Conv2d(512 + 256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.PReLU())
        self.up2 = nn.Sequential(nn.Conv2d(256 + 128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.PReLU())
        self.up3 = nn.Sequential(nn.Conv2d(128 + 64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.PReLU())
        self.outconv = ConvBlock(64, chan_out, k=1, activation=False)

    def forward(self, x):
        x = self.inconv(x)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        x4_up = F.interpolate(x4, scale_factor=2.0, mode='bilinear', align_corners=True)
        x = torch.cat((x4_up, x3), dim=1)
        x = self.up1(x)
        x3_up = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=True)
        x = torch.cat((x3_up, x2), dim=1)
        x = self.up2(x)
        x2_up = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=True)
        x = torch.cat((x2_up, x1), dim=1)
        x = self.up3(x)
        x = self.outconv(x)
        return x

class URes18EncoderD2(nn.Module):

    def __init__(self, chan_in=3, chan_out=64, pretrained=True):
        super().__init__()
        resnet1 = resnet18(pretrained=pretrained)
        chan_lifting = 64
        self.inconv = ConvBlock(chan_in, chan_lifting, k=3)
        self.layer1 = resnet1.layer1
        self.layer2 = resnet1.layer2
        self.layer3 = resnet1.layer3
        self.layer4 = resnet1.layer4
        self.up1 = nn.Sequential(nn.Conv2d(512 + 256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.PReLU(), nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.PReLU())
        self.up2 = nn.Sequential(nn.Conv2d(256 + 128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.PReLU(), nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.PReLU())
        self.up3 = nn.Sequential(nn.Conv2d(128 + 64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.PReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.PReLU())
        self.outconv = ConvBlock(64, chan_out, k=1, activation=False)

    def forward(self, x):
        x = self.inconv(x)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        x4_up = F.interpolate(x4, scale_factor=2.0, mode='bilinear', align_corners=True)
        x = torch.cat((x4_up, x3), dim=1)
        x = self.up1(x)
        x3_up = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=True)
        x = torch.cat((x3_up, x2), dim=1)
        x = self.up2(x)
        x2_up = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=True)
        x = torch.cat((x2_up, x1), dim=1)
        x = self.up3(x)
        x = self.outconv(x)
        return x

class URes18EncoderGN(nn.Module):

    def __init__(self, chan_in=3, chan_out=64):
        super(URes18EncoderGN, self).__init__()
        chan_lifting = 64
        self.inconv = ConvBlock(chan_in, chan_lifting, k=3)
        self.layer1 = make_layers(BasicBlock, 64, 64, 2)
        self.layer2 = make_layers(BasicBlock, 64, 128, 2, stride=2)
        self.layer3 = make_layers(BasicBlock, 128, 256, 2, stride=2)
        self.up1 = nn.Sequential(nn.Conv2d(256 + 128, 128, 3, padding=1), nn.GroupNorm(32, 128), nn.PReLU())
        self.up2 = nn.Sequential(nn.Conv2d(128 + 64, 64, 3, padding=1), nn.GroupNorm(32, 64), nn.PReLU())
        self.outconv = ConvBlock(64, chan_out, k=1, activation=False)

    def forward(self, x):
        x = self.inconv(x)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x3_up = F.interpolate(x3, scale_factor=2.0, mode='bilinear', align_corners=True)
        x = torch.cat((x3_up, x2), dim=1)
        x = self.up1(x)
        x2_up = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=True)
        x = torch.cat((x2_up, x1), dim=1)
        x = self.up2(x)
        x = self.outconv(x)
        return x

class URes34EncoderD(nn.Module):

    def __init__(self, chan_in=3, chan_out=64, pretrained=True):
        super().__init__()
        resnet1 = resnet34(pretrained=pretrained)
        chan_lifting = 64
        self.inconv = ConvBlock(chan_in, chan_lifting, k=3)
        self.layer1 = resnet1.layer1
        self.layer2 = resnet1.layer2
        self.layer3 = resnet1.layer3
        self.layer4 = resnet1.layer4
        self.up1 = nn.Sequential(nn.Conv2d(512 + 256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.PReLU())
        self.up2 = nn.Sequential(nn.Conv2d(256 + 128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.PReLU())
        self.up3 = nn.Sequential(nn.Conv2d(128 + 64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.PReLU())
        self.outconv = ConvBlock(64, chan_out, k=1, activation=False)

    def forward(self, x):
        x = self.inconv(x)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        x4_up = F.interpolate(x4, scale_factor=2.0, mode='bilinear', align_corners=True)
        x = torch.cat((x4_up, x3), dim=1)
        x = self.up1(x)
        x3_up = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=True)
        x = torch.cat((x3_up, x2), dim=1)
        x = self.up2(x)
        x2_up = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=True)
        x = torch.cat((x2_up, x1), dim=1)
        x = self.up3(x)
        x = self.outconv(x)
        return x

class URes34Encoder2(nn.Module):

    def __init__(self, chan_in=3, chan_out=64, pretrained=True):
        super().__init__()
        resnet1 = resnet34(pretrained=pretrained)
        chan_lifting = 64
        self.inconv = ConvBlock(chan_in, chan_lifting, k=3)
        self.layer1 = resnet1.layer1
        self.layer2 = resnet1.layer2
        self.layer3 = resnet1.layer3
        self.up1 = nn.Sequential(nn.Conv2d(256 + 128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.PReLU(), nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.PReLU())
        self.up2 = nn.Sequential(nn.Conv2d(128 + 64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.PReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.PReLU())
        self.outconv = ConvBlock(64, chan_out, k=1, activation=False)

    def forward(self, x):
        x = self.inconv(x)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x3_up = F.interpolate(x3, scale_factor=2.0, mode='bilinear', align_corners=True)
        x = torch.cat((x3_up, x2), dim=1)
        x = self.up1(x)
        x2_up = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=True)
        x = torch.cat((x2_up, x1), dim=1)
        x = self.up2(x)
        x = self.outconv(x)
        return x

class ResNetDecoder(nn.Module):

    def __init__(self, chan_in, chan_out, non_linearity, pretrained=False):
        super().__init__()
        resnet = resnet18(pretrained=pretrained)
        resnet.inplanes = chan_in
        self.layer1 = resnet._make_layer(BasicBlock, 64, 2)
        resnet.inplanes = 64
        self.layer2 = resnet._make_layer(BasicBlock, 64, 2)
        self.upconv1 = UpConv(64, 64, 'bilinear')
        self.outconv = ConvBlock(64, chan_out, batchnorm=False, activation=False)
        if non_linearity is None:
            self.non_linearity = nn.Identity()
        else:
            self.non_linearity = non_linearity
        self.resnet_init()

    def resnet_init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        for m in self.modules():
            if isinstance(m, BasicBlock):
                nn.init.constant_(m.bn2.weight, 0)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.outconv(x)
        x = self.non_linearity(x)
        return x

class KPFCN(nn.Module):

    def __init__(self, config):
        super(KPFCN, self).__init__()
        layer = 0
        cfg = config['hybrid_feature_network']['KPFCN']
        first_subsampling_dl = cfg['first_subsampling_dl']
        conv_radius = cfg['conv_radius']
        r = first_subsampling_dl * conv_radius
        in_dim = cfg['in_feats_dim']
        out_dim = cfg['first_feats_dim']
        if cfg['num_layers'] == 3:
            architectures = kpfcn_backbone3
        elif cfg['num_layers'] == 4:
            architectures = kpfcn_backbone4
        self.encoder_blocks = nn.ModuleList()
        self.encoder_skip_dims = []
        self.encoder_skips = []
        for block_i, block in enumerate(architectures):
            if 'equivariant' in block and (not out_dim % 3 == 0):
                raise ValueError('Equivariant block but features dimension is not a factor of 3')
            if np.any([tmp in block for tmp in ['pool', 'strided', 'upsample', 'global']]):
                self.encoder_skips.append(block_i)
                self.encoder_skip_dims.append(in_dim)
            if 'upsample' in block:
                break
            self.encoder_blocks.append(block_decider(block, r, in_dim, out_dim, layer, cfg))
            if 'simple' in block:
                in_dim = out_dim // 2
            else:
                in_dim = out_dim
            if 'pool' in block or 'strided' in block:
                layer += 1
                r *= 2
                out_dim *= 2
        self.decoder_blocks = nn.ModuleList()
        self.decoder_concats = []
        start_i = 0
        for block_i, block in enumerate(architectures):
            if 'upsample' in block:
                start_i = block_i
                break
        for block_i, block in enumerate(architectures[start_i:]):
            if block_i > 0 and 'upsample' in architectures[start_i + block_i - 1]:
                in_dim += self.encoder_skip_dims[layer]
                self.decoder_concats.append(block_i)
            self.decoder_blocks.append(block_decider(block, r, in_dim, out_dim, layer, cfg))
            in_dim = out_dim
            if 'upsample' in block:
                layer -= 1
                r *= 0.5
                out_dim = out_dim // 2
        print()

    def forward(self, batch, phase='encode'):
        x = batch['features'].clone().detach()
        self.skip_x = []
        for block_i, block_op in enumerate(self.encoder_blocks):
            if block_i in self.encoder_skips:
                self.skip_x.append(x)
            x = block_op(x, batch)
        for block_i, block_op in enumerate(self.decoder_blocks):
            if block_i in self.decoder_concats:
                x = torch.cat([x, self.skip_x.pop()], dim=1)
            x = block_op(x, batch)
        return x

class Fusion_CATL_geo(nn.Module):

    def __init__(self, feat_dim):
        super(Fusion_CATL_geo, self).__init__()
        self.feat_dim = feat_dim
        self.map = nn.Linear(feat_dim, feat_dim)

    def forward(self, feats_P, batch):
        length_split = batch['stack_lengths'][0]
        B, C, H, W = batch['rgb_0'].shape
        feats_P = torch.cat((feats_P, torch.zeros_like(feats_P[:1, :])), 0)
        feats_p2i = feats_P[batch['p2i_list'][0].squeeze()]
        feats_p2i_src = []
        feats_p2i_tgt = []
        for i in range(2 * B):
            if i % 2 == 0:
                feats_p2i_src.append(feats_p2i[i * H * W:(i + 1) * H * W].unsqueeze(0))
            else:
                feats_p2i_tgt.append(feats_p2i[i * H * W:(i + 1) * H * W].unsqueeze(0))
        feats_src = torch.vstack(feats_p2i_src)
        feats_tgt = torch.vstack(feats_p2i_tgt)
        return [self.map(feats_src), self.map(feats_tgt)]

class Fusion_CATL(nn.Module):

    def __init__(self, feat_dim):
        super(Fusion_CATL, self).__init__()
        self.feat_dim = feat_dim
        self.map = nn.Linear(2 * feat_dim, feat_dim)

    def forward(self, feats_I, feats_P, batch):
        length_split = batch['stack_lengths'][0]
        B, C, H, W = feats_I[0].shape
        feats_I_src = feats_I[0].reshape(B, C, H * W)
        feats_I_tgt = feats_I[1].reshape(B, C, H * W)
        feats_P = torch.cat((feats_P, torch.zeros_like(feats_P[:1, :])), 0)
        feats_p2i = feats_P[batch['p2i_list'][0].squeeze()]
        feats_p2i_src = []
        feats_p2i_tgt = []
        for i in range(2 * B):
            if i % 2 == 0:
                feats_p2i_src.append(feats_p2i[i * H * W:(i + 1) * H * W].unsqueeze(0))
            else:
                feats_p2i_tgt.append(feats_p2i[i * H * W:(i + 1) * H * W].unsqueeze(0))
        feats_src = torch.cat([feats_I_src.permute(0, 2, 1), torch.vstack(feats_p2i_src)], -1)
        feats_tgt = torch.cat([feats_I_tgt.permute(0, 2, 1), torch.vstack(feats_p2i_tgt)], -1)
        return [self.map(feats_src), self.map(feats_tgt)]

class Fusion_CAT(nn.Module):

    def __init__(self, feat_dim):
        super(Fusion_CAT, self).__init__()
        self.feat_dim = feat_dim
        self.map = nn.Linear(2 * feat_dim, feat_dim)

    def forward(self, feats_I, feats_P, batch):
        length_split = batch['stack_lengths'][0]
        B, C, H, W = feats_I[0].shape
        feats_I_src = feats_I[0].reshape(B, C, H * W)
        feats_I_tgt = feats_I[1].reshape(B, C, H * W)
        feats_P = torch.cat((feats_P, torch.zeros_like(feats_P[:1, :])), 0)
        feats_p2i = feats_P[batch['p2i_list'][0].squeeze()]
        feats_p2i_src = []
        feats_p2i_tgt = []
        for i in range(2 * B):
            if i % 2 == 0:
                feats_p2i_src.append(feats_p2i[i * H * W:(i + 1) * H * W].unsqueeze(0))
            else:
                feats_p2i_tgt.append(feats_p2i[i * H * W:(i + 1) * H * W].unsqueeze(0))
        return [torch.vstack(feats_p2i_src), torch.vstack(feats_p2i_tgt)]

class Fusion_CATL_rgb(nn.Module):

    def __init__(self, feat_dim):
        super(Fusion_CATL_rgb, self).__init__()
        self.feat_dim = feat_dim
        self.map = nn.Linear(feat_dim, feat_dim)

    def forward(self, feats_I, batch):
        length_split = batch['stack_lengths'][0]
        B, C, H, W = feats_I[0].shape
        feats_I_src = feats_I[0].reshape(B, C, H * W)
        feats_I_tgt = feats_I[1].reshape(B, C, H * W)
        feats_src = feats_I_src.permute(0, 2, 1)
        feats_tgt = feats_I_tgt.permute(0, 2, 1)
        return [self.map(feats_src), self.map(feats_tgt)]

class Fusion_CAT_ViT_Res_L(nn.Module):

    def __init__(self, feat_dim=1024):
        super(Fusion_CAT_ViT_Res_L, self).__init__()
        self.map = nn.Linear(2 * feat_dim, feat_dim)
        self.downsample_layer = nn.Linear(8192, 1024)

    def forward(self, feats_I, feats_P, batch):
        feats_I_src, feats_I_tgt = torch.chunk(feats_I, 2, dim=0)
        B = feats_I_src.shape[0]
        H, W = (128, 128)
        feats_P = torch.cat((feats_P, torch.zeros_like(feats_P[:1, :])), 0)
        feats_p2i = feats_P[batch['p2i_list'][0].squeeze()]
        feats_p2i_src = []
        feats_p2i_tgt = []
        for i in range(2 * B):
            if i % 2 == 0:
                feats_p2i_src.append(feats_p2i[i * H * W:(i + 1) * H * W].unsqueeze(0))
            else:
                feats_p2i_tgt.append(feats_p2i[i * H * W:(i + 1) * H * W].unsqueeze(0))
        patch_size = (16, 16)
        for i, feats_p2i_tmp in enumerate(feats_p2i_src):
            feats_p2i_tmp = feats_p2i_tmp.reshape((feats_p2i_tmp.shape[0], H, W, feats_p2i_tmp.shape[-1]))
            _B, _H, _W, _F = feats_p2i_tmp.shape
            _H, _W = (int(_H / patch_size[0]), int(_W / patch_size[1]))
            feats_p2i_tmp = feats_p2i_tmp.permute(0, 3, 1, 2)
            patches = feats_p2i_tmp.unfold(2, patch_size[0], patch_size[1]).unfold(3, patch_size[0], patch_size[1])
            patches = patches.contiguous().view(_B, _F, _H, _W, -1)
            patches = patches.permute(0, 2, 3, 1, 4)
            patches = patches.contiguous().view(1, _H, _W, -1)
            feats_p2i_tmp = self.downsample_layer(patches)
            feats_p2i_tmp = feats_p2i_tmp.reshape((feats_p2i_tmp.shape[0], feats_p2i_tmp.shape[1] * feats_p2i_tmp.shape[2], -1))
            feats_p2i_src[i] = feats_p2i_tmp
        for i, feats_p2i_tmp in enumerate(feats_p2i_tgt):
            feats_p2i_tmp = feats_p2i_tmp.reshape((feats_p2i_tmp.shape[0], H, W, feats_p2i_tmp.shape[-1]))
            _B, _H, _W, _F = feats_p2i_tmp.shape
            _H, _W = (int(_H / patch_size[0]), int(_W / patch_size[1]))
            feats_p2i_tmp = feats_p2i_tmp.permute(0, 3, 1, 2)
            patches = feats_p2i_tmp.unfold(2, patch_size[0], patch_size[1]).unfold(3, patch_size[0], patch_size[1])
            patches = patches.contiguous().view(_B, _F, _H, _W, -1)
            patches = patches.permute(0, 2, 3, 1, 4)
            patches = patches.contiguous().view(1, _H, _W, -1)
            feats_p2i_tmp = self.downsample_layer(patches)
            feats_p2i_tmp = feats_p2i_tmp.reshape((feats_p2i_tmp.shape[0], feats_p2i_tmp.shape[1] * feats_p2i_tmp.shape[2], -1))
            feats_p2i_tgt[i] = feats_p2i_tmp
        feats_src = torch.cat([feats_I_src, torch.vstack(feats_p2i_src)], -1)
        feats_tgt = torch.cat([feats_I_tgt, torch.vstack(feats_p2i_tgt)], -1)
        return [self.map(feats_src), self.map(feats_tgt)]
