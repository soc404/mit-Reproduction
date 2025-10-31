#!/usr/bin/env python
"""
    File Name   :   s3g-linking
    date        :   2/12/2019
    Author      :   wenbo
    Email       :   huwenbodut@gmail.com
    Description :
                              _     _
                             ( |---/ )
                              ) . . (
________________________,--._(___Y___)_,--._______________________
                        `--'           `--'
"""

import torch
from torch import nn
import MinkowskiEngine as ME
#from MinkowskiEngine.utils import get_coords_map
#将MinkowskiEngine.utils包中被注释掉的get_coords_map替换为下面这行
from MinkowskiEngine.utils.coords import get_coords_map


class Linking(nn.Module):
    def __init__(self, fea2d_dim, fea3d_dim, viewNum=3):
        super(Linking, self).__init__()
        self.viewNum = viewNum
        self.fea2d_dim = fea2d_dim

        self.view_fusion = nn.Sequential(
            ME.MinkowskiConvolution(fea2d_dim * viewNum, fea2d_dim, kernel_size=3, dimension=3),
            ME.MinkowskiBatchNorm(fea2d_dim),
            ME.MinkowskiReLU(inplace=True),
            ME.MinkowskiConvolution(fea2d_dim, fea3d_dim, kernel_size=3, dimension=3),
            ME.MinkowskiBatchNorm(fea3d_dim),
            ME.MinkowskiReLU(inplace=True)
        )

        self.fuseTo3d = nn.Sequential(
            ME.MinkowskiConvolution(fea3d_dim * 2, fea3d_dim, kernel_size=3, dimension=3),
            ME.MinkowskiBatchNorm(fea3d_dim),
            ME.MinkowskiReLU(inplace=True)
        )

        self.view_sep = nn.Sequential(
            ME.MinkowskiConvolution(fea3d_dim, fea2d_dim, kernel_size=3, dimension=3),
            ME.MinkowskiBatchNorm(fea2d_dim),
            ME.MinkowskiReLU(inplace=True)
        )
        self.fuseTo2d = nn.Sequential(
            nn.Conv2d(fea2d_dim * 2, fea2d_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fea2d_dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, feat_2d_all, feat_3d, links, init_3d_data=None):
        """
        :param feat_2d_all: V_B * C * H * WV
        :param feat_3d: SparseTensor, Feature of N*C
        :return:
        """
        feat_3d_for_2d = self.view_sep(feat_3d).F
        V_B, C, H, W = feat_2d_all.shape
        feat_2d_all = feat_2d_all.view(self.viewNum, -1, C, H, W)

        # 获取坐标映射 - 新版本兼容方式
        if init_3d_data is not None:
            try:
                # 新版本 MinkowskiEngine (>= 0.5)
                # 使用 coordinate manager 获取映射关系
                cm = feat_3d.coordinate_manager
                mapping = cm.get_kernel_map(
                    init_3d_data.coordinate_map_key,
                    feat_3d.coordinate_map_key,
                    kernel_size=1,
                    stride=1
                )
                
                # 获取映射索引
                # mapping 是一个字典，key 是内核索引，value 是 (in_indices, out_indices) 元组
                # 对于 kernel_size=1，通常只有一个内核索引 [0,0,0,...]
                kernel_index = list(mapping.keys())[0]
                coords_map_in, coords_map_out = mapping[kernel_index]
                
            except (AttributeError, IndexError):
                # 回退到旧版本方式
                coords_map_in, coords_map_out = get_coords_map(init_3d_data, feat_3d)
        else:
            # 如果没有 init_3d_data，使用简单的身份映射
            coords_map_in = torch.arange(feat_3d.shape[0], device=feat_3d.device)
            coords_map_out = torch.arange(feat_3d.shape[0], device=feat_3d.device)

        # 确保索引是整数类型
        if isinstance(coords_map_in, torch.Tensor):
            coords_map_in = coords_map_in.long()
        if isinstance(coords_map_out, torch.Tensor):
            coords_map_out = coords_map_out.long()

        current_links = torch.zeros([feat_3d.shape[0], links.shape[1], links.shape[2]], dtype=torch.long).cuda()
        current_links[coords_map_out, :] = links[coords_map_in, :]

        feat_3d_to_2d = torch.zeros_like(feat_2d_all)
        feat_2d_to_3d = torch.zeros([feat_3d.F.shape[0], self.viewNum * self.fea2d_dim], dtype=torch.float).cuda()
        
        for v in range(self.viewNum):
            # current_links: [N, 4, V] -> for view v take indices
            b_idx = current_links[:, 0, v]
            y_idx = current_links[:, 1, v]
            x_idx = current_links[:, 2, v]
            mask_v = current_links[:, 3, v].bool()

            # clamp to valid range to avoid out-of-bound indices caused by
            # rounding or slightly off projections
            if y_idx.numel() > 0:
                y_idx = y_idx.clamp(0, H - 1)
                x_idx = x_idx.clamp(0, W - 1)

            # only gather for valid projections (mask_v==1). This avoids
            # indexing with arbitrary values for invalid projections
            valid_idx = torch.nonzero(mask_v, as_tuple=False).view(-1)
            if valid_idx.numel() == 0:
                continue

            # gather features for valid points
            f = feat_2d_all[v, b_idx[valid_idx], :, y_idx[valid_idx], x_idx[valid_idx]]
            f = f * mask_v[valid_idx].unsqueeze(1).float()

            # write back only for valid rows
            feat_2d_to_3d[valid_idx, v * self.fea2d_dim:(v + 1) * self.fea2d_dim] = f
            feat_3d_to_2d[v, b_idx[valid_idx], :, y_idx[valid_idx], x_idx[valid_idx]] = feat_3d_for_2d[valid_idx]

        feat_3d_to_2d = feat_3d_to_2d.view(V_B, C, H, W)
        feat_2d_all = feat_2d_all.view(V_B, C, H, W)
        fused_2d = self.fuseTo2d(torch.cat([feat_2d_all, feat_3d_to_2d], dim=1))

        feat_2d_to_3d = ME.SparseTensor(feat_2d_to_3d, feat_3d.C)
        feat_2d_to_3d = self.view_fusion(feat_2d_to_3d)
        feat_3d._F = torch.cat([feat_3d._F, feat_2d_to_3d._F], dim=-1)
        fused_3d = self.fuseTo3d(feat_3d)

        return fused_3d, fused_2d