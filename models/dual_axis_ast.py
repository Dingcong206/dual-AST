from copy import deepcopy
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ast import ASTModel
from .time_mamba import TimeMambaEncoder
from .frequency_attention import FrequencyAttentionEncoder


def resize_patch_embed_weight(
    weight: torch.Tensor,
    new_patch_size: Tuple[int, int],
) -> torch.Tensor:
    """
    将预训练AST的16×16 Patch Embedding卷积核
    插值为新的非对称卷积核。

    Args:
        weight:
            [embed_dim, 1, old_f, old_t]

        new_patch_size:
            (new_frequency_patch, new_time_patch)

    Returns:
        resized_weight:
            [embed_dim, 1, new_f, new_t]
    """
    if weight.ndim != 4:
        raise ValueError(
            f"Patch weight应为4维，实际为{tuple(weight.shape)}"
        )

    # Patch size unchanged: directly retain the pretrained
    # 16x16 projection without interpolation.
    if tuple(weight.shape[-2:]) == tuple(new_patch_size):
        return weight.detach().clone()

    original_dtype = weight.dtype
    weight_float = weight.float()

    # 每个输出通道原始卷积核的L2范数
    old_norm = (
        weight_float
        .flatten(1)
        .norm(dim=1, keepdim=True)
        .clamp_min(1e-6)
    )

    resized_weight = F.interpolate(
        weight_float,
        size=new_patch_size,
        mode="bicubic",
        align_corners=False,
    )

    # 保持每个输出通道的权重范数
    new_norm = (
        resized_weight
        .flatten(1)
        .norm(dim=1, keepdim=True)
        .clamp_min(1e-6)
    )

    scale = old_norm / new_norm

    resized_weight = resized_weight * scale.view(
        -1, 1, 1, 1
    )

    return resized_weight.to(original_dtype)


def resize_position_embedding(
    position_embedding: torch.Tensor,
    old_grid_size: Tuple[int, int],
    new_grid_size: Tuple[int, int],
) -> torch.Tensor:
    """
    调整AST二维位置编码。

    AST位置编码包含：
        第0个Token：CLS Token
        第1个Token：Distillation Token
        后面Token：二维频率-时间Patch位置编码

    Args:
        position_embedding:
            [1, old_f * old_t + 2, embed_dim]

        old_grid_size:
            (old_frequency_patch_num, old_time_patch_num)

        new_grid_size:
            (new_frequency_patch_num, new_time_patch_num)

    Returns:
        [1, new_f * new_t + 2, embed_dim]
    """
    if position_embedding.ndim != 3:
        raise ValueError(
            "position_embedding应为"
            f"[1,N,D]，实际为{tuple(position_embedding.shape)}"
        )

    old_f, old_t = old_grid_size
    new_f, new_t = new_grid_size

    special_tokens = position_embedding[:, :2, :]
    patch_position = position_embedding[:, 2:, :]

    expected_old_tokens = old_f * old_t

    if patch_position.size(1) != expected_old_tokens:
        raise ValueError(
            "位置编码Token数量与旧网格不一致："
            f"Token={patch_position.size(1)}, "
            f"old_grid={old_grid_size}, "
            f"expected={expected_old_tokens}"
        )

    embedding_dim = patch_position.size(-1)
    original_dtype = patch_position.dtype

    # [1, F*T, D] -> [1, D, F, T]
    patch_position = patch_position.reshape(
        1,
        old_f,
        old_t,
        embedding_dim,
    ).permute(0, 3, 1, 2)

    patch_position = F.interpolate(
        patch_position.float(),
        size=(new_f, new_t),
        mode="bilinear",
        align_corners=False,
    ).to(original_dtype)

    # [1, D, F, T] -> [1, F*T, D]
    patch_position = patch_position.flatten(
        start_dim=2
    ).transpose(1, 2)

    return torch.cat(
        [special_tokens, patch_position],
        dim=1,
    )


class ShallowASTBranch(nn.Module):
    """
    从原始12层预训练AST中复制前N层，组成独立浅层AST分支。

    两个分支分别调用本类，因此：
        初始预训练权重相同
        训练参数不共享
        梯度更新相互独立
    """

    def __init__(
        self,
        source_ast: ASTModel,
        source_grid_size: Tuple[int, int],
        input_fdim: int,
        input_tdim: int,
        patch_size: Tuple[int, int],
        patch_stride: Tuple[int, int],
        depth: int = 6,
        branch_name: str = "branch",
    ):
        super().__init__()

        total_depth = len(source_ast.v.blocks)

        if depth < 1 or depth > total_depth:
            raise ValueError(
                f"depth应在1到{total_depth}之间，实际为{depth}"
            )

        self.branch_name = branch_name
        self.depth = depth
        self.input_fdim = input_fdim
        self.input_tdim = input_tdim

        self.patch_size = tuple(patch_size)
        self.patch_stride = tuple(patch_stride)

        self.embed_dim = int(
            source_ast.v.pos_embed.size(-1)
        )

        # --------------------------------------------------
        # 1. 计算新的Patch网格
        # --------------------------------------------------
        self.f_patch_num = (
            input_fdim - self.patch_size[0]
        ) // self.patch_stride[0] + 1

        self.t_patch_num = (
            input_tdim - self.patch_size[1]
        ) // self.patch_stride[1] + 1

        if self.f_patch_num <= 0 or self.t_patch_num <= 0:
            raise ValueError(
                f"{branch_name}的Patch配置无效："
                f"input=({input_fdim},{input_tdim}), "
                f"patch={self.patch_size}, "
                f"stride={self.patch_stride}"
            )

        self.num_patches = (
            self.f_patch_num * self.t_patch_num
        )

        # --------------------------------------------------
        # 2. 构建新的非对称Patch Embedding
        # --------------------------------------------------
        self.patch_embed = nn.Conv2d(
            in_channels=1,
            out_channels=self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_stride,
            bias=True,
        )

        source_projection = (
            source_ast.v.patch_embed.proj
        )

        with torch.no_grad():
            resized_weight = resize_patch_embed_weight(
                source_projection.weight.detach(),
                new_patch_size=self.patch_size,
            )

            self.patch_embed.weight.copy_(
                resized_weight
            )

            if source_projection.bias is not None:
                self.patch_embed.bias.copy_(
                    source_projection.bias.detach()
                )
            else:
                nn.init.zeros_(
                    self.patch_embed.bias
                )

        # --------------------------------------------------
        # 3. 复制特殊Token
        # --------------------------------------------------
        self.cls_token = nn.Parameter(
            source_ast.v.cls_token.detach().clone()
        )

        self.dist_token = nn.Parameter(
            source_ast.v.dist_token.detach().clone()
        )

        # --------------------------------------------------
        # 4. 调整并复制位置编码
        # --------------------------------------------------
        resized_position = resize_position_embedding(
            position_embedding=(
                source_ast.v.pos_embed.detach()
            ),
            old_grid_size=source_grid_size,
            new_grid_size=(
                self.f_patch_num,
                self.t_patch_num,
            ),
        )

        self.pos_embed = nn.Parameter(
            resized_position.clone()
        )

        self.pos_drop = deepcopy(
            source_ast.v.pos_drop
        )

        # --------------------------------------------------
        # 5. 独立复制前depth个预训练AST Block
        # --------------------------------------------------
        self.blocks = nn.ModuleList([
            deepcopy(source_ast.v.blocks[index])
            for index in range(depth)
        ])

        self.norm = deepcopy(
            source_ast.v.norm
        )

    def forward(
        self,
        x: torch.Tensor,
    ):
        """
        Args:
            x:
                [B, 1, T, F]
                例如 [B, 1, 798, 128]

        Returns:
            patch_tokens:
                [B, F_patch*T_patch, 768]

            f_patch_num:
                频率Patch数量

            t_patch_num:
                时间Patch数量
        """
        if x.ndim == 3:
            # [B,T,F] -> [B,1,T,F]
            x = x.unsqueeze(1)

        if x.ndim != 4:
            raise ValueError(
                f"{self.branch_name}输入应为[B,1,T,F]，"
                f"实际为{tuple(x.shape)}"
            )

        if x.size(1) != 1:
            raise ValueError(
                f"{self.branch_name}输入通道数应为1，"
                f"实际为{x.size(1)}"
            )

        # [B,1,T,F] -> [B,1,F,T]
        x = x.transpose(2, 3)

        # [B,768,F_patch,T_patch]
        patch_map = self.patch_embed(x)

        batch_size = patch_map.size(0)
        runtime_f = patch_map.size(2)
        runtime_t = patch_map.size(3)

        if (
            runtime_f != self.f_patch_num
            or runtime_t != self.t_patch_num
        ):
            raise RuntimeError(
                f"{self.branch_name}运行时Patch网格错误："
                f"得到({runtime_f},{runtime_t})，"
                f"期望({self.f_patch_num},{self.t_patch_num})"
            )

        # [B,768,F,T] -> [B,F*T,768]
        tokens = patch_map.flatten(
            start_dim=2
        ).transpose(1, 2)

        cls_tokens = self.cls_token.expand(
            batch_size, -1, -1
        )

        dist_tokens = self.dist_token.expand(
            batch_size, -1, -1
        )

        # [B,F*T+2,768]
        tokens = torch.cat(
            [cls_tokens, dist_tokens, tokens],
            dim=1,
        )

        if tokens.size(1) != self.pos_embed.size(1):
            raise RuntimeError(
                f"{self.branch_name} Token数量"
                f"{tokens.size(1)}与位置编码"
                f"{self.pos_embed.size(1)}不一致"
            )

        tokens = tokens + self.pos_embed
        tokens = self.pos_drop(tokens)

        for block in self.blocks:
            tokens = block(tokens)

        tokens = self.norm(tokens)

        # 去除CLS和Distillation Token
        patch_tokens = tokens[:, 2:, :]

        return (
            patch_tokens,
            runtime_f,
            runtime_t,
        )


class GatedTimeFrequencyFusion(nn.Module):
    """
    自适应门控时频融合。

    输入：
        time_feature: [B,D]
        freq_feature: [B,D]

    输出：
        fused_feature: [B,D]
    """

    def __init__(
        self,
        feature_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.feature_dim = feature_dim

        self.gate_network = nn.Sequential(
            nn.Linear(
                feature_dim * 2,
                feature_dim,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                feature_dim,
                feature_dim,
            ),
            nn.Sigmoid(),
        )

        self.output_norm = nn.LayerNorm(
            feature_dim
        )

    def forward(
        self,
        time_feature: torch.Tensor,
        freq_feature: torch.Tensor,
    ) -> torch.Tensor:
        if time_feature.shape != freq_feature.shape:
            raise ValueError(
                "时间和频率特征形状必须一致："
                f"time={tuple(time_feature.shape)}, "
                f"freq={tuple(freq_feature.shape)}"
            )

        fusion_input = torch.cat(
            [time_feature, freq_feature],
            dim=-1,
        )

        gate = self.gate_network(
            fusion_input
        )

        fused_feature = (
            gate * time_feature
            + (1.0 - gate) * freq_feature
        )

        return self.output_norm(
            fused_feature
        )


class DualAxisAST(nn.Module):
    """
    双分支预训练AST时频解耦模型。

    时间分支：
        Time-oriented Patch
        -> AST Block 1-6副本
        -> 沿频率轴聚合
        -> Bi-Mamba

    频率分支：
        Frequency-oriented Patch
        -> AST Block 1-6副本
        -> 沿时间轴聚合
        -> Frequency Attention

    最终：
        Gated Fusion
        -> 输出256维融合特征
        -> main.py外部Linear分类器
    """

    def __init__(
        self,
        label_dim: int = 4,
        input_fdim: int = 128,
        input_tdim: int = 798,
        imagenet_pretrain: bool = True,
        audioset_pretrain: bool = True,
        ast_depth: int = 6,
        branch_dim: int = 256,
        patch_mode: str = "directional",
        time_mamba_layers: int = 2,
        freq_attention_layers: int = 2,
        freq_attention_heads: int = 8,
        use_time_mamba: bool = True,
        use_freq_attention: bool = True,
        dropout: float = 0.1,
        verbose: bool = True,
    ):
        super().__init__()

        if input_fdim != 128:
            raise ValueError(
                f"当前模型期望128个Mel频带，实际为{input_fdim}"
            )

        if input_tdim != 798:
            raise ValueError(
                f"当前模型期望798个时间帧，实际为{input_tdim}"
            )

        if branch_dim % freq_attention_heads != 0:
            raise ValueError(
                f"branch_dim={branch_dim}必须能被"
                f"freq_attention_heads={freq_attention_heads}整除"
            )

        self.label_dim = label_dim
        self.input_fdim = input_fdim
        self.input_tdim = input_tdim
        self.ast_depth = ast_depth
        self.branch_dim = branch_dim
        self.patch_mode = str(patch_mode).lower()

        if self.patch_mode not in {
            "directional",
            "square",
            "square_matched",
        }:
            raise ValueError(
                "patch_mode must be 'directional', 'square', "
                f"or 'square_matched', but got {patch_mode}"
            )
        self.use_time_mamba = use_time_mamba
        self.use_freq_attention = use_freq_attention

        # --------------------------------------------------
        # 1. 加载一次完整12层预训练AST
        # --------------------------------------------------
        source_ast = ASTModel(
            label_dim=label_dim,
            fstride=10,
            tstride=10,
            input_fdim=input_fdim,
            input_tdim=input_tdim,
            imagenet_pretrain=imagenet_pretrain,
            audioset_pretrain=audioset_pretrain,
            model_size="base384",
            verbose=verbose,
            mix_beta=None,
        )

        if len(source_ast.v.blocks) != 12:
            raise RuntimeError(
                "预训练AST应包含12个Block，"
                f"实际为{len(source_ast.v.blocks)}"
            )

        source_grid_size = source_ast.get_shape(
            fstride=10,
            tstride=10,
            input_fdim=input_fdim,
            input_tdim=input_tdim,
        )

        if source_grid_size != (12, 79):
            raise RuntimeError(
                "原始AST Patch网格应为(12,79)，"
                f"实际为{source_grid_size}"
            )

        # ==================================================
        # Patch Embedding configuration
        # ==================================================
        if self.patch_mode == "directional":
            # Proposed directional asymmetric Patch configuration.
            #
            # Temporal-oriented branch:
            # broad spectral context and dense temporal sampling.
            time_patch_size = (32, 16)
            time_patch_stride = (16, 10)

            # Spectral-oriented branch:
            # long temporal context and dense spectral sampling.
            freq_patch_size = (16, 32)
            freq_patch_stride = (8, 20)

        elif self.patch_mode == "square":
            # Standard AST square-Patch configuration.
            time_patch_size = (16, 16)
            time_patch_stride = (10, 10)

            freq_patch_size = (16, 16)
            freq_patch_stride = (10, 10)

        else:
            # Matched square-Patch baseline.
            #
            # Directional Patch area:
            #   32 x 16 = 512
            #   16 x 32 = 512
            #
            # Matched square Patch area:
            #   23 x 23 = 529
            #
            # Each branch produces a 9 x 65 grid:
            #   585 tokens per branch
            #   1170 tokens in total
            #
            # This closely matches the 1138 total tokens
            # of the directional configuration.
            time_patch_size = (23, 23)
            time_patch_stride = (12, 12)

            freq_patch_size = (23, 23)
            freq_patch_stride = (12, 12)

        # --------------------------------------------------
        # 2. 时间导向AST分支
        #
        # 频率方向Patch更高：32
        # 时间方向Patch较窄：16
        #
        # 输出网格：
        #   Frequency = 7
        #   Time = 79
        # --------------------------------------------------
        self.time_ast = ShallowASTBranch(
            source_ast=source_ast,
            source_grid_size=source_grid_size,
            input_fdim=input_fdim,
            input_tdim=input_tdim,
            patch_size=time_patch_size,
            patch_stride=time_patch_stride,
            depth=ast_depth,
            branch_name="time_ast",
        )

        # --------------------------------------------------
        # 3. 频率导向AST分支
        #
        # 频率方向Patch较窄：16
        # 时间方向Patch更宽：32
        #
        # 输出网格：
        #   Frequency = 15
        #   Time = 39
        # --------------------------------------------------
        self.freq_ast = ShallowASTBranch(
            source_ast=source_ast,
            source_grid_size=source_grid_size,
            input_fdim=input_fdim,
            input_tdim=input_tdim,
            patch_size=freq_patch_size,
            patch_stride=freq_patch_stride,
            depth=ast_depth,
            branch_name="freq_ast",
        )

        # 完整12层AST仅作为权重来源
        del source_ast

        ast_embedding_dim = (
            self.time_ast.embed_dim
        )

        # --------------------------------------------------
        # 4. AST输出维度压缩：768 -> 256
        # --------------------------------------------------
        self.time_projection = nn.Sequential(
            nn.LayerNorm(ast_embedding_dim),
            nn.Linear(
                ast_embedding_dim,
                branch_dim,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.freq_projection = nn.Sequential(
            nn.LayerNorm(ast_embedding_dim),
            nn.Linear(
                ast_embedding_dim,
                branch_dim,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # --------------------------------------------------
        # 5. 时间分支Bi-Mamba
        # --------------------------------------------------
        if self.use_time_mamba:
            self.time_mamba = TimeMambaEncoder(
                d_model=branch_dim,
                num_layers=time_mamba_layers,
                d_state=16,
                d_conv=4,
                expand=2,
                dropout=dropout,
                ffn_ratio=4,
            )
        else:
            self.time_mamba = nn.Identity()

        # --------------------------------------------------
        # 6. 频率分支Attention
        # --------------------------------------------------
        if self.use_freq_attention:
            self.freq_attention = FrequencyAttentionEncoder(
                d_model=branch_dim,
                nhead=freq_attention_heads,
                num_layers=freq_attention_layers,
                dim_feedforward=branch_dim * 4,
                dropout=dropout,
            )
        else:
            self.freq_attention = nn.Identity()

        # --------------------------------------------------
        # 7. 门控融合
        # --------------------------------------------------
        self.fusion = GatedTimeFrequencyFusion(
            feature_dim=branch_dim,
            dropout=dropout,
        )

        # main.py将建立Linear(256, 4)
        self.final_feat_dim = branch_dim

        if verbose:
            self.print_model_summary()

    def print_model_summary(self):
        total_parameters = sum(
            parameter.numel()
            for parameter in self.parameters()
        )

        trainable_parameters = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

        print(
            "\n========== DUAL-AXIS AST SUMMARY =========="
        )
        print(
            "AST depth per branch:",
            self.ast_depth,
        )
        print(
            "Time AST grid:",
            (
                self.time_ast.f_patch_num,
                self.time_ast.t_patch_num,
            ),
        )
        print(
            "Frequency AST grid:",
            (
                self.freq_ast.f_patch_num,
                self.freq_ast.t_patch_num,
            ),
        )
        print(
            "Branch feature dimension:",
            self.branch_dim,
        )
        print(
            "Patch mode:",
            self.patch_mode,
        )
        print(
            "Time patch / stride:",
            self.time_ast.patch_size,
            self.time_ast.patch_stride,
        )
        print(
            "Frequency patch / stride:",
            self.freq_ast.patch_size,
            self.freq_ast.patch_stride,
        )
        print(
            "Time Mamba enabled:",
            self.use_time_mamba,
        )
        print(
            "Frequency Attention enabled:",
            self.use_freq_attention,
        )
        print(
            f"Total parameters: "
            f"{total_parameters / 1e6:.3f} M"
        )
        print(
            f"Trainable parameters: "
            f"{trainable_parameters / 1e6:.3f} M"
        )
        print(
            "===========================================\n"
        )

    def forward(
        self,
        x: torch.Tensor,
        y=None,
        patch_mix: bool = False,
        time_domain: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            x:
                [B,1,798,128]

        Returns:
            fused_feature:
                [B,256]
        """
        if patch_mix:
            raise NotImplementedError(
                "第一版DualAxisAST先使用CE训练，"
                "暂未实现双分支Patch-Mix。"
            )

        if x.ndim == 3:
            x = x.unsqueeze(1)

        if x.ndim != 4:
            raise ValueError(
                f"输入应为[B,1,T,F]，实际为{tuple(x.shape)}"
            )

        batch_size = x.size(0)

        # ==================================================
        # 时间分支
        # ==================================================
        time_tokens, time_f, time_t = (
            self.time_ast(x)
        )

        # [B,F*T,768] -> [B,F,T,768]
        time_tokens = time_tokens.reshape(
            batch_size,
            time_f,
            time_t,
            -1,
        )

        # 沿频率轴聚合，保留时间序列
        # [B,7,79,768] -> [B,79,768]
        time_tokens = time_tokens.mean(dim=1)

        # [B,79,768] -> [B,79,256]
        time_tokens = self.time_projection(
            time_tokens
        )

        # [B,79,256]
        time_tokens = self.time_mamba(
            time_tokens
        )

        # [B,79,256] -> [B,256]
        time_feature = time_tokens.mean(dim=1)

        # ==================================================
        # 频率分支
        # ==================================================
        freq_tokens, freq_f, freq_t = (
            self.freq_ast(x)
        )

        # [B,F*T,768] -> [B,F,T,768]
        freq_tokens = freq_tokens.reshape(
            batch_size,
            freq_f,
            freq_t,
            -1,
        )

        # 沿时间轴聚合，保留频率序列
        # [B,15,39,768] -> [B,15,768]
        freq_tokens = freq_tokens.mean(dim=2)

        # [B,15,768] -> [B,15,256]
        freq_tokens = self.freq_projection(
            freq_tokens
        )

        # [B,15,256]
        freq_tokens = self.freq_attention(
            freq_tokens
        )

        # [B,15,256] -> [B,256]
        freq_feature = freq_tokens.mean(dim=1)

        # ==================================================
        # 门控融合
        # ==================================================
        fused_feature = self.fusion(
            time_feature=time_feature,
            freq_feature=freq_feature,
        )

        return fused_feature


if __name__ == "__main__":
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    model = DualAxisAST(
        label_dim=4,
        input_fdim=128,
        input_tdim=798,
        imagenet_pretrain=True,
        audioset_pretrain=True,
        ast_depth=6,
        branch_dim=256,
        time_mamba_layers=2,
        freq_attention_layers=2,
        freq_attention_heads=8,
        dropout=0.1,
        verbose=True,
    ).to(device)

    model.eval()

    x = torch.randn(
        1,
        1,
        798,
        128,
        device=device,
    )

    with torch.no_grad():
        output = model(x)

    print("Input shape :", tuple(x.shape))
    print("Output shape:", tuple(output.shape))

    print(
        "Time grid:",
        (
            model.time_ast.f_patch_num,
            model.time_ast.t_patch_num,
        ),
    )

    print(
        "Frequency grid:",
        (
            model.freq_ast.f_patch_num,
            model.freq_ast.t_patch_num,
        ),
    )

    # 两个分支初始Block权重应相同
    time_weight = (
        model.time_ast.blocks[0]
        .attn.qkv.weight
    )

    freq_weight = (
        model.freq_ast.blocks[0]
        .attn.qkv.weight
    )

    print(
        "Initial AST weights equal:",
        bool(torch.allclose(
            time_weight,
            freq_weight,
        )),
    )

    # 但参数内存地址必须不同，证明不共享参数
    print(
        "AST parameters independent:",
        time_weight.data_ptr()
        != freq_weight.data_ptr(),
    )

    assert output.shape == (1, 256)
    assert torch.isfinite(output).all()

    assert torch.allclose(
        time_weight,
        freq_weight,
    )

    assert (
        time_weight.data_ptr()
        != freq_weight.data_ptr()
    )

    print("DualAxisAST forward test passed.")
