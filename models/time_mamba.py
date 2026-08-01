import torch
import torch.nn as nn

try:
    from mamba_ssm import Mamba
except ImportError as exc:
    raise ImportError(
        "无法导入 mamba_ssm，请确认当前处于 patchmix 环境。"
    ) from exc


class BiMambaBlock(nn.Module):
    """
    双向 Mamba 模块。

    输入:
        x: [B, L, D]

    输出:
        x: [B, L, D]

    其中:
        B = batch size
        L = 时间 Token 数量
        D = 特征维度
    """

    def __init__(
        self,
        d_model: int = 256,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
        ffn_ratio: int = 4,
    ):
        super().__init__()

        self.d_model = d_model

        # 第一层归一化：用于双向 Mamba
        self.norm1 = nn.LayerNorm(d_model)

        # 正向时间建模
        self.forward_mamba = Mamba(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )

        # 反向时间建模
        self.backward_mamba = Mamba(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )

        self.mamba_dropout = nn.Dropout(dropout)

        # 第二层归一化：用于 FFN
        self.norm2 = nn.LayerNorm(d_model)

        hidden_dim = d_model * ffn_ratio

        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, L, D]

        Returns:
            output: [B, L, D]
        """
        if x.ndim != 3:
            raise ValueError(
                f"BiMambaBlock 输入应为 [B,L,D]，"
                f"实际得到 {tuple(x.shape)}"
            )

        if x.size(-1) != self.d_model:
            raise ValueError(
                f"输入特征维度应为 {self.d_model}，"
                f"实际得到 {x.size(-1)}"
            )

        # --------------------------------------------------
        # 1. 双向 Mamba
        # --------------------------------------------------
        residual = x
        x_norm = self.norm1(x)

        # 正向序列
        forward_output = self.forward_mamba(x_norm)

        # 反转时间轴
        backward_input = torch.flip(
            x_norm,
            dims=[1],
        )

        # 在反向序列上进行 Mamba 建模
        backward_output = self.backward_mamba(
            backward_input
        )

        # 恢复原始时间顺序
        backward_output = torch.flip(
            backward_output,
            dims=[1],
        )

        # 双向特征融合
        bidirectional_output = 0.5 * (
            forward_output + backward_output
        )

        # 残差连接
        x = residual + self.mamba_dropout(
            bidirectional_output
        )

        # --------------------------------------------------
        # 2. 前馈网络
        # --------------------------------------------------
        x = x + self.ffn(
            self.norm2(x)
        )

        return x


class TimeMambaEncoder(nn.Module):
    """
    多层双向 Mamba 时间编码器。

    默认两层：
        BiMambaBlock × 2
    """

    def __init__(
        self,
        d_model: int = 256,
        num_layers: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
        ffn_ratio: int = 4,
    ):
        super().__init__()

        if num_layers < 1:
            raise ValueError(
                f"num_layers 必须大于等于1，实际为 {num_layers}"
            )

        self.d_model = d_model
        self.num_layers = num_layers

        self.layers = nn.ModuleList([
            BiMambaBlock(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                dropout=dropout,
                ffn_ratio=ffn_ratio,
            )
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, L, D]

        Returns:
            output: [B, L, D]
        """
        for layer in self.layers:
            x = layer(x)

        return self.final_norm(x)


if __name__ == "__main__":
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = TimeMambaEncoder(
        d_model=256,
        num_layers=2,
        d_state=16,
        d_conv=4,
        expand=2,
        dropout=0.1,
    ).to(device)

    x = torch.randn(
        2,
        79,
        256,
        device=device,
    )

    output = model(x)

    print("Device:", device)
    print("Input shape :", tuple(x.shape))
    print("Output shape:", tuple(output.shape))

    total_params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_params = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(
        f"Total parameters: "
        f"{total_params / 1e6:.3f} M"
    )
    print(
        f"Trainable parameters: "
        f"{trainable_params / 1e6:.3f} M"
    )

    assert output.shape == x.shape
    assert torch.isfinite(output).all()

    print("TimeMambaEncoder test passed.")
