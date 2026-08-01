import torch
import torch.nn as nn


class FrequencyAttentionBlock(nn.Module):
    """
    单层频率维 Transformer Attention。

    输入:
        x: [B, F, D]

    输出:
        x: [B, F, D]

    其中:
        B = batch size
        F = 频率 Token 数
        D = 特征维度
    """

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()

        if d_model % nhead != 0:
            raise ValueError(
                f"d_model={d_model} 必须能被 nhead={nhead} 整除"
            )

        self.d_model = d_model

        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask=None,
    ) -> torch.Tensor:
        """
        Args:
            x:
                [B, F, D]

            src_key_padding_mask:
                可选，[B, F]
                True 表示该 Token 被屏蔽

        Returns:
            [B, F, D]
        """
        if x.ndim != 3:
            raise ValueError(
                f"输入应为 [B,F,D]，实际为 {tuple(x.shape)}"
            )

        if x.size(-1) != self.d_model:
            raise ValueError(
                f"输入特征维度应为 {self.d_model}，"
                f"实际为 {x.size(-1)}"
            )

        return self.encoder_layer(
            x,
            src_key_padding_mask=src_key_padding_mask,
        )


class FrequencyAttentionEncoder(nn.Module):
    """
    多层频率 Attention 编码器。

    默认配置:
        Transformer Encoder × 2
        d_model = 256
        nhead = 8
    """

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 2,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()

        if num_layers < 1:
            raise ValueError(
                f"num_layers 必须大于等于1，实际为 {num_layers}"
            )

        self.d_model = d_model
        self.num_layers = num_layers

        self.layers = nn.ModuleList([
            FrequencyAttentionBlock(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask=None,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, F, D]

        Returns:
            x: [B, F, D]
        """
        for layer in self.layers:
            x = layer(
                x,
                src_key_padding_mask=src_key_padding_mask,
            )

        return self.final_norm(x)


if __name__ == "__main__":
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = FrequencyAttentionEncoder(
        d_model=256,
        nhead=8,
        num_layers=2,
        dim_feedforward=1024,
        dropout=0.1,
    ).to(device)

    # 频率分支预计保留15个频率Token
    x = torch.randn(
        2,
        15,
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

    print("FrequencyAttentionEncoder test passed.")
