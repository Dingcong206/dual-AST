import torch
import torch.nn as nn

from models.dual_axis_ast import (
    ASTModel,
    ShallowASTBranch,
)


class TimeOnlyAST(nn.Module):
    def __init__(
        self,
        label_dim=4,
        input_fdim=128,
        input_tdim=798,
        imagenet_pretrain=True,
        audioset_pretrain=True,
        ast_depth=6,
        branch_dim=256,
        dropout=0.1,
        verbose=True,
        **kwargs,
    ):
        super().__init__()

        self.ast_depth = ast_depth
        self.branch_dim = branch_dim
        self.patch_size = (32, 16)
        self.patch_stride = (16, 10)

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

        source_grid_size = source_ast.get_shape(
            fstride=10,
            tstride=10,
            input_fdim=input_fdim,
            input_tdim=input_tdim,
        )

        self.time_ast = ShallowASTBranch(
            source_ast=source_ast,
            source_grid_size=source_grid_size,
            input_fdim=input_fdim,
            input_tdim=input_tdim,
            patch_size=self.patch_size,
            patch_stride=self.patch_stride,
            depth=ast_depth,
            branch_name="time_ast",
        )

        del source_ast

        embed_dim = self.time_ast.embed_dim

        self.time_projection = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, branch_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.output_norm = nn.LayerNorm(branch_dim)
        self.final_feat_dim = branch_dim

    def forward(
        self,
        x,
        y=None,
        patch_mix=False,
        time_domain=False,
    ):
        if patch_mix:
            raise NotImplementedError(
                "TimeOnlyAST不使用模型内部Patch-Mix。"
            )

        if x.ndim == 3:
            x = x.unsqueeze(1)

        if x.ndim != 4:
            raise ValueError(
                f"输入应为[B,1,T,F]，实际为{tuple(x.shape)}"
            )

        batch_size = x.size(0)

        time_tokens, time_f, time_t = self.time_ast(x)

        time_tokens = time_tokens.reshape(
            batch_size,
            time_f,
            time_t,
            -1,
        )

        time_tokens = time_tokens.mean(dim=1)

        time_tokens = self.time_projection(
            time_tokens
        )

        time_feature = time_tokens.mean(dim=1)

        return self.output_norm(time_feature)


if __name__ == "__main__":
    model = TimeOnlyAST(
        imagenet_pretrain=True,
        audioset_pretrain=True,
        verbose=False,
    )

    x = torch.randn(2, 1, 798, 128)

    with torch.no_grad():
        output = model(x)

    print("Patch:", model.patch_size)
    print("Stride:", model.patch_stride)
    print(
        "Grid:",
        (
            model.time_ast.f_patch_num,
            model.time_ast.t_patch_num,
        ),
    )
    print("Tokens:", model.time_ast.num_patches)
    print("Output:", tuple(output.shape))
