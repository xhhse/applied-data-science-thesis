#!/usr/bin/env python3
import torch
from torch import nn
from einops.layers.torch import Rearrange
from terminal_colors import BColors
from einops import repeat
import torch.nn.functional as F
import numpy as np

class LogisticRegression(torch.nn.Module):
    def __init__(self, n_inputs, n_outputs, classifier='unpooled', dimensions = None):
        super().__init__()
        # final_conv = nn.Conv2d(n_inputs, n_outputs, kernel_size=1)
        # self.classifier = nn.Sequential(
        #     nn.Dropout(p=0.5),
        #     final_conv,
        #     nn.ReLU(inplace=True),
        #     nn.AvgPool2d(n_inputs)
        # )
        self.classifier = classifier
        self.flatten = Rearrange('N C D -> N (C D)')
        if classifier=='unpooled':
            n_inputs = 196*n_inputs
        if dimensions:
            self.linear = nn.Sequential(
                    torch.nn.Linear(n_inputs, dimensions),
                    nn.GELU(),
                    torch.nn.Linear(dimensions, n_outputs))
        else:
            self.linear = torch.nn.Linear(n_inputs, n_outputs)
        # self.n_outputs = n_outputs

    def forward(self, x):
        # x = self.classifier(x)
        if self.classifier == 'gap':
            x = torch.mean(x, dim=list(range(1, x.ndim - 1)))
            # print(x.shape)
            # x = torch.mean(x.view(x.size(0), x.size(1), -1), dim=2)
        elif self.classifier == 'token':
            x = x[:,0]
            # x = self.flatten(x)
        elif self.classifier == 'unpooled':
            # print(x.size())
            x = self.flatten(x)
        else:
            pass
        x = self.linear(x)
        # x = nn.functional.softmax(self.linear(x), 1)
        # x = torch.sigmoid(self.linear(x))
        # x = F.adaptive_avg_pool2d(torch.unsqueeze(x,1), (1, 1))
        return x # nn.functional.one_hot(x, num_classes=self.n_outputs)


class PatchEmbeddingLayer(nn.Module):
    '''
    Image to patch embedding
    Args:
        image_size: The size of images
        patch_size: The size of patches
        dimensions: The embedding dimensions
        dropout: Dropout rate
    '''
    def __init__(self, image_size, patch_size, dimensions, dropout):
        super().__init__()
        image_height, image_width, image_channels = image_size
        patch_height, patch_width = patch_size
        assert image_width/patch_width,\
                f'{BColors.FAIL} Image width {image_width} must be divisible by '\
                + f'patch width {patch_width}. {BColors.ENDC}'
        assert image_height/patch_height,\
                f'{BColors.FAIL} Image height {image_height} must be divisible by '\
                + f'patch height {patch_height}. {BColors.ENDC}'

        num_patches = (image_height//patch_height) * (image_width // patch_width)

        embedding_dims = image_channels * patch_height*patch_width
        self.patch_embeddings = nn.Sequential(
                Rearrange('N C (H P1) (W P2) -> N (H W) (P1 P2 C)',
                          P1= patch_height, P2=patch_width),
                nn.Linear(embedding_dims, dimensions),
                nn.LayerNorm(dimensions)
                )
        self.position = nn.Parameter(
                torch.rand(1, num_patches + 1, dimensions))
        self.class_token = nn.Parameter(
                torch.rand(1, 1, dimensions))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.patch_embeddings(x)
        num_in_batch, num_values, _ = x.shape
        # class_tokens = repeat(self.class_token, '1 1 d -> b 1 d', b=num_in_batch)
        # x = torch.cat((class_tokens, x), dim = 1)
        x += self.position[:, :(num_values)]
        x = self.dropout(x)
        return x


class MultiHeadSelfAttentionBlock(nn.Module):
    '''
    Args:
        dimensions: The embedding dimensions
        num_heads: Number of attention heads. Default value = 12
        attn_dropout: Dropout rate. Default value = 0.0
    '''
    def __init__(self,
                 dimensions,
                 num_heads = 12,
                 attn_dropout = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dimensions)
        self.multihead_attn = nn.MultiheadAttention(num_heads= num_heads,
                                               embed_dim=dimensions,
                                               dropout=attn_dropout,
                                               batch_first=True)

    def forward(self, x):
        x = self.norm(x)
        attn_output, _ = self.multihead_attn(x,x,x, need_weights=False)
        return attn_output # [:,1:]


class Perceptron(nn.Module):
    '''
    MLP
    Args:
        embedding_dims: The embedding dimensions
        size: The hidden size
        num_patches = (image_height//patch_height) * (image_width // patch_width)
        dropout: Dropout rate
    '''
    def __init__(self, embedding_dims, size, dropout):
        super().__init__()
        self.net = nn.Sequential(
                nn.LayerNorm(embedding_dims),
                nn.Linear(embedding_dims, size),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(size, embedding_dims),
                nn.Dropout(dropout)
                )
    def forward(self, x):
        return self.net(x)

from einops import rearrange, repeat
from einops.layers.torch import Rearrange

def zero_top_n(array):
    n=5
    output = torch.tensor([])
    input = array.detach().cpu()
    for ary in input:
        ary = ary.flatten()
        values, indices = torch.topk(ary, n)
        for k in range(n):
            ary[indices[k]]=0
        ary_reshape = torch.reshape(ary, (1, 197, 197))
        output = torch.cat((output, ary_reshape))
    output = output.unsqueeze(1).to('cuda')
    return output


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0., need_weights=True):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.need_weights = need_weights
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.zero_value = zero_top_n
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x, needs_weights=False):
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.attend(dots)
        attn = self.zero_value(attn)
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')

        if needs_weights == True:
            print('need weights')
            return self.to_out(out), attn
        else:
            print('do not')
            return self.to_out(out)

class TransformerBlock(nn.Module):
    '''
    Transformer block
    Args:
        dimensions: The embedding dimensions
        perceptron_drop: The dropout rate for the mlp
        attn_drop = The dropout rate for the attention layer
        hidden_size: The hidden size
        heads: Number of attention heads.
    '''
    def __init__(self,
                 dimensions = 768,
                 perceptron_drop = 0.1,
                 attn_drop = 0.0,
                 hidden_size = 3072,
                 heads = 12,
                 impl = 'PyTorch'):
        super().__init__()

        if impl == 'PyTorch':
            self.msa = MultiHeadSelfAttentionBlock(
                    dimensions=dimensions,
                    num_heads=heads,
                    attn_dropout=attn_drop)
        else:
            self.msa = Attention(
                    dim=dimensions,
                    heads=heads,
                    dropout=attn_drop,
                    need_weights=False
            )

        self.mlp = Perceptron(
                embedding_dims=dimensions,
                size=hidden_size,
                dropout=perceptron_drop)

    def forward(self, x):
        x = self.msa(x) + x
        # print(x.shape)
        x = self.mlp(x) + x
        # print(x.shape)
        return x

# class OneLayerTransformerClassifier(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.msa = MultiHeadSelfAttentionBlock(
#                 dimensions=dimensions,
#                 num_heads=heads,
#                 attn_dropout=attn_drop)
#         self.mlp = Perceptron(
#                 embedding_dims=dimensions,
#                 size=hidden_size,
#                 dropout=perceptron_drop)
#         image_height, image_width, _ = image_size
#         patch_height, patch_width = patch_size
#         num_patches = (image_height//patch_height) * (image_width // patch_width)
#         log_reg = LogisticRegression((num_patches + 1)*dimensions, num_classes)


#     def forward(x):
#         x = self.msa(x) + x
#         x = self.mlp(x) + x
#         x = self.log_reg()

class ViT(nn.Module):
    '''
    Vision Transformer
    Args:
        image_size: The size of images
        patch_size: The size of patches
        dimensions: The embedding dimensions
        depth: The number of encoders
        perceptron_drop: The dropout rate for mlp
        attn_drop: The dropout rate for attention layer
        emb_drop: The dropout rate for embedding
        hidden_size: Hidden size
        heads: The number of heads
        num_classes: The number of classes for the input images
    '''
    def __init__(self,
                 image_size,
                 patch_size,
                 dimensions,
                 depth,
                 perceptron_drop = 0.1,
                 attn_drop = 0.0,
                 emb_drop = 0.0,
                 hidden_size = 3072,
                 heads = 12,
                 num_classes = 10):
        super().__init__()

        self.patch = PatchEmbeddingLayer(image_size, patch_size, dimensions, emb_drop)

        repeated_layer = [TransformerBlock(
            dimensions = dimensions,
            perceptron_drop=perceptron_drop,
            attn_drop=attn_drop,
            hidden_size=hidden_size,
            heads=heads)
                          for _ in range(depth)]
        self.trans = nn.Sequential(*repeated_layer)
        # We need to do something when we have 0 layers of transformers.
        if depth == 0:
            self.trans = nn.Sequential(Perceptron(
                    embedding_dims=dimensions,
                    size=hidden_size,
                    dropout=perceptron_drop))

        self.classifier = LogisticRegression(dimensions, num_classes)
        # nn.Sequential(
                  # nn.LayerNorm(dimensions),
                  # nn.Linear(in_features=dimensions,
                  #           out_features=num_classes))

    def forward(self, x):
        x = self.patch(x)
        x = self.trans(x)
        # print(x.shape)
        x = self.classifier(x)
        # print(x.shape)
        return x

class TransformerBlock_embedding(nn.Module):
    '''
    Transformer block
    Args:
        dimensions: The embedding dimensions
        perceptron_drop: The dropout rate for the mlp
        attn_drop = The dropout rate for the attention layer
        hidden_size: The hidden size
        heads: Number of attention heads.
    '''
    def __init__(self,
                 dimensions = 768,
                 perceptron_drop = 0.1,
                 attn_drop = 0.0,
                 hidden_size = 3072,
                 heads = 12,
                 impl = 'PyTorch'):
        super().__init__()

        if impl == 'PyTorch':
            self.msa = MultiHeadSelfAttentionBlock(
                    dimensions=dimensions,
                    num_heads=heads,
                    attn_dropout=attn_drop)
        else:
            self.msa = Attention(
                    dim=dimensions,
                    heads=heads,
                    dropout=attn_drop,
                    need_weights=False
            )

        self.mlp = Perceptron(
                embedding_dims=dimensions,
                size=hidden_size,
                dropout=perceptron_drop)

    def forward(self, x):
        import numpy as np
        y = self.msa(x)
        community = torch.load('community.pth')
        x = y + x
        keep_id = 6
        remove_list = [0,2]# sum([list(community[i]) for i in range(len(community)) if i != keep_id], [])
        remove_list = [community[i] for i in remove_list]
        for i in remove_list:
            x[0, i, :] = 0
        x = self.mlp(x) + x
        torch.save(x, 'embedding.pth')
        print(x.shape)
        return x


class ViT_study(nn.Module):
    '''
    Vision Transformer
    Args:
        image_size: The size of images
        patch_size: The size of patches
        dimensions: The embedding dimensions
        depth: The number of encoders
        perceptron_drop: The dropout rate for mlp
        attn_drop: The dropout rate for attention layer
        emb_drop: The dropout rate for embedding
        hidden_size: Hidden size
        heads: The number of heads
        num_classes: The number of classes for the input images
    '''
    def __init__(self,
                 image_size,
                 patch_size,
                 dimensions,
                 depth,
                 perceptron_drop = 0.1,
                 attn_drop = 0.0,
                 emb_drop = 0.0,
                 hidden_size = 3072,
                 heads = 12,
                 num_classes = 10):
        super().__init__()

        self.patch = PatchEmbeddingLayer(image_size, patch_size, dimensions, emb_drop)

        repeated_layer = [TransformerBlock_embedding(
            dimensions = dimensions,
            perceptron_drop=perceptron_drop,
            attn_drop=attn_drop,
            hidden_size=hidden_size,
            heads=heads)
                          for _ in range(depth)]
        self.trans = nn.Sequential(*repeated_layer)
        # We need to do something when we have 0 layers of transformers.
        if depth == 0:
            self.trans = nn.Sequential(Perceptron(
                    embedding_dims=dimensions,
                    size=hidden_size,
                    dropout=perceptron_drop))

        self.classifier = LogisticRegression(dimensions, num_classes)
        # nn.Sequential(
                  # nn.LayerNorm(dimensions),
                  # nn.Linear(in_features=dimensions,
                  #           out_features=num_classes))

    def forward(self, x):
        x = self.patch(x)
        x = self.trans(x)
        x = self.classifier(x)
        return x



def get_one_layer_transformer(
                 image_size,
                 patch_size,
                 dimensions,
                 depth,
                 emb_drop = 0.0,
                 heads = 12,
                 num_classes = 10) -> nn.Sequential:
        image_height, image_width, _ = image_size
        patch_height, patch_width = patch_size

        num_patches = (image_height//patch_height) * (image_width // patch_width)
        patch = PatchEmbeddingLayer(image_size, patch_size, dimensions, emb_drop)
        log_reg = LogisticRegression((num_patches + 1)*dimensions, num_classes)
        # vit = ViT()
        if depth == 0:
            model = nn.Sequential(patch, log_reg)
        else:
            assert depth == 1,\
                    f'{BColors.FAIL} Only one layer of attention supported for now. '\
                    + f'{BColors.ENDC}'
            msa = MultiHeadSelfAttentionBlock(dimensions, num_heads=heads)
            model = nn.Sequential(patch, msa, log_reg)
        return model



def get_logreg_model(
                 image_size,
                 patch_size,
                 dimensions,
                 depth,
                 emb_drop = 0.0,
                 heads = 12,
                 num_classes = 10) -> nn.Sequential:
        image_height, image_width, _ = image_size
        patch_height, patch_width = patch_size

        num_patches = (image_height//patch_height) * (image_width // patch_width)
        patch = PatchEmbeddingLayer(image_size, patch_size, dimensions, emb_drop)
        log_reg = LogisticRegression((num_patches + 1)*dimensions, num_classes)
        msa = MultiHeadSelfAttentionBlock(dimensions, num_heads=heads)
        if depth == 0:
            model = nn.Sequential(patch, log_reg)
        else:
            assert depth == 1,\
                    f'{BColors.FAIL} Only one layer of attention supported for now. '\
                    + f'{BColors.ENDC}'
            model = nn.Sequential(patch, msa, log_reg)
        return model

