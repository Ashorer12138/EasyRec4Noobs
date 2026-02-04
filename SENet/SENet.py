import torch
import torch.nn as nn
import torch.nn.functional as F


class SENet(nn.Module):
    def __init__(self,
                 num_fields,
                 num_squeeze_group,
                 reduction_ratio):
        super(SENet, self).__init__()
        self.num_fields = num_fields
        self.num_squeeze_group = num_squeeze_group
        self.reduction_ratio = reduction_ratio
        self.z_dim = self.num_fields * self.num_squeeze_group * 2
        self.reduction_size = max(1, self.z_dim // self.reduction_ratio)
        self.reduce_layer = nn.Linear(self.z_dim, self.reduction_size)
        self.excite_layer = None

    def forward(self, inputs):
        g = self.num_squeeze_group
        squeezed = []
        emb_size = 0
        # 1. Squeeze
        for emb in inputs:
            batch_size, total_emb_dim = emb.shape
            emb_size += total_emb_dim
            reshaped_emb = emb.view(batch_size, g, -1)
            squeezed.append(torch.max(reshaped_emb, dim=-1)[0])
            squeezed.append(torch.mean(reshaped_emb, dim=-1))
        z = torch.cat(squeezed, dim=1)
        # 2. Reduction(ReLU 激活)
        reduced = F.relu(self.reduce_layer(z))
        # 3. Excitation (映射回原始 emb_size)
        if self.excite_layer is None:
            self.excite_layer = nn.Linear(self.reduction_size, emb_size)
            nn.init.xavier_normal_(self.excite_layer.weight)
        excited_weights = self.excite_layer(reduced)
        # 4. Re-weight
        concat_inputs = torch.cat(inputs, dim=-1)
        output = concat_inputs * excited_weights
        return output