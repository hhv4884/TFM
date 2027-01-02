import torch
import torch.nn as nn
import numpy as np
from collections import OrderedDict


class MLP(nn.Module):
    def __init__(
        self,
        layer_number,
        input_neurons,
        hidden_neurons,
        output_neurons,
    ):
        super(MLP, self).__init__()
        if layer_number < 1:
            raise ValueError("layer_number debe ser >= 1")
        if len(hidden_neurons) != layer_number:
            raise ValueError(
                "hidden_neurons debe tener una entrada por cada capa oculta"
            )
        capas_dict = OrderedDict()
        capas_dict["input_layer"] = nn.Linear(input_neurons, hidden_neurons[0])
        capas_dict["activation_layer_0"] = nn.Tanh()
        for i in range(1, layer_number):
            capas_dict[f"hidden_layer_{i}"] = nn.Linear(
                hidden_neurons[i - 1], hidden_neurons[i]
            )
            capas_dict[f"activation_layer_{i}"] = nn.Tanh()
        capas_dict["output_layer"] = nn.Linear(hidden_neurons[-1], output_neurons)
        self.net = nn.Sequential(capas_dict)
        self.layer_number = layer_number + 2
        self.input_neurons = input_neurons
        self.hidden_neurons = hidden_neurons
        self.output_neurons = output_neurons
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, mean=0.0, std=1.0)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        output = self.net(x)
        return output

    def extract_weights(self, tensor, origin_layer):
        edgelist = {}
        input_len = tensor.shape[1]
        output_len = tensor.shape[0]
        for x in range(output_len):
            for y in range(input_len):
                input_output_text = f"L{origin_layer}_{y} L{origin_layer+1}_{x}"
                edgelist[input_output_text] = tensor[x][y].item()
        return edgelist, input_len, output_len

    def extract_bias(self, tensor, origin_layer):
        biaslist = {}
        bias_len = tensor.shape[0]
        for i in range(bias_len):
            bias_text = f"L{origin_layer}_{i}"
            biaslist[bias_text] = tensor[i].item()
        return biaslist, bias_len

    def threshold_weight_forward(self, x, masks, bias_masks=None):
        linear_index = 0
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                weight = layer.weight.detach()
                bias = layer.bias.detach() if layer.bias is not None else None
                mask = masks[linear_index].to(
                    device=weight.device,
                    dtype=weight.dtype,
                )
                weight = weight * mask
                if bias is not None and bias_masks is not None:
                    bias_mask = bias_masks[linear_index].to(
                        device=bias.device,
                        dtype=bias.dtype,
                    )
                    bias = bias * bias_mask
                x = nn.functional.linear(x, weight, bias)
                linear_index += 1
            else:
                x = layer(x)
        return x
