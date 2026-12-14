def count_mlp_parameters(layer_sizes, use_bias=True):
    total = 0
    for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
        weights = n_in * n_out
        biases = n_out if use_bias else 0
        total += weights + biases
    return total

print(count_mlp_parameters([4, 3, 2]))          # 23
print(count_mlp_parameters([784, 128, 64, 10])) # 109386
