import torch
import math

def local_2d_connection(H, H_bias, FAN_IN_H, GLOBAL_FAN_IN_H):
    """
    Generate a local connection matrix for a given set of parameters.

    Args:
        H (int): The number of H in the population.
        H_bias (float): The bias term for the H units.
        FAN_IN_H (int): The number of global H each H receives.
        GLOBAL_FAN_IN_H (int): The number of global H in all populations.

    Returns:
        torch.Tensor: A tensor representing the local connection matrix.
    """
    width = int(math.sqrt(GLOBAL_FAN_IN_H))
    height = int(GLOBAL_FAN_IN_H / width)

    fanin_width = int(math.sqrt(FAN_IN_H))
    fanin_height = int(FAN_IN_H / fanin_width)

    fanin_index = torch.zeros((H, FAN_IN_H), dtype=torch.int32)

    for i in range(H):
        x_base = (i + H_bias) % width
        y_base = (i + H_bias) // width
        indices = torch.arange(FAN_IN_H, dtype=torch.int32)
        x_offset = indices % fanin_width
        y_offset = indices // fanin_width
        x_values = (x_offset + x_base) % width
        y_values = (y_offset + y_base) % height
        fanin_index[i, :] = y_values * width + x_values

    return fanin_index

if __name__ == "__main__":
    H = 1024
    H_bias = 0
    FAN_IN_H = 100
    GLOBAL_FAN_IN_H = 1024
    fanin_index = local_2d_connection(H, H_bias, FAN_IN_H, GLOBAL_FAN_IN_H)
    print(fanin_index)

    import utils.fanin_reorder as fanin_reorder
    print(fanin_reorder.RAC(fanin_index))
    reordered = fanin_reorder.fanin_reorder(fanin_index)
    print(reordered)
    print(fanin_reorder.RAC(reordered))