import torch

def fanin_reorder(H_fanin_idx:torch.Tensor):
    """
    Docstring for fanin_reorder
    
    :param H_fanin_idx: the fanin index list of all HCUs, shape: (num_HCUs, num_of_fanin_HCU)
    :type H_fanin_idx: torch.Tensor
    :return: reordered H_fanin_idx
    :rtype: torch.Tensor
    """ 
    # 
    idx_row_map = {fanin_id: [[row_id, 1]] for row_id, fanin_id in enumerate(H_fanin_idx[0].tolist())}
    reordered_H_fanin_idx = torch.zeros_like(H_fanin_idx)
    reordered_H_fanin_idx[0] = H_fanin_idx[0]
    for h in range(1, len(H_fanin_idx)):
        reordered_H = [-1] * len(H_fanin_idx[h])
        remaining_list = []
        # assign fanin idx based on idx_row_map
        for idx in H_fanin_idx[h].tolist():
            if idx in idx_row_map:
                found = False
                for row_id, count in idx_row_map[idx]:
                    if reordered_H[row_id] == -1:
                        reordered_H[row_id] = idx
                        found = True
                        break
                if not found:
                    remaining_list.append(idx)
            else:
                remaining_list.append(idx)
        
        # fill in remaining fanin idx
        for i, idx in enumerate(reordered_H):
            if idx == -1:
                reordered_H[i] = remaining_list.pop(0)

        reordered_H_fanin_idx[h] = torch.tensor(reordered_H)

        # update idx_row_map
        for row_id, fanin_id in enumerate(reordered_H):
            if fanin_id in idx_row_map:
                found = False
                for entry in idx_row_map[fanin_id]:
                    if entry[0] == row_id:
                        entry[1] += 1
                        found = True
                        break
                if not found:
                    # new row id for this fanin_id
                    idx_row_map[fanin_id].append([row_id, 1])
                idx_row_map[fanin_id].sort(key=lambda x: x[1], reverse=True)
            else:
                # new row_id list for this fanin_id
                idx_row_map[fanin_id] = [[row_id, 1]]
    return reordered_H_fanin_idx


def RAC(H_fanin_idx:torch.Tensor):
    idx_row_map = {}
    for h in H_fanin_idx:
        for i, idx in enumerate(h.tolist()):
            if idx in idx_row_map:
                idx_row_map[idx].add(i)
            else:
                idx_row_map[idx] = {i}
    return sum([len(v) for v in idx_row_map.values()])

if __name__ == '__main__':
    H_fanin_idx = torch.tensor([[1, 2, 3, 4, 5], [2, 3, 4, 5, 6], [3, 4, 5, 6, 7], [4, 5, 6, 7, 8]])
    print("before reorder:")
    print(H_fanin_idx)
    reorder_H_fanin_idx = fanin_reorder(H_fanin_idx)
    print("after reorder:")
    print(reorder_H_fanin_idx)
    print("before RAC: {}".format(RAC(H_fanin_idx)))
    print("after RAC: {}".format(RAC(reorder_H_fanin_idx)))