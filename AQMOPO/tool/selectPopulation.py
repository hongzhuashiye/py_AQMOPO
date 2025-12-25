import numpy as np
import random


def selectPopulation(Pop, F, d, rho, Params):
    """
    NSGA-III 环境选择：从混合种群中挑选出下一代个体

    参数:
    Pop: 列表，当前混合种群 (N+N)，每个元素是字典
    F: 列表的列表，分层结构 (F[0]是Rank1, F[1]是Rank2...)
    d: numpy array, 距离矩阵 (N_total x nZr)
    rho: numpy array, 每个参考点的当前关联计数
    Params: 字典, 包含 'nPop'

    返回:
    newpop: 列表, 选出的下一代种群 (大小为 nPop)
    """

    n_pop = Params['nPop']

    # 如果数量刚好 (极少情况)，直接返回
    if len(Pop) == n_pop:
        return Pop

    newpop = []
    last_front_indices = []  # 存储临界层的个体在 Pop 中的索引

    # 1. 第一阶段：整层录取 (Elitism)
    for i in range(len(F)):
        front = F[i]  # 这一层所有个体的索引列表

        if len(newpop) + len(front) <= n_pop:
            # 如果加上这一层还没满，全收
            for ind in front:
                newpop.append(Pop[ind])
        else:
            # 如果满了，这一层就是临界层 (Last Front)
            last_front_indices = list(front)  # 复制一份，因为我们要动态修改它
            break

    # 如果第一阶段已经填满了 (刚好凑够)，直接返回
    if len(newpop) >= n_pop:
        return newpop

    # 2. 第二阶段：基于参考点的选择 (Niche Preservation)

    # 我们需要修改 rho 来标记哪些点已经被处理过 (设为 inf)
    # 为了不影响外部传入的 rho (虽然通常不需要保留)，我们用 copy
    # 但原算法逻辑是累加计数，所以直接操作局部变量即可
    rho_local = rho.copy().astype(float)  # 转为 float 以便存储 inf

    while True:
        # 寻找小生境计数最小的参考点 (最冷门)
        # np.argmin 返回最小值的第一个索引
        j_min = np.argmin(rho_local)

        # 寻找临界层中属于该参考点的候选人
        candidates = []
        for ind in last_front_indices:
            # Pop[ind]['AssociatedRef'] 是 0-based 索引
            if Pop[ind]['AssociatedRef'] == j_min:
                candidates.append(ind)

        # --- Case 1: 这个参考点在临界层没人选 ---
        if len(candidates) == 0:
            # 把它设为无穷大，以后不再考虑选它
            rho_local[j_min] = np.inf
            continue

        # --- Case 2: 有候选人 ---
        member_ind = -1

        if rho_local[j_min] == 0:
            # 如果该方向目前是空的 (rho=0)，优先选离参考线最近的
            # 候选人到 j_min 的距离
            d_candidates = d[candidates, j_min]

            # 找到最小距离的索引 (相对于 candidates 列表)
            idx_in_candidates = np.argmin(d_candidates)
            member_ind = candidates[idx_in_candidates]
        else:
            # 如果该方向已经有人了，随机选一个
            member_ind = random.choice(candidates)

        # --- 录取操作 ---
        # 1. 加入新种群
        newpop.append(Pop[member_ind])

        # 2. 从临界层候选名单中移除 (防止重复被选)
        last_front_indices.remove(member_ind)

        # 3. 更新小生境计数
        rho_local[j_min] += 1

        # 4. 检查是否人满了
        if len(newpop) >= n_pop:
            break

    return newpop