import numpy as np


def makeTable(Pop):
    """
    将种群中所有个体的任务分配信息汇总成一张大表

    参数:
    Pop: 列表，每个元素是一个字典，包含 'Task' (任务分配列表) 和 'Centre' (坐标库)

    返回:
    Table: numpy array, 形状为 (N_total_tasks, 3)
           每一行包含: [X坐标, Y坐标, UUV编号]
    """

    table_rows = []

    # 1. 第一层循环：遍历每一个个体
    for i in range(len(Pop)):
        # 获取当前个体的任务分配和中心点数据
        # 假设 Pop[i]['Task'] 是一个列表的列表 (List of Lists)
        # 假设 Pop[i]['Centre'] 是一个 numpy array (N_centers, 2)
        tasks = Pop[i]['Task']
        centres = Pop[i]['Centre']

        # 2. 第二层循环：遍历每一个 UUV
        for j in range(len(tasks)):
            uuv_tasks = tasks[j]

            # 3. 第三层循环：遍历该 UUV 分配到的每一个任务
            for num in uuv_tasks:
                # num 是任务点的索引 (0-based)

                # 获取坐标
                # centres[num, 0] 是 X 坐标
                # centres[num, 1] 是 Y 坐标
                cx = centres[num, 0]
                cy = centres[num, 1]

                # 记录数据: [X坐标, Y坐标, UUV编号]
                # 这里 j 是 UUV 的索引 (0, 1, 2...)
                table_rows.append([cx, cy, j])

    # 将结果转换为 numpy 数组
    if len(table_rows) > 0:
        Table = np.array(table_rows)
    else:
        Table = np.empty((0, 3))

    return Table