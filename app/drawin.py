"""穿综上机单：把窗口样片排进有限综框，求改格数最少的穿综方案。

问题
====
样片是 rows × cols 的 0/1 网格（rows ≤ 12 纬、cols ≤ 10 经）。
每根经线（列）穿一片综框；同一片框上的经线每纬同起同落——
即同一框的所有列，每一纬的目标值都等于该框该纬的提综值。
织工可指定：可用综框数（≤ 4）、若干经线已穿的框号、必须保留的格。
目标：不动保留格，使样片内需要改动的格数最少；无解时明确报告原因。

求解
====
列数 ≤ 10，先按列子集预处理“同一框”的分组成本：组 S 确定后，每纬的
提综值逐行独立取优——若 S 中保留格限定了该纬值则必须取该值（同一纬
两个保留格要求不同值则此分组不可行），否则取改格较少的一侧（平局取 0，
保证结果确定）。随后按框做子集 DP（O(frames · 3^cols)）：已穿框号
通过对每框预置必含列集合实现，自由列枚举子集分配到各框，未使用的框
允许为空。回溯得到每框列组，再推出每片框每纬的提综序列与逐格改动清单。
"""

MAX_SAMPLE_ROWS = 12   # 样片最多 12 纬
MAX_SAMPLE_COLS = 10   # 样片最多 10 经
MAX_FRAMES = 4         # 可用综框最多 4 片

INF = float("inf")


class DrawinError(ValueError):
    """排单参数错误。"""


def _validate(grid, frames, assignments, pinned):
    if not isinstance(grid, list) or not grid:
        raise DrawinError("样片不能为空")
    if len(grid) > MAX_SAMPLE_ROWS:
        raise DrawinError(f"样片最多 {MAX_SAMPLE_ROWS} 纬，当前 {len(grid)}")
    cols = len(grid[0]) if isinstance(grid[0], list) else 0
    if cols == 0:
        raise DrawinError("样片不能为空")
    if cols > MAX_SAMPLE_COLS:
        raise DrawinError(f"样片最多 {MAX_SAMPLE_COLS} 经，当前 {cols}")
    clean = []
    for row in grid:
        if not isinstance(row, list) or len(row) != cols:
            raise DrawinError("样片每行长度必须一致")
        for v in row:
            if v not in (0, 1):
                raise DrawinError("样片格值只能是 0 或 1")
        clean.append([1 if v else 0 for v in row])
    rows = len(clean)

    if isinstance(frames, bool) or not isinstance(frames, int) \
            or not 1 <= frames <= MAX_FRAMES:
        raise DrawinError(f"综框数必须是 1..{MAX_FRAMES} 的整数")

    fixed = {}
    for col, fr in (assignments or {}).items():
        try:
            col = int(col)
            fr = int(fr)
        except (TypeError, ValueError):
            raise DrawinError("已穿框号格式非法") from None
        if not 0 <= col < cols:
            raise DrawinError(f"经线列号 {col} 超出样片范围")
        if not 0 <= fr < frames:
            raise DrawinError(f"框号 {fr} 超出可用综框数 {frames}")
        fixed[col] = fr

    keep = set()
    for item in (pinned or []):
        try:
            r, c = int(item[0]), int(item[1])
        except (TypeError, ValueError, IndexError, KeyError):
            raise DrawinError("保留格坐标格式非法") from None
        if not (0 <= r < rows and 0 <= c < cols):
            raise DrawinError(f"保留格 ({r}, {c}) 超出样片范围")
        keep.add((r, c))

    return clean, rows, cols, frames, fixed, keep


def solve(grid, frames, assignments=None, pinned=None):
    """求最少改格的穿综方案。

    参数
    ----
    grid:  rows×cols 的 0/1 样片（当前布面值）。
    frames: 可用综框数 1..4。
    assignments: ``{样片列号: 框号(0 基)}``，已穿经线，必须保留其框号。
    pinned: 可迭代的 ``(样片行号, 样片列号)``，这些格的当前值必须保留。

    返回
    ----
    有解::

        {"feasible": True,
         "assignment": [每列的框号],          # 长度 cols，0 基
         "lifts": [[每纬提综值] 或 None, ...], # 长度 frames；空框为 None
         "changes": [{"r","c","from","to"}],  # 样片相对坐标的改格清单
         "change_count": int}

    无解::

        {"feasible": False, "reason": str}
    """
    grid, rows, cols, frames, fixed, keep = _validate(
        grid, frames, assignments, pinned
    )

    # 行/列位图：rowbits[r] 第 c 位 = grid[r][c]；
    # keepmask[r] 第 c 位 = (r,c) 是保留格；keepval[r] 第 c 位 = 保留格值为 1。
    rowbits = [0] * rows
    keepmask = [0] * rows
    keepval = [0] * rows
    for r in range(rows):
        for c in range(cols):
            if grid[r][c]:
                rowbits[r] |= 1 << c
            if (r, c) in keep:
                keepmask[r] |= 1 << c
                if grid[r][c]:
                    keepval[r] |= 1 << c

    # ---- 每个列子集作为“同一框”的分组成本与该框提综序列 ----
    n_sub = 1 << cols
    cost = [INF] * n_sub
    lifts_of = [0] * n_sub   # lifts_of[S] 第 r 位 = 组 S 第 r 纬的提综值
    cost[0] = 0
    for subset in range(1, n_sub):
        total = 0
        lifts = 0
        feasible = True
        for r in range(rows):
            locked = keepmask[r] & subset        # 组内该纬的保留格（列位图）
            free = subset & ~locked              # 组内该纬的非保留格
            ones = (rowbits[r] & free).bit_count()
            zeros = free.bit_count() - ones
            if locked:
                must_one = keepval[r] & locked
                if must_one and must_one != locked:
                    # 同一纬上的两个保留格要求该框既提又落，同框不可能
                    feasible = False
                    break
                if must_one:
                    lifts |= 1 << r              # 保留格定为 1：翻自由格中的 0
                    total += zeros
                else:
                    total += ones                # 保留格定为 0：翻自由格中的 1
            elif zeros < ones:
                # 无约束：提 1 需改 zeros 格，落 0 需改 ones 格；平局取 0
                lifts |= 1 << r
                total += zeros
            else:
                total += ones
        if feasible:
            cost[subset] = total
            lifts_of[subset] = lifts

    # ---- 按框子集 DP：已穿框号 => 每框预置必含列集合 preset[f] ----
    preset = [0] * frames
    for c, f in fixed.items():
        preset[f] |= 1 << c
    free_all = 0
    for c in range(cols):
        if c not in fixed:
            free_all |= 1 << c

    # dp[f][mask]：前 f 片框（框 0..f-1）已覆盖自由列子集 mask 的最小成本。
    # 第 f 片框的列组 = preset[f] | sub，其中 sub 是剩余自由列的任意子集。
    dp = [[INF] * n_sub for _ in range(frames + 1)]
    parent = [[None] * n_sub for _ in range(frames + 1)]
    dp[0][0] = 0
    for f in range(frames):
        base = preset[f]
        if cost[base] == INF:
            continue  # 该框已穿经线自身的保留格冲突，任何分组都不可行
        for mask in range(n_sub):
            cur = dp[f][mask]
            if cur == INF:
                continue
            remain = free_all & ~mask
            sub = remain
            while True:  # 枚举 remain 的全部子集（含空集：该框只含固定列或为空）
                group = base | sub
                group_cost = cost[group]
                if group_cost != INF:
                    new_cost = cur + group_cost
                    new_mask = mask | sub
                    if new_cost < dp[f + 1][new_mask]:
                        dp[f + 1][new_mask] = new_cost
                        parent[f + 1][new_mask] = (mask, sub)
                if sub == 0:
                    break
                sub = (sub - 1) & remain

    if dp[frames][free_all] == INF:
        if any(cost[preset[f]] == INF for f in range(frames)):
            reason = "已穿同一片框的经线在同一纬被要求保留不同的值，无法排单"
        else:
            reason = "可用综框数不足以把保留值冲突的经线分到不同的框，无法排单"
        return {"feasible": False, "reason": reason}

    # ---- 回溯每框列组 ----
    groups = [0] * frames
    mask = free_all
    for f in range(frames, 0, -1):
        prev_mask, sub = parent[f][mask]
        groups[f - 1] = preset[f - 1] | sub
        mask = prev_mask

    # ---- 每根经线穿哪片框 ----
    assignment = [None] * cols
    for f in range(frames):
        group = groups[f]
        for c in range(cols):
            if group >> c & 1:
                assignment[c] = f

    # ---- 每片框每纬提哪些（值）；空框记 None ----
    lifts = []
    for f in range(frames):
        group = groups[f]
        if group:
            bits = lifts_of[group]
            lifts.append([(bits >> r) & 1 for r in range(rows)])
        else:
            lifts.append(None)

    # ---- 要改的格：样片现值与所属框该纬提综值不一致者 ----
    changes = []
    for f in range(frames):
        group = groups[f]
        if not group:
            continue
        bits = lifts_of[group]
        for c in range(cols):
            if not (group >> c & 1):
                continue
            for r in range(rows):
                want = (bits >> r) & 1
                if grid[r][c] != want:
                    changes.append({
                        "r": r,
                        "c": c,
                        "from": grid[r][c],
                        "to": want,
                    })

    return {
        "feasible": True,
        "assignment": assignment,
        "lifts": lifts,
        "changes": changes,
        "change_count": len(changes),
    }
