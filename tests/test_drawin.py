"""穿综上机单测试：求解器手算用例、朴素枚举随机对拍、HTTP 排单/写回/过期拒绝。"""

import itertools
import random
import unittest

from app import create_app
from app.drawin import (
    MAX_FRAMES,
    MAX_SAMPLE_COLS,
    MAX_SAMPLE_ROWS,
    DrawinError,
    solve,
)


# ---------------------------------------------------------------------- #
# 朴素参照实现：枚举每列穿框，再逐框逐纬独立取最优提综值
# ---------------------------------------------------------------------- #
def brute_best(grid, frames, assignments=None, pinned=None):
    """返回最少改格数；无解返回 None。与 solve 独立实现，用于对拍。"""
    rows = len(grid)
    cols = len(grid[0])
    assignments = {int(c): f for c, f in (assignments or {}).items()}
    pinned = set(pinned or [])
    column_choices = []
    for c in range(cols):
        if c in assignments:
            column_choices.append([assignments[c]])
        else:
            column_choices.append(list(range(frames)))
    best = None
    for assign in itertools.product(*column_choices):
        total = 0
        feasible = True
        for f in range(frames):
            cols_f = [c for c in range(cols) if assign[c] == f]
            if not cols_f:
                continue
            for r in range(rows):
                pinned_vals = {
                    grid[r][c] for c in cols_f if (r, c) in pinned
                }
                if len(pinned_vals) > 1:
                    feasible = False
                    break
                if pinned_vals:
                    b = pinned_vals.pop()
                    total += sum(
                        1 for c in cols_f
                        if (r, c) not in pinned and grid[r][c] != b
                    )
                else:
                    free_vals = [
                        grid[r][c] for c in cols_f if (r, c) not in pinned
                    ]
                    total += min(free_vals.count(0), free_vals.count(1))
            if not feasible:
                break
        if feasible and (best is None or total < best):
            best = total
    return best


def assert_plan_valid(test, grid, frames, assignments, pinned, result):
    """校验方案本身满足全部硬约束。"""
    rows, cols = len(grid), len(grid[0])
    test.assertTrue(result["feasible"])
    test.assertEqual(len(result["assignment"]), cols)
    test.assertEqual(len(result["lifts"]), frames)
    # 已穿框号必须原样保留（assignments 的列键可能是 JSON 风格字符串）
    for c, f in (assignments or {}).items():
        test.assertEqual(result["assignment"][int(c)], f)
    # 改动清单与计数一致，且不碰保留格、from 与样片一致
    test.assertEqual(len(result["changes"]), result["change_count"])
    after = [row[:] for row in grid]
    for ch in result["changes"]:
        r, c = ch["r"], ch["c"]
        test.assertNotIn((r, c), set(pinned or []))
        test.assertEqual(ch["from"], grid[r][c])
        test.assertEqual(ch["to"], 1 - grid[r][c])
        after[r][c] = ch["to"]
    # 保留格值不变
    for r, c in (pinned or []):
        test.assertEqual(after[r][c], grid[r][c])
    # 同框经线每纬同值，且等于该框该纬提综值
    for r in range(rows):
        for c in range(cols):
            f = result["assignment"][c]
            lf = result["lifts"][f]
            test.assertIsNotNone(lf)
            test.assertEqual(after[r][c], lf[r])


class SolverHandTests(unittest.TestCase):
    def test_already_weavable_needs_zero_changes(self):
        # 两列各自恒定：列 0 全 1、列 1 全 0；给 2 框则 0 改格
        grid = [[1, 0] for _ in range(4)]
        res = solve(grid, 2)
        self.assertTrue(res["feasible"], res)
        self.assertEqual(res["change_count"], 0)
        assert_plan_valid(self, grid, 2, {}, [], res)

    def test_one_frame_chessboard_needs_every_other_cell(self):
        # 2×2 对角样片：只有 1 片框时四列？不，是两列必须同框，
        # 每纬 0/1 各一，平局取 0，每行改 1 格 => 共 2 格。
        grid = [[1, 0], [0, 1]]
        res = solve(grid, 1)
        self.assertTrue(res["feasible"])
        self.assertEqual(res["change_count"], 2)
        self.assertEqual(brute_best(grid, 1), 2)
        assert_plan_valid(self, grid, 1, {}, [], res)
        # 改后样片全 0，同框同起同落
        after = [row[:] for row in grid]
        for ch in res["changes"]:
            after[ch["r"]][ch["c"]] = ch["to"]
        self.assertEqual(after, [[0, 0], [0, 0]])

    def test_two_frames_chessboard_zero_changes(self):
        grid = [[1, 0], [0, 1]]
        res = solve(grid, 2)
        self.assertTrue(res["feasible"])
        self.assertEqual(res["change_count"], 0)
        # 两列各穿一框，提综序列正好还原样片
        assert_plan_valid(self, grid, 2, {}, [], res)

    def test_pinned_cell_is_kept(self):
        grid = [[1, 0], [0, 1]]
        # 保留 (0,0)=1：单框时第 0 纬必须提 1，改 (0,1) 0→1；
        # 第 1 纬无约束平局取 0，改 (1,1) 1→0。共 2 格，保留格不在清单。
        res = solve(grid, 1, pinned=[[0, 0]])
        self.assertTrue(res["feasible"])
        self.assertEqual(res["change_count"], 2)
        self.assertNotIn({"r": 0, "c": 0, "from": 1, "to": 0}, res["changes"])
        assert_plan_valid(self, grid, 1, {}, [(0, 0)], res)

    def test_pinned_conflict_same_frame_is_infeasible(self):
        grid = [[1, 0], [0, 1]]
        # 只有 1 框，第 0 纬两个保留格分别要求 1 和 0 -> 无解
        res = solve(grid, 1, pinned=[[0, 0], [0, 1]])
        self.assertFalse(res["feasible"])
        self.assertIn("保留", res["reason"])

    def test_pinned_conflict_separated_by_frames_is_feasible(self):
        grid = [[1, 0], [0, 1]]
        # 2 框且两列已穿不同框：同行保留值冲突也能分开
        res = solve(
            grid, 2,
            assignments={"0": 0, "1": 1},
            pinned=[[0, 0], [0, 1]],
        )
        self.assertTrue(res["feasible"], res)
        self.assertEqual(res["change_count"], 0)
        assert_plan_valid(
            self, grid, 2, {"0": 0, "1": 1}, [(0, 0), (0, 1)], res
        )

    def test_fixed_frame_assignments_respected_and_cost_optimal(self):
        # 三列向量互不相同；固定 c0->框0、c1->框0（同框），c2 自由
        grid = [[1, 1, 0], [0, 1, 1], [1, 0, 1]]
        fixed = {"0": 0, "1": 0}
        res = solve(grid, 2, assignments=fixed)
        self.assertTrue(res["feasible"])
        self.assertEqual(res["assignment"][0], 0)
        self.assertEqual(res["assignment"][1], 0)
        self.assertEqual(res["change_count"], brute_best(grid, 2, fixed, []))
        assert_plan_valid(self, grid, 2, fixed, [], res)

    def test_more_columns_than_frames_share_frames(self):
        # 10 经（上限）、1 框：所有列同框，逐纬多数表决
        rng = random.Random(7)
        grid = [[rng.randint(0, 1) for _ in range(MAX_SAMPLE_COLS)]
                for _ in range(MAX_SAMPLE_ROWS)]
        res = solve(grid, 1)
        self.assertTrue(res["feasible"])
        self.assertEqual(res["change_count"], brute_best(grid, 1))
        assert_plan_valid(self, grid, 1, {}, [], res)

    def test_all_frames_unused_are_none(self):
        grid = [[1, 0], [0, 1]]
        res = solve(grid, MAX_FRAMES)  # 4 框，只需 2 框
        self.assertTrue(res["feasible"])
        used = [f for f, lf in enumerate(res["lifts"]) if lf is not None]
        self.assertEqual(len(used), 2)
        self.assertEqual([lf is None for lf in res["lifts"]].count(True), 2)

    def test_validation_errors(self):
        with self.assertRaises(DrawinError):
            solve([[1] * (MAX_SAMPLE_COLS + 1)], 2)          # 经超 10
        with self.assertRaises(DrawinError):
            solve([[1]] * (MAX_SAMPLE_ROWS + 1), 2)           # 纬超 12
        with self.assertRaises(DrawinError):
            solve([[1, 2]], 2)                                # 非法格值
        with self.assertRaises(DrawinError):
            solve([[1, 0]], 0)                                # 框数 0
        with self.assertRaises(DrawinError):
            solve([[1, 0]], MAX_FRAMES + 1)                   # 框数超 4
        with self.assertRaises(DrawinError):
            solve([[1, 0]], 2, assignments={"5": 0})          # 列越界
        with self.assertRaises(DrawinError):
            solve([[1, 0]], 2, assignments={"0": 2})          # 框号越界
        with self.assertRaises(DrawinError):
            solve([[1, 0]], 2, pinned=[[2, 0]])               # 保留格越界
        with self.assertRaises(DrawinError):
            solve([], 2)                                      # 空样片


class SolverFuzzTests(unittest.TestCase):
    def test_random_samples_match_brute_force(self):
        rng = random.Random(20261201)
        for trial in range(400):
            rows = rng.randint(1, 5)
            cols = rng.randint(1, 6)
            frames = rng.randint(1, 3)
            grid = [[rng.randint(0, 1) for _ in range(cols)]
                    for _ in range(rows)]
            pinned = [
                (r, c)
                for r in range(rows) for c in range(cols)
                if rng.random() < 0.25
            ]
            assignments = {
                c: rng.randrange(frames)
                for c in range(cols) if rng.random() < 0.35
            }
            res = solve(grid, frames, assignments, pinned)
            best = brute_best(grid, frames, assignments, pinned)
            if best is None:
                self.assertFalse(res["feasible"], (trial, grid, pinned, assignments))
            else:
                self.assertTrue(res["feasible"], (trial, res.get("reason")))
                self.assertEqual(
                    res["change_count"], best,
                    f"trial {trial}: {res['change_count']} != {best}",
                )
                assert_plan_valid(
                    self, grid, frames, assignments, pinned, res
                )


class DrawinApiTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app()
        self.client = self.app.test_client()
        # 4×4 对角纹样平铺 2×2 => 4×4 布面，浮线上限 1
        resp = self.client.post("/api/fabric", json={
            "pattern": [[1, 0], [0, 1]],
            "rep_h": 2, "rep_w": 2, "max_float": 1,
        })
        self.assertEqual(resp.status_code, 200, resp.data)

    def plan(self, **over):
        body = {
            "r0": 0, "c0": 0, "rows": 2, "cols": 2,
            "frames": 2, "assignments": {}, "pinned": [],
        }
        body.update(over)
        return self.client.post("/api/drawin/plan", json=body)

    def test_plan_then_apply_writes_back_and_rechecks_floats(self):
        # 样片 [[1,0],[0,1]]，2 框 => 0 改格
        resp = self.plan()
        self.assertEqual(resp.status_code, 200, resp.data)
        plan = resp.get_json()
        self.assertTrue(plan["feasible"], plan)
        self.assertEqual(plan["change_count"], 0)

        # 0 改格也可确认：写回 0 格，浮线重查照常返回
        resp = self.client.post("/api/drawin/apply")
        self.assertEqual(resp.status_code, 200, resp.data)
        out = resp.get_json()
        self.assertEqual(out["applied"], [])
        self.assertIn("horizontal", out["segments"])

    def test_plan_one_frame_changes_and_apply(self):
        # 先在样片外 (3,3) 留一处试改，确认写回后必须保留
        flip = self.client.post("/api/cell/flip", json={"r": 3, "c": 3})
        self.assertEqual(flip.status_code, 200)
        self.assertTrue(flip.get_json()["edited"])

        resp = self.plan(frames=1)
        self.assertEqual(resp.status_code, 200, resp.data)
        plan = resp.get_json()
        self.assertTrue(plan["feasible"], plan)
        self.assertEqual(plan["change_count"], 2)
        # 两处改格都在样片内原坐标
        coords = sorted((a["r"], a["c"]) for a in plan["changes"])
        self.assertEqual(coords, [(0, 0), (1, 1)])

        resp = self.client.post("/api/drawin/apply")
        self.assertEqual(resp.status_code, 200, resp.data)
        out = resp.get_json()
        self.assertEqual(len(out["applied"]), 2)
        self.assertEqual(
            sorted((a["r"], a["c"], a["to"]) for a in out["applied"]),
            [(0, 0, 0), (1, 1, 0)],
        )
        # 改后布面：样片 2×2 全 0
        view = self.client.get("/api/view?r0=0&c0=0&rows=2&cols=2").get_json()
        self.assertEqual(view["cells"], [[0, 0], [0, 0]])
        # 按改后布面重查该处浮线：行 0 变为 0,0,1,0 => [0,2) 长度 2 > 上限 1
        h = out["segments"]["horizontal"]
        self.assertTrue(any(s["row"] == 0 and s["col_start"] == 0 and s["col_end"] == 1
                            and s["length"] == 2 for s in h), h)
        v = out["segments"]["vertical"]
        self.assertTrue(any(s["col"] == 0 and s["row_start"] == 0 and s["row_end"] == 1
                            and s["length"] == 2 for s in v), v)
        # 样片外的试改 (3,3) 原样保留
        snap = self.client.get("/api/fabric").get_json()["fabric"]
        self.assertIn({"r": 3, "c": 3, "value": 0}, snap["edits"])
        # 排单一次性：再次确认应提示没有待确认排单
        again = self.client.post("/api/drawin/apply")
        self.assertEqual(again.status_code, 400)
        self.assertIn("请先排单", again.get_json()["error"])

    def test_apply_rejected_when_sample_cell_changed(self):
        self.plan(frames=1)  # 清单要改 (0,0) 与 (1,1)
        # 排单后在样片内翻一格（(0,1)，不在清单里）
        r = self.client.post("/api/cell/flip", json={"r": 0, "c": 1})
        self.assertEqual(r.status_code, 200)
        # 确认必须被拒绝
        resp = self.client.post("/api/drawin/apply")
        self.assertEqual(resp.status_code, 400)
        err = resp.get_json()["error"]
        self.assertIn("重新排单", err)
        # 当前布面照旧：(0,1) 是刚翻的值，清单的改格没有写回
        view = self.client.get("/api/view?r0=0&c0=0&rows=2&cols=2").get_json()
        # 原样片 [[1,0],[0,1]]，(0,1) 翻成 1；(0,0)/(1,1) 仍为 1
        self.assertEqual(view["cells"], [[1, 1], [0, 1]])
        # 重新排单（反映新样片）后可以正常写回
        resp = self.plan(frames=1)
        self.assertTrue(resp.get_json()["feasible"])
        resp = self.client.post("/api/drawin/apply")
        self.assertEqual(resp.status_code, 200, resp.data)

    def test_apply_rejected_after_fabric_replaced(self):
        self.plan(frames=2)
        # 换一块布
        resp = self.client.post("/api/fabric", json={
            "pattern": [[1]], "rep_h": 3, "rep_w": 3, "max_float": 1,
        })
        self.assertEqual(resp.status_code, 200)
        resp = self.client.post("/api/drawin/apply")
        self.assertEqual(resp.status_code, 400)
        self.assertIn("布面已更换", resp.get_json()["error"])
        self.assertIn("重新排单", resp.get_json()["error"])
        # 新布面照旧（全 1）
        view = self.client.get("/api/view?r0=0&c0=0&rows=2&cols=2").get_json()
        self.assertEqual(view["cells"], [[1, 1], [1, 1]])

    def test_apply_allows_edits_outside_sample(self):
        self.plan(frames=2)  # 0 改格方案
        # 排单后改动样片外的格，不影响确认
        self.client.post("/api/cell/flip", json={"r": 3, "c": 3})
        resp = self.client.post("/api/drawin/apply")
        self.assertEqual(resp.status_code, 200, resp.data)
        snap = self.client.get("/api/fabric").get_json()["fabric"]
        self.assertIn({"r": 3, "c": 3, "value": 0}, snap["edits"])

    def test_infeasible_plan_reports_and_apply_refused(self):
        resp = self.plan(frames=1, pinned=[[0, 0], [0, 1]])
        self.assertEqual(resp.status_code, 200)
        plan = resp.get_json()
        self.assertFalse(plan["feasible"])
        self.assertTrue(plan["reason"])
        # 无解排单不能写回
        resp = self.client.post("/api/drawin/apply")
        self.assertEqual(resp.status_code, 400)
        self.assertIn("无解", resp.get_json()["error"])

    def test_plan_validation(self):
        # 窗口超过 12 纬 / 10 经
        resp = self.plan(rows=13, cols=2)
        self.assertEqual(resp.status_code, 400)
        self.assertIn("12", resp.get_json()["error"])
        resp = self.plan(rows=2, cols=11)
        self.assertEqual(resp.status_code, 400)
        self.assertIn("10", resp.get_json()["error"])
        # 综框数超 4
        resp = self.plan(frames=5)
        self.assertEqual(resp.status_code, 400)
        self.assertIn("4", resp.get_json()["error"])
        # 窗口超出布面
        resp = self.plan(r0=3, c0=0, rows=2, cols=2)  # 布面 4 行，r0+rows=5
        self.assertEqual(resp.status_code, 400)
        # 保留格越界（样片相对坐标）
        resp = self.plan(pinned=[[2, 0]])
        self.assertEqual(resp.status_code, 400)
        # 已穿框号越界
        resp = self.plan(frames=2, assignments={"0": 3})
        self.assertEqual(resp.status_code, 400)

    def test_plan_requires_fabric(self):
        fresh = create_app().test_client()
        resp = fresh.post("/api/drawin/plan", json={
            "r0": 0, "c0": 0, "rows": 2, "cols": 2, "frames": 2,
        })
        self.assertEqual(resp.status_code, 400)
        resp = fresh.post("/api/drawin/apply")
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
