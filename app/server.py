"""Flask 试织页：录入纹样/重复次数/浮线上限，按需查看布面并试改单格。"""

from threading import Lock
from uuid import uuid4

from flask import Flask, jsonify, render_template, request

from .drawin import (
    MAX_FRAMES,
    MAX_SAMPLE_COLS,
    MAX_SAMPLE_ROWS,
    DrawinError,
    solve as drawin_solve,
)
from .fabric import MAX_VIEW, Fabric, FabricError


def create_app():
    app = Flask(__name__)
    # token 标识当前布面“版本”：每次 POST /api/fabric 换布都换新令牌；
    # plan 留存排单时的令牌与样片快照，确认写回时据此识别“已经换布”。
    state = {"fabric": None, "token": None, "plan": None}
    lock = Lock()

    # ------------------------------------------------------------------ #
    # 序列化辅助
    # ------------------------------------------------------------------ #
    def seg_h(line, run):
        s, e, v = run
        return {
            "kind": "h",
            "row": line,
            "col_start": s,
            "col_end": e - 1,
            "start": [line, s],
            "end": [line, e - 1],
            "value": v,
            "length": e - s,
        }

    def seg_v(line, run):
        s, e, v = run
        return {
            "kind": "v",
            "col": line,
            "row_start": s,
            "row_end": e - 1,
            "start": [s, line],
            "end": [e - 1, line],
            "value": v,
            "length": e - s,
        }

    def require_fabric():
        fabric = state["fabric"]
        if fabric is None:
            raise FabricError("尚未建立布面，请先在上方录入纹样并开织")
        return fabric

    @app.errorhandler(FabricError)
    def handle_fabric_error(err):
        return jsonify({"error": str(err)}), 400

    @app.errorhandler(DrawinError)
    def handle_drawin_error(err):
        return jsonify({"error": str(err)}), 400

    # ------------------------------------------------------------------ #
    # 页面
    # ------------------------------------------------------------------ #
    @app.get("/")
    def index():
        return render_template(
            "index.html",
            max_view=MAX_VIEW,
            max_sample_rows=MAX_SAMPLE_ROWS,
            max_sample_cols=MAX_SAMPLE_COLS,
            max_frames=MAX_FRAMES,
        )

    # ------------------------------------------------------------------ #
    # API
    # ------------------------------------------------------------------ #
    @app.post("/api/fabric")
    def create_fabric():
        """建立一块新布面（录入纹样、横竖重复次数、浮线长度上限）。"""
        data = request.get_json(force=True, silent=True) or {}
        with lock:
            fabric = Fabric(
                data.get("pattern"),
                data.get("rep_h"),
                data.get("rep_w"),
                data.get("max_float"),
            )
            state["fabric"] = fabric
            state["token"] = uuid4().hex
            # 刻意保留旧 plan：确认时靠 token 不符判定“已经换布”并拒绝，
            # 由前端提示重新排单；新的排单请求会覆盖它。
            return jsonify({"ok": True, "fabric": fabric.snapshot()})

    @app.get("/api/fabric")
    def get_fabric():
        with lock:
            fabric = require_fabric()
            return jsonify({"ok": True, "fabric": fabric.snapshot()})

    @app.get("/api/view")
    def view():
        """返回从 (r0, c0) 起最多 30×30 格的窗口，及与窗口相交的超限整段。

        超限段按整行/整列计算（含窗外格），只按“是否与窗口相交”筛选，
        因此换到别处查看时，窗外改动造成的浮线照样计入。
        """
        with lock:
            fabric = require_fabric()
            r0 = request.args.get("r0", 0, type=int)
            c0 = request.args.get("c0", 0, type=int)
            rows = request.args.get("rows", MAX_VIEW, type=int)
            cols = request.args.get("cols", MAX_VIEW, type=int)
            if rows <= 0 or cols <= 0 or rows > MAX_VIEW or cols > MAX_VIEW:
                raise FabricError(f"窗口单边需在 1..{MAX_VIEW} 格之间")
            r0 = max(0, min(r0, fabric.height - 1))
            c0 = max(0, min(c0, fabric.width - 1))
            r1 = min(fabric.height, r0 + rows)
            c1 = min(fabric.width, c0 + cols)

            cells = [
                [fabric.value_at(r, c) for c in range(c0, c1)]
                for r in range(r0, r1)
            ]
            edited = []
            for r in range(r0, r1):
                line_edits = fabric.row_edits.get(r)
                if line_edits:
                    for c in line_edits:
                        if c0 <= c < c1:
                            edited.append((r - r0, c - c0))

            horizontal, vertical = [], []
            for r in range(r0, r1):
                for run in fabric.overlimit_intersecting("h", r, c0, c1):
                    horizontal.append(seg_h(r, run))
            for c in range(c0, c1):
                for run in fabric.overlimit_intersecting("v", c, r0, r1):
                    vertical.append(seg_v(c, run))

            return jsonify({
                "ok": True,
                "window": {"r0": r0, "c0": c0, "r1": r1, "c1": c1},
                "cells": cells,
                "edited": sorted(edited),
                "segments": {"horizontal": horizontal, "vertical": vertical},
            })

    @app.post("/api/cell/flip")
    def cell_flip():
        """点格翻转：只翻转所选位置，并回报该行、该列超限段的新增与消失。"""
        data = request.get_json(force=True, silent=True) or {}
        with lock:
            fabric = require_fabric()
            action, diff_h, diff_v = fabric.flip(
                int(data["r"]), int(data["c"])
            )
            return jsonify({
                "ok": True,
                "action": action,
                "value": fabric.value_at(action["r"], action["c"]),
                "edited": (
                    action["r"] in fabric.row_edits
                    and action["c"] in fabric.row_edits[action["r"]]
                ),
                "row_diff": diff_h,
                "col_diff": diff_v,
            })

    @app.post("/api/cell/revert")
    def cell_revert():
        """撤掉单格改动：该格恢复基础纹样值，并回报行、列超限段变化。"""
        data = request.get_json(force=True, silent=True) or {}
        with lock:
            fabric = require_fabric()
            action, diff_h, diff_v = fabric.revert(
                int(data["r"]), int(data["c"])
            )
            return jsonify({
                "ok": True,
                "action": action,
                "value": fabric.value_at(action["r"], action["c"]),
                "edited": False,
                "row_diff": diff_h,
                "col_diff": diff_v,
            })

    # ------------------------------------------------------------------ #
    # 穿综上机单：排单（求解）与确认写回
    # ------------------------------------------------------------------ #
    @app.post("/api/drawin/plan")
    def drawin_plan():
        """把当前窗口当作样片排穿综上机单。

        请求体：``{r0, c0, rows, cols, frames, assignments, pinned}``。
        窗口坐标为布面绝对坐标；``assignments`` 的列号与 ``pinned`` 的
        (行, 列) 均为样片相对坐标。排单结果连同样片当前值快照、布面令牌
        一起留存，供确认时逐格核对（过期拒绝）。
        """
        data = request.get_json(force=True, silent=True) or {}
        with lock:
            fabric = require_fabric()
            try:
                r0 = int(data.get("r0", 0))
                c0 = int(data.get("c0", 0))
                rows = int(data.get("rows", 0))
                cols = int(data.get("cols", 0))
            except (TypeError, ValueError):
                raise DrawinError("样片窗口参数非法") from None
            if not 1 <= rows <= MAX_SAMPLE_ROWS:
                raise DrawinError(f"样片最多 {MAX_SAMPLE_ROWS} 纬")
            if not 1 <= cols <= MAX_SAMPLE_COLS:
                raise DrawinError(f"样片最多 {MAX_SAMPLE_COLS} 经")
            if not (0 <= r0 and r0 + rows <= fabric.height
                    and 0 <= c0 and c0 + cols <= fabric.width):
                raise DrawinError("样片窗口超出布面范围")

            grid = [
                [fabric.value_at(r0 + i, c0 + j) for j in range(cols)]
                for i in range(rows)
            ]
            result = drawin_solve(
                grid,
                data.get("frames"),
                data.get("assignments") or {},
                data.get("pinned") or [],
            )
            state["plan"] = {
                "token": state["token"],
                "r0": r0,
                "c0": c0,
                "rows": rows,
                "cols": cols,
                "grid": grid,
                "result": result,
            }
            return jsonify({
                "ok": True,
                "limits": {
                    "max_rows": MAX_SAMPLE_ROWS,
                    "max_cols": MAX_SAMPLE_COLS,
                    "max_frames": MAX_FRAMES,
                },
                "window": {"r0": r0, "c0": c0, "rows": rows, "cols": cols},
                **result,
            })

    @app.post("/api/drawin/apply")
    def drawin_apply():
        """确认写回：把清单上的改格写回样片原位置，重查该处浮线。

        过期保护：确认时若已经换布（布面令牌与排单时不同），或样片中
        任一格当前值与排单快照不同，一律拒绝写回并提示重新排单，当前
        布面照旧。只写回清单内的格，样片外的试改原样保留。
        """
        with lock:
            fabric = require_fabric()
            plan = state.get("plan")
            if plan is None:
                raise DrawinError("没有待确认的排单，请先排单")

            if plan["token"] != state["token"]:
                state["plan"] = None
                raise DrawinError("确认时布面已更换，请重新排单")

            r0, c0 = plan["r0"], plan["c0"]
            rows, cols = plan["rows"], plan["cols"]
            for i in range(rows):
                for j in range(cols):
                    cur = fabric.value_at(r0 + i, c0 + j)
                    if cur != plan["grid"][i][j]:
                        raise DrawinError(
                            f"样片格 ({r0 + i}, {c0 + j}) 与排单时不同，"
                            "请重新排单"
                        )

            result = plan["result"]
            if not result["feasible"]:
                raise DrawinError("该排单无解，没有可写回的清单")

            applied = []
            for ch in result["changes"]:
                r, c = r0 + ch["r"], c0 + ch["c"]
                # 快照已逐格核对，当前值必为 ch["from"]；翻转后恰为 ch["to"]。
                # 若目标值等于基础纹样值，flip 会自动撤掉覆盖标记。
                fabric.flip(r, c)
                applied.append({
                    "r": r, "c": c,
                    "from": ch["from"], "to": ch["to"],
                })
            state["plan"] = None  # 排单一次性有效

            # 按改后布面重查“该处”浮线：与样片窗口相交的超限整段
            horizontal, vertical = [], []
            for r in range(r0, r0 + rows):
                for run in fabric.overlimit_intersecting("h", r, c0, c0 + cols):
                    horizontal.append(seg_h(r, run))
            for c in range(c0, c0 + cols):
                for run in fabric.overlimit_intersecting("v", c, r0, r0 + cols):
                    vertical.append(seg_v(c, run))

            return jsonify({
                "ok": True,
                "applied": applied,
                "segments": {
                    "horizontal": horizontal,
                    "vertical": vertical,
                },
                "fabric": fabric.snapshot(),
            })

    return app
