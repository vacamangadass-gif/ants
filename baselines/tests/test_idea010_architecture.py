import json
import os
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper as nh
import onnxruntime as ort
import pytest
import torch

from tb_baselines import adapters, export, nets, planes
from tb_baselines.env import Env

warnings.filterwarnings("ignore", category=UserWarning, message=".*CUDA initialization.*")
warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*legacy TorchScript-based ONNX export.*")

REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN_REPO = Path("/home/host/project/ants")
SCRATCH_DIR = MAIN_REPO / "runs/audit_idea010/arch-builder/pytest_artifacts"


def _resolve_existing(rel: str) -> Path:
    p_local = REPO_ROOT / rel
    if p_local.exists():
        return p_local
    p_main = MAIN_REPO / rel
    if p_main.exists():
        return p_main
    raise FileNotFoundError(f"未找到文件 {rel}")


def _tinybrains_env() -> dict[str, str]:
    env = os.environ.copy()
    if "TINYBRAINS_REGISTRY" not in env:
        env["TINYBRAINS_REGISTRY"] = str(_resolve_existing("baselines/games.toml"))
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    env["TMPDIR"] = str(SCRATCH_DIR)
    return env


def _cli() -> str:
    found = os.environ.get("TINYBRAINS") or shutil.which("tinybrains")
    assert found, "PATH 中未找到 tinybrains 可执行文件"
    return found


def _moves_from_logits(logits: np.ndarray, mine: list[list[int]]) -> list[int]:
    if not mine:
        return []
    rr = np.array([r for r, _ in mine], dtype=np.int64)
    cc = np.array([c for _, c in mine], dtype=np.int64)
    return logits[0, :, rr, cc].argmax(axis=1).tolist()


def _dest_cells(mine: list[list[int]], actions: list[int], water: np.ndarray, food: np.ndarray) -> list[tuple[int, int]]:
    rows, cols = water.shape
    deltas = [(-1, 0), (0, 1), (1, 0), (0, -1), (0, 0)]
    out = []
    for (r, c), a in zip(mine, actions):
        dr, dc = deltas[a]
        nr, nc = (r + dr) % rows, (c + dc) % cols
        if water[nr, nc] != 0 or food[nr, nc] != 0:
            out.append((r, c))
        else:
            out.append((nr, nc))
    return out


class TestPerBlockResTrunk:
    def test_res_trunk_registered_and_properties(self):
        assert "res_trunk" in nets.ARCHS
        assert nets.ARCHS["res_trunk"] is nets.PerBlockResTrunk
        assert "wavefront" in nets.MEMORIES
        assert nets.MEMORY_PLANES["wavefront"] == 6

        m = nets.build({"arch": "res_trunk", "channels": 40, "blocks": 3, "dilate": True}, memory="wavefront")
        assert isinstance(m, nets.GeodesicWavefrontMemory)
        assert isinstance(m.trunk, nets.PerBlockResTrunk)
        assert m.trunk.dilations == [1, 2, 4, 8]
        assert m.trunk.reach == 15
        assert m.memory_kind == "wavefront"
        assert m.memory_planes == 6
        assert nets.policy_params(m) == 49885

    @pytest.mark.parametrize("blocks,expected_reach", [(3, 15), (4, 23), (5, 31)])
    @pytest.mark.parametrize("H,W", [(24, 24), (36, 48), (96, 96), (120, 124)])
    def test_dynamic_board_shapes_including_b5_on_24x24(self, blocks: int, expected_reach: int, H: int, W: int):
        trunk = nets.PerBlockResTrunk(channels=16, blocks=blocks, planes=13, dilate=True).eval()
        assert trunk.reach == expected_reach
        model = nets.GeodesicWavefrontMemory(trunk, k_steps=8, arbitrate_rounds=3).eval()
        b = torch.randint(0, 2, (1, 7, H, W), dtype=torch.int8)
        m = torch.zeros(1, 6, H, W, dtype=torch.int8)
        with torch.no_grad():
            pol, mem_out = model(b, m)
        assert pol.shape == (1, 5, H, W)
        assert mem_out.shape == (1, 6, H, W)
        assert mem_out.dtype == torch.int8


class TestBoardMasksAndCollisionArbitrator:
    def test_water_and_food_masking_and_own_hill_unblock(self):
        board = torch.zeros(1, 7, 8, 8, dtype=torch.int8)
        # 蚂蚁与己方蚁穴位于 (0, 0)，测试跨环面边界的遮挡屏蔽
        board[0, 0, 0, 0] = 1
        board[0, 4, 0, 0] = 1
        board[0, 3, 7, 0] = 1   # N=(7,0) 水域
        board[0, 2, 0, 1] = 1   # E=(0,1) 食物
        logits = torch.zeros(1, 5, 8, 8, dtype=torch.float32)

        masked = nets.apply_board_action_masks(logits, board)
        assert masked[0, 0, 0, 0].item() <= -9999.0  # N 水域被屏蔽
        assert masked[0, 1, 0, 0].item() <= -9999.0  # E 食物被屏蔽
        assert masked[0, 2, 0, 0].item() == 0.0      # S 合法
        assert masked[0, 3, 0, 0].item() == 0.0      # W 合法
        assert masked[0, 4, 0, 0].item() == -20.0    # 己方蚁穴且存在可走邻格，STAY 受 -20 惩罚

        # 若四向全被水/食物堵死，己方蚁穴 STAY 不受惩罚，保证不会选入非法方向
        board[0, 3, 1, 0] = 1   # S=(1,0) 水域
        board[0, 2, 0, 7] = 1   # W=(0,7) 食物
        masked_trapped = nets.apply_board_action_masks(logits, board)
        assert masked_trapped[0, 4, 0, 0].item() == 0.0
        assert int(masked_trapped[0, :, 0, 0].argmax().item()) == 4

    def test_multi_ant_collision_traps_and_stay_sovereignty(self):
        board = torch.zeros(1, 7, 10, 10, dtype=torch.int8)
        logits = torch.full((1, 5, 10, 10), -10.0, dtype=torch.float32)

        # 陷阱 1：四只蚂蚁从 N/E/S/W 争夺同一空格 (5, 5)
        # 源格 (6,5)->N, (5,4)->E, (4,5)->S, (5,6)->W
        for r, c, ch, val in ((6, 5, 0, 5.0), (5, 4, 1, 8.0), (4, 5, 2, 6.0), (5, 6, 3, 4.0)):
            board[0, 0, r, c] = 1
            logits[0, ch, r, c] = val
            logits[0, 4, r, c] = 0.0  # STAY 兜底

        # 陷阱 2：静止蚂蚁在 (2, 2) 选择 STAY（logit=1.0），移动蚂蚁在 (3, 2) 试图北移进 (2, 2)（logit=50.0）
        board[0, 0, 2, 2] = 1
        logits[0, 4, 2, 2] = 1.0
        board[0, 0, 3, 2] = 1
        logits[0, 0, 3, 2] = 50.0
        logits[0, 4, 3, 2] = 0.0

        # 陷阱 3：同分平局确定性仲裁（N > E > S > W 词典序，落位 (8, 8)）
        board[0, 0, 9, 8] = 1
        logits[0, 0, 9, 8] = 3.0
        logits[0, 4, 9, 8] = 0.0
        board[0, 0, 8, 7] = 1
        logits[0, 1, 8, 7] = 3.0
        logits[0, 4, 8, 7] = 0.0

        arb = nets.arbitrate_policy_logits(logits, board, rounds=3)
        mine = [[int(r), int(c)] for r, c in torch.argwhere(board[0, 0] != 0).tolist()]
        acts = _moves_from_logits(arb.numpy(), mine)
        dests = _dest_cells(mine, acts, board[0, 3].numpy(), board[0, 2].numpy())
        assert len(dests) == len(set(dests)), f"检测到友方碰撞目标格: {dests}"

        # (5,4)->E (logit=8.0) 赢得 (5,5)，其余三蚁应停留在原位
        by_pos = {tuple(p): a for p, a in zip(mine, acts)}
        assert by_pos[(5, 4)] == 1
        assert by_pos[(6, 5)] == 4 and by_pos[(4, 5)] == 4 and by_pos[(5, 6)] == 4
        # STAY 主权：即使移入 logit=50.0 仍不得撞上 (2,2) 静止蚂蚁
        assert by_pos[(2, 2)] == 4 and by_pos[(3, 2)] == 4
        # 同分平局 N > E
        assert by_pos[(9, 8)] == 0 and by_pos[(8, 7)] == 4

    def test_legal_head_on_two_ant_swap_preserved(self):
        board = torch.zeros(1, 7, 8, 8, dtype=torch.int8)
        logits = torch.full((1, 5, 8, 8), -10.0, dtype=torch.float32)
        board[0, 0, 4, 4] = 1
        logits[0, 0, 4, 4] = 6.0  # N -> (3, 4)
        board[0, 0, 3, 4] = 1
        logits[0, 2, 3, 4] = 6.0  # S -> (4, 4)

        arb = nets.arbitrate_policy_logits(logits, board, rounds=3)
        assert int(arb[0, :, 4, 4].argmax().item()) == 0
        assert int(arb[0, :, 3, 4].argmax().item()) == 2


class TestWavefrontMemoryAndPlatformGate:
    def test_manifest_and_wavefront_adapter_conformance(self):
        doc = json.loads(adapters.dumps("tb.wf_test", memory="wavefront"))
        assert [i["name"] for i in doc["inputs"]] == ["board", "memory_in"]
        assert [o["name"] for o in doc["outputs"]] == ["policy", "memory"]
        assert doc["inputs"][1]["shape"] == [1, 6, "H", "W"]
        assert doc["outputs"][1]["shape"] == [1, 6, "H", "W"]
        assert doc["inputs"][1]["dtype"] == "i8"
        # 验证旧版 where manifest 字节长度完全不变
        assert len(adapters.dumps(memory=True)) == 1194

    def test_wavefront_export_budget_latency_and_env_parity(self):
        torch.manual_seed(0)
        spec = {"arch": "res_trunk", "channels": 40, "blocks": 3, "dilate": True}
        model = nets.build(spec, memory="wavefront").eval()
        out_dir = SCRATCH_DIR / "wf_micro_export"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        mp = out_dir / "model.onnx"
        manp = out_dir / "manifest.json"
        manp.write_text(adapters.dumps("tb.wf_micro", memory="wavefront"))
        export.to_onnx(model, mp)
        export.halve(mp)
        export.shorten(mp)

        # 验证 opset 17、tinybrains check 与严格内存预算门禁
        env = _tinybrains_env()
        r = subprocess.run(
            [_cli(), "check", str(mp), str(manp),
             "--memory-flat-bytes", "102400", "--memory-cell-bytes", "1", "--json"],
            cwd=REPO_ROOT, capture_output=True, text=True, env=env,
        )
        assert r.returncode == 0, r.stderr
        said = json.loads(r.stdout)
        assert said["ok"] is True, said.get("reason")
        assert said["size_metric_bytes"] <= 128000, f"超出 128,000 B 目标: {said['size_metric_bytes']}"
        assert said["infer_us_max"] <= 90000, f"128x128 延迟超出 90ms: {said['infer_us_max']} us"
        mem = said["memory"]
        assert mem["cell_bytes"] == 6 and mem["bytes_at_max"] == 89280
        assert mem["round_trip"]["checked"] == 202 and mem["round_trip"]["failed"] == 0

        # 验证 24x24 最小棋盘真实 tinybrains 对局无错误
        m24_dir = out_dir / "match24"
        m24_dir.mkdir(parents=True, exist_ok=True)
        batch24 = m24_dir / "batch.json"
        map24 = _resolve_existing("dist/maps/basic-tiny-2p.json")
        exp092_dir = _resolve_existing("models/exp092")
        batch24.write_text(json.dumps({
            "game": "ants",
            "vars": {"max_turns": 15},
            "rows": [{
                "id": "wf_m24",
                "seed": 7,
                "map": str(map24.resolve()),
                "seat_count": 2,
                "seats": [
                    {"seat": 0, "label": "wf", "weights": str(mp.resolve()), "manifest": str(manp.resolve())},
                    {"seat": 1, "label": "exp092", "weights": str((exp092_dir / "model.onnx").resolve()), "manifest": str((exp092_dir / "manifest.json").resolve())},
                ],
            }],
        }))
        rm24 = subprocess.run([_cli(), str(batch24), "--out", str(m24_dir)], cwd=REPO_ROOT, capture_output=True, text=True, env=env)
        assert rm24.returncode == 0, rm24.stderr
        rep24 = json.loads((m24_dir / "wf_m24.json").read_text())
        assert rep24["seats"][0]["infer_us_total"] > 0

        # 40 回合真实 Env 验证 PyTorch 与 fp16 ONNX 逐位记忆一致及零自撞
        sess = ort.InferenceSession(str(mp), providers=["CPUExecutionProvider"])
        map_rooms = _resolve_existing("benchmarks/maps_2p/small-rooms-2p-1h.json")
        pt_mem = None
        ort_mem = None
        max_mem_diff = 0
        max_pol_diff = 0.0
        self_collisions = 0
        turns_checked = 0

        os.environ["TINYBRAINS_REGISTRY"] = env["TINYBRAINS_REGISTRY"]
        ep = 0
        while turns_checked < 40:
            assert ep < 10, f"连续 10 局仍未凑满 40 回合（当前 {turns_checked}）"
            pt_mem = None
            ort_mem = None
            with Env(waves=1, matches_per_wave=1, max_turns=40, seed=90001 + ep, maps=str(map_rooms)) as game_env:
                step = game_env.reset()
                while step.seats and turns_checked < 40:
                    orders = []
                    for s in step.seats:
                        if s.seat == 0:
                            obs = s.obs
                            rows, cols = obs["size"]
                            b_np = planes.encode(obs)
                            if pt_mem is None:
                                pt_mem = torch.zeros(1, 6, rows, cols, dtype=torch.int8)
                                ort_mem = np.zeros((1, 6, rows, cols), dtype=np.int8)
                            with torch.no_grad():
                                pt_pol, pt_mem = model(torch.from_numpy(b_np), pt_mem)
                            ort_pol, ort_mem = sess.run(None, {"board": b_np, "memory_in": ort_mem})
                            max_mem_diff = max(max_mem_diff, int(np.max(np.abs(pt_mem.numpy().astype(np.int32) - ort_mem.astype(np.int32)))))
                            max_pol_diff = max(max_pol_diff, float(np.max(np.abs(pt_pol.numpy() - ort_pol))))

                            mine = obs.get("mine", [])
                            acts = _moves_from_logits(ort_pol, mine)
                            dests = _dest_cells(mine, acts, b_np[0, 3], b_np[0, 2])
                            if len(dests) != len(set(dests)):
                                self_collisions += 1

                            # 验证有可行邻格的己方蚁穴上不会选择原地 STAY
                            for (mr, mc), a in zip(mine, acts):
                                if b_np[0, 4, mr, mc] != 0:
                                    wf = (b_np[0, 3] != 0) | (b_np[0, 2] != 0)
                                    has_free = any(
                                        not wf[(mr + dr) % rows, (mc + dc) % cols]
                                        for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1))
                                    )
                                    if has_free:
                                        assert a != 4, f"回合 {turns_checked} 己方蚁穴 ({mr},{mc}) 仍有空邻格却选择 STAY"

                            turns_checked += 1
                            table = np.array(planes.MOVES)
                            orders.append("".join(table[acts].tolist()))
                        else:
                            orders.append("-" * len(s.obs.get("mine", [])))
                    step = game_env.step(orders)
                    if step.ended:
                        break
            ep += 1

        assert turns_checked == 40
        assert max_mem_diff == 0, f"PyTorch 与 fp16 ONNX i8 记忆存在偏差: {max_mem_diff}"
        assert max_pol_diff < 1e-3, f"PyTorch 与 fp16 ONNX policy 最大偏差过大: {max_pol_diff}"
        assert self_collisions == 0, f"40 回合推演存在 {self_collisions} 次友方碰撞"

    def test_wavefront_razed_hill_self_heals_and_blocks_fog_water(self):
        trunk = nets.PerBlockResTrunk(channels=8, blocks=1, planes=13).eval()
        wf_mem = nets.GeodesicWavefrontMemory(trunk, k_steps=8, arbitrate_rounds=3).eval()
        board = torch.zeros(1, 7, 12, 12, dtype=torch.int8)
        board[0, 6, 1:6, 1:6] = 1  # 已探索视野区域
        board[0, 3, 2, 3] = 1      # 水墙位于 (2, 3)
        board[0, 5, 2, 4] = 1      # 敌丘位于 (2, 4)

        m = torch.zeros(1, 6, 12, 12, dtype=torch.int8)
        with torch.no_grad():
            m1 = wf_mem.step_memory_i8(board, m)
        assert int(m1[0, 1, 2, 4].item()) == 1
        assert int(m1[0, 3, 2, 4].item()) == 127
        # 水格与未探索区域禁止波前渗透
        assert int(m1[0, 3, 2, 3].item()) == 0
        assert int(m1[0, 3, 0, 4].item()) == 0
        # 绕过水墙的已探索可通行格应收到梯度
        assert int(m1[0, 3, 2, 5].item()) == 126

        # 敌丘在视野内被摧毁后，hill_foe_seen 清零，phi_hill_foe 立即衰减而非停留在 127
        board[0, 5, 2, 4] = 0
        with torch.no_grad():
            m2 = wf_mem.step_memory_i8(board, m1)
        assert int(m2[0, 1, 2, 4].item()) == 0
        assert int(m2[0, 3, 2, 4].item()) < 127

    def test_arbitrated_policy_wrapper_exp085_fix_probe(self):
        exp085_onnx = _resolve_existing("models/exp085_fix/model.onnx")
        onnx_model = onnx.load(str(exp085_onnx))
        inits = {t.name: nh.to_array(t) for t in onnx_model.graph.initializer}
        base = nets.build({"arch": "trunk", "channels": 40, "blocks": 3, "dilate": True}, memory="where").eval()
        sd = base.state_dict()
        new_sd = {
            k: (torch.from_numpy(inits["sources"].astype(np.int64)) if k == "sources" else torch.from_numpy(inits[f"{k}_h"].astype(np.float32)))
            for k in sd
        }
        base.load_state_dict(new_sd, strict=True)
        wrapped = nets.ArbitratedPolicyWrapper(base, arbitrate_rounds=3).eval()

        probe_dir = SCRATCH_DIR / "exp100_arb_probe_test"
        if probe_dir.exists():
            shutil.rmtree(probe_dir)
        probe_dir.mkdir(parents=True, exist_ok=True)
        mp = probe_dir / "model.onnx"
        manp = probe_dir / "manifest.json"
        manp.write_text(adapters.dumps("tb.exp100_arb_probe", memory="where"))
        export.to_onnx(wrapped, mp)
        export.halve(mp)
        export.shorten(mp)

        env = _tinybrains_env()
        r = subprocess.run(
            [_cli(), "check", str(mp), str(manp),
             "--memory-flat-bytes", "102400", "--memory-cell-bytes", "1", "--json"],
            cwd=REPO_ROOT, capture_output=True, text=True, env=env,
        )
        assert r.returncode == 0, r.stderr
        said = json.loads(r.stdout)
        assert said["ok"] is True, said.get("reason")
        assert said["size_metric_bytes"] <= 131072
        assert said["memory"]["round_trip"]["failed"] == 0

        # 验证真实 Env 40 回合下零友方自撞
        sess = ort.InferenceSession(str(mp), providers=["CPUExecutionProvider"])
        map_rooms = _resolve_existing("benchmarks/maps_2p/small-rooms-2p-1h.json")
        mem = None
        collisions = 0
        os.environ["TINYBRAINS_REGISTRY"] = env["TINYBRAINS_REGISTRY"]
        with Env(waves=1, matches_per_wave=1, max_turns=40, seed=90002, maps=str(map_rooms)) as game_env:
            step = game_env.reset()
            while step.seats:
                orders = []
                for s in step.seats:
                    if s.seat == 0:
                        obs = s.obs
                        rows, cols = obs["size"]
                        b_np = planes.encode(obs)
                        if mem is None:
                            mem = np.zeros((1, 2, rows, cols), dtype=np.int8)
                        pol, mem = sess.run(None, {"board": b_np, "memory_in": mem})
                        mine = obs.get("mine", [])
                        acts = _moves_from_logits(pol, mine)
                        dests = _dest_cells(mine, acts, b_np[0, 3], b_np[0, 2])
                        if len(dests) != len(set(dests)):
                            collisions += 1
                        orders.append("".join(np.array(planes.MOVES)[acts].tolist()))
                    else:
                        orders.append("-" * len(s.obs.get("mine", [])))
                step = game_env.step(orders)
                if step.ended:
                    break
        assert collisions == 0, f"exp100_arb_probe 存在 {collisions} 次友方碰撞"

    def test_stay_detour_bias_sidesteps_without_breaking_stay_sovereignty(self):
        board = torch.zeros(1, 7, 10, 10, dtype=torch.int8)
        logits = torch.full((1, 5, 10, 10), -1e4, dtype=torch.float32)

        # 场景 1：Ant A(3,4) 赢取 N->(2,4)；Ant B(2,5) 原欲 W->(2,4) 失败，开启 detour_bias=6.0 应改道 S->(3,5) 而非 STAY
        board[0, 0, 3, 4] = 1
        logits[0, 0, 3, 4] = 10.0  # N
        logits[0, 4, 3, 4] = 2.0   # STAY

        board[0, 0, 2, 5] = 1
        logits[0, 3, 2, 5] = 8.0   # W (最高意图，与 A 冲突且败北)
        logits[0, 2, 2, 5] = 2.0   # S (次优空邻格)
        logits[0, 4, 2, 5] = 5.0   # STAY (无 bias 时优于 S)

        # 场景 2：Ant C(7,4) 仅 N->(6,4) 合法且败给 Ant D(6,5)，开启 detour_bias=6.0 仍须回退至 STAY 而非 -1e4 方向
        board[0, 0, 6, 5] = 1
        logits[0, 3, 6, 5] = 12.0  # W -> (6,4)
        logits[0, 4, 6, 5] = 1.0

        board[0, 0, 7, 4] = 1
        logits[0, 0, 7, 4] = 6.0   # N -> (6,4) (败给 D)
        logits[0, 4, 7, 4] = 3.0   # STAY (减 6.0 得 -3.0，仍远高于 -1e4)

        # 场景 3：Ant S(5,8) 原最高意图为 STAY=8.0，不应被 detour_bias 削弱，且保持对 Ant M(6,8)->N 的驻留主权
        board[0, 0, 5, 8] = 1
        logits[0, 4, 5, 8] = 8.0   # STAY (raw_argmax == 4)
        logits[0, 0, 5, 8] = 6.0   # N
        logits[0, 1, 5, 8] = 2.0   # E

        board[0, 0, 6, 8] = 1
        logits[0, 0, 6, 8] = 20.0  # N -> (5,8) (被 S 的 STAY 主权阻挡)
        logits[0, 4, 6, 8] = 3.0

        arb_b0 = nets.arbitrate_policy_logits(logits, board, rounds=5, stay_detour_bias=0.0)
        arb_b6 = nets.arbitrate_policy_logits(logits, board, rounds=5, stay_detour_bias=6.0)

        assert int(arb_b0[0, :, 2, 5].argmax().item()) == 4  # 无 bias 时回退 STAY
        assert int(arb_b6[0, :, 2, 5].argmax().item()) == 2  # b=6.0 时改道 S
        assert int(arb_b6[0, :, 7, 4].argmax().item()) == 4  # 全方向受阻时仍安全回退 STAY
        assert int(arb_b6[0, :, 5, 8].argmax().item()) == 4  # 原意图为 STAY 时保持 STAY 主权
        assert int(arb_b6[0, :, 6, 8].argmax().item()) == 4  # STAY 主权阻挡竞争者 M

        # 验证 ArbitratedPolicyWrapper(rounds=5, stay_detour_bias=6.0) 导出 fp16 ONNX 通过 tinybrains check 且与 PyTorch 推演一致
        torch.manual_seed(7)
        inner = nets.build({"arch": "trunk", "channels": 8, "blocks": 1}, memory="where").eval()
        wrapper = nets.ArbitratedPolicyWrapper(inner, arbitrate_rounds=5, stay_detour_bias=6.0).eval()
        mp = SCRATCH_DIR / "detour_bias_probe" / "model.onnx"
        if mp.parent.exists():
            shutil.rmtree(mp.parent)
        mp.parent.mkdir(parents=True, exist_ok=True)
        export.to_onnx(wrapper, mp)
        export.halve(mp)
        export.shorten(mp)
        manp = mp.parent / "manifest.json"
        manp.write_text(adapters.dumps("tb.detour_probe", memory="where"))
        env = _tinybrains_env()
        r = subprocess.run(
            [_cli(), "check", str(mp), str(manp),
             "--memory-flat-bytes", "102400", "--memory-cell-bytes", "1", "--json"],
            cwd=REPO_ROOT, capture_output=True, text=True, env=env,
        )
        assert r.returncode == 0, r.stderr
        assert json.loads(r.stdout)["ok"] is True

        sess = ort.InferenceSession(str(mp), providers=["CPUExecutionProvider"])
        b_check = torch.zeros(1, 7, 16, 16, dtype=torch.int8)
        b_check[0, 6, :, :] = 1
        b_check[0, 0, 2:10, 2:10] = 1
        b_check[0, 3, 1, :] = 1
        m_np = np.zeros((1, 2, 16, 16), dtype=np.int8)
        with torch.no_grad():
            pt_pol, pt_mem = wrapper(b_check, torch.from_numpy(m_np))
        ort_pol, ort_mem = sess.run(None, {"board": b_check.numpy(), "memory_in": m_np})
        assert np.array_equal(pt_mem.numpy(), ort_mem)
        assert np.array_equal(pt_pol.numpy().argmax(axis=1), ort_pol.argmax(axis=1))

    def test_export_recipe_handles_list_history_json(self):
        # mappo.py 将 history.json 写为迭代记录列表；export.recipe() 必须安全跳过而非 AttributeError
        hist_dir = SCRATCH_DIR / "recipe_list_history"
        hist_dir.mkdir(parents=True, exist_ok=True)
        weights = hist_dir / "model.pt"
        weights.write_bytes(b"")
        (hist_dir / "history.json").write_text(json.dumps([{"iter": 1, "loss": 0.5}, {"iter": 2, "loss": 0.3}]))
        out = export.recipe(weights, ["--weights", str(weights)])
        assert f"tb_baselines.export --weights {weights}" in out
