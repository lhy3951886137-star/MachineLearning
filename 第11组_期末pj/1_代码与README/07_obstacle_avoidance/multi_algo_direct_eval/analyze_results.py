"""Audit completed zero-update evaluations and prepare an honest coverage report."""
from pathlib import Path
import csv
import datetime
import hashlib
import json
import tarfile
import numpy as np

ROOT = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    result = json.loads((ROOT / "results/summary.json").read_text())
    protocol = json.loads((ROOT / "results/protocol.json").read_text())
    assert result["status"] == "complete" and result["optimizer_updates"] == 0
    assert sha(ROOT / "results/protocol.json") == result["protocol_sha256"]
    source_checks = {}
    for path, expected in protocol["source_sha256"].items():
        assert sha(path) == expected, path
        source_checks[path] = expected
    manifest = json.loads((ROOT / "download_manifest.json").read_text())
    for item in manifest["files"]:
        assert sha(ROOT / item["path"]) == item["sha256"], item["path"]
    reference = {}
    labels = protocol["policy_labels"]
    rows = {}
    video_manifest = []
    for label in labels:
        cases = []
        before_after = result["fingerprints"][label]
        assert before_after["before"] == before_after["after"]
        for seed in protocol["seeds"]:
            folder = ROOT / "results" / label
            row = json.loads((folder / f"seed_{seed}.json").read_text())
            assert row["optimizer_updates"] == 0
            assert row["success"] + row["collision"] + row["timeout"] == 1
            with np.load(folder / f"seed_{seed}.npz", allow_pickle=False) as case:
                n = row["steps"]
                assert case["state_pre"].shape == (n, 43)
                assert case["state_post"].shape == (n, 43)
                assert case["action"].shape == (n, 6)
                assert case["initial_cubes"].shape == (3, 7)
                assert all(np.isfinite(case[key]).all() for key in case.files)
                assert n <= 200 and (not row["timeout"] or n == 200)
                if n:
                    assert np.array_equal(case["state_pre"][0], case["initial_state"])
                    assert np.array_equal(case["state_pre"][1:], case["state_post"][:-1])
                    assert np.array_equal(case["state_pre"][:, 31:], np.broadcast_to(case["initial_state"][31:], (n, 12)))
                    assert np.abs(case["action"]).max() <= 1
                if row["success"]:
                    assert row["final_coverage"] >= .90 and row["collision"] == 0
                assert bool(row["collision"]) == (row["peak_obstacle_impulse_Ns"] > 1e-6)
                assert row["collision"] == int(bool(row["robot_collision"] or row["tee_collision"]))
                current = hashlib.sha256(case["initial_physics"].tobytes() + case["initial_state"].tobytes()).hexdigest()
                assert current == row["initial_state_sha256"]
                if seed in reference:
                    assert reference[seed] == current
                else:
                    reference[seed] = current
            cases.append(row)
            path = ROOT / "results/videos" / label / f"seed_{seed}.mp4"
            if path.exists():
                import cv2
                capture = cv2.VideoCapture(str(path))
                frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = capture.get(cv2.CAP_PROP_FPS)
                capture.release()
                assert frames == row["steps"] + 1, (path, frames, row["steps"])
                video_manifest.append({"policy": label, "seed": seed, "path": path.relative_to(ROOT).as_posix(),
                                       "frames": frames, "fps": fps, "sha256": sha(path),
                                       "selection": "fixed first three test seeds; same-run recorded frames"})
        assert len(cases) == 100
        summary = result["policies"][label]
        assert sum(x["success"] for x in cases) == summary["successes"]
        assert abs(sum(x["collision"] for x in cases) / 100 - summary["collision_rate"]) < 1e-12
        rows[label] = cases
    assert len(video_manifest) == 9
    diff = np.asarray([x["success"] for x in rows["RAIN_original"]], dtype=float) - np.asarray(
        [x["success"] for x in rows["ACT_UACT_proposal_C0"]], dtype=float)
    rng = np.random.default_rng(20261116)
    boot = diff[rng.integers(0, 100, size=(10000, 100))].mean(axis=1)
    paired = {"comparison": "RAIN_original minus ACT_UACT_proposal_C0",
              "paired_success_rate_difference": float(diff.mean()),
              "paired_layout_bootstrap95": np.quantile(boot, [.025, .975]).tolist(),
              "bootstrap_repetitions": 10000, "seed": 20261116}
    eligibility = {
        "overall_status": "Available checkpoint tests complete; full requested algorithm comparison remains incomplete",
        "no_training_or_finetuning": True,
        "requested": {
            "ACT": {"status": "variant_evaluated", "actual": "RAIN released U-ACT proposal C0; not vanilla CVAE ACT"},
            "original_DP": {"status": "not_tested", "reason": "No compatible pretrained 3D state PushT checkpoint found or supplied"},
            "RNR-DP": {"status": "not_tested", "reason": "Official code/data available; trained PushT checkpoint not found or supplied"},
            "A2A": {"status": "not_tested", "reason": "Official RoboVerse code available; compatible pretrained ManiSkill PushT checkpoint not found or supplied"},
            "RAIN": {"status": "tested", "actual": "Official v0.1.0 frozen PushT bundle"},
            "PPO_with_demo_initialization": {"status": "not_tested", "reason": "No such checkpoint supplied; standard official PPO reported as a separate supplemental baseline"}},
        "image_conditions": {"state_input": True, "common_control_mode": "pd_ee_delta_pose",
                             "fixed_paired_test_seeds": True, "same_training_demonstrations": "not_satisfied_across_public_model_families"}}
    audit = {"status": "PASS", "completed_episodes": 300, "unique_layouts": len(reference),
             "optimizer_updates": 0, "source_hashes_unchanged": True, "checkpoint_hashes_verified": True,
             "in_memory_weights_unchanged": True, "paired_full_initial_states_equal": True,
             "all_episode_traces_finite_and_continuous": True, "videos_checked": len(video_manifest),
             "first_control_collisions": {label: sum(x["collision"] and x["steps"] == 1 for x in cases) for label, cases in rows.items()},
             "finished_beijing": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()}
    dump(ROOT / "results/final_audit.json", audit)
    dump(ROOT / "results/paired_comparison.json", paired)
    dump(ROOT / "results/algorithm_eligibility.json", eligibility)
    dump(ROOT / "results/videos/manifest.json", video_manifest)
    names = {"official_PPO_pose_original": "官方 PPO（标准奖励训练，无示范初始化）",
             "ACT_UACT_proposal_C0": "U-ACT 提议网络（ACT 派生，C=0）",
             "RAIN_original": "RAIN 官方原始权重"}
    table = []
    for label in labels:
        x = result["policies"][label]
        lo, hi = x["success_wilson95"]
        table.append(f"|{names[label]}|{x['successes']}/100|{x['success_rate']:.0%} [{lo:.1%}, {hi:.1%}]|{x['collision_rate']:.0%}|{x['timeout_rate']:.0%}|{x['mean_maximum_coverage']:.4f}|")
    report = """# 三个随机正方体障碍物下的推 T：原始权重直接评测

本轮可用权重评测已完成，三组各 100 回合，共 300 个真实仿真回合；优化器更新 0，未训练、未微调、未重拟合归一化。完整请求列表尚未全部完成：若没有对应已训练 checkpoint，不能以随机模型、不同算法或重新训练替代。

|实际评测策略|无碰撞成功回合|成功率及 Wilson 95% 区间|碰撞率|超时率|平均最大覆盖率|
|---|---:|---:|---:|---:|---:|
""" + "\n".join(table) + f"""

成功要求：200 个控制步内 T 与目标的覆盖率达到原环境阈值 90%，此前机器人任意连杆和 T 均未接触方块；首次成功、首次碰撞或超时即结束该回合。碰撞由每个物理子步的接触冲量检测，阈值 1e-6 Ns。

本轮 RAIN 相对同源 U-ACT C0 的配对成功率差为 {paired['paired_success_rate_difference']:+.0%}；按共同布局 bootstrap 的 95% 区间为 [{paired['paired_layout_bootstrap95'][0]:+.0%}, {paired['paired_layout_bootstrap95'][1]:+.0%}]。该区间反映 100 个布局的抽样不确定性，不代表训练随机种子的波动。

## 哪些请求已覆盖

- RAIN：官方 v0.1.0 PushT-v1 状态模型，四个发布文件逐一通过官方 SHA256 校验。
- ACT：评测的是 RAIN 发布的 U-ACT 提议网络，禁用修正 C=0，使用与 RAIN 相同的状态历史、时间聚合和 H8 执行动作块。这是明确标注的 ACT 派生对照，不是原版 CVAE ACT 的等价复现。
- PPO：评测的是官方 `ppo_pd_ee_delta_pose_ckpt.pt`，是标准奖励训练 PPO，没有“示范初始化”的证据，因此单独作为补充基线。
- 原始 DP、RNR-DP、A2A：未找到或收到符合三维 PushT、State 和统一控制接口的已训练权重，本轮未评测，不填 0% 成功率。RNR-DP/A2A 的代码和数据不等于训练好的 checkpoint。
- “PPO + 示范初始化”：缺少该版本 checkpoint，未完成。标准 PPO 结果不能冒充该方法。

## 统一条件与边界

物理 GPU2；三个真实 4 cm 正方体，在每回合 reset 随机放置且回合内固定；同一机械臂 PandaStick、State 输入、`pd_ee_delta_pose` 六维末端位姿增量控制、200 控制步、相同的 100 个测试种子 261116000–261116099。三个策略的完整初始物理状态及 43 维诊断状态经逐位哈希核验一致。

模型仅接收其原生 31 维状态；追加的 12 维方块坐标和朝向仅用于诊断记录。没有扩展网络、添加新动作头、改变权重或让原模型接收未训练的新输入。因此本轮属于新增障碍物下的零样本部署测试，不能称模型已经学会识别这些障碍物并规划绕行。

截图中的“相同训练示范数据”无法在不重新训练的条件下替不同来源 checkpoint 实现。U-ACT 与 RAIN 共享原始提议网络，官方 PPO 的训练来源和预算不同；本报告比较的是这些现成部署方案，不能据此宣布不同算法本身的排名。

本轮 PPO 使用六维姿态增量版本；此前项目中的 PPO 直接评测使用三维位置增量版本。U-ACT 也不是此前 xArm7 的 RGB ACT。两轮权重、种子和条件不同，不能解释成微调前后性能变化。此前结果没有被覆盖。

## 推理与数据审计

所有模型在运行前后逐张量哈希一致；禁止创建优化器。与 RAIN 作者未改动的单回合推理程序对照了四段固定状态历史：最大动作误差不超过 5.7e-7，修正次数完全相同。批量化只改变执行组织，不改变路由系数或修正规则。

已检查 300 个回合的状态、动作、连续性、终止分类、配对初始状态和原始模型文件。视频固定选择每组前三个测试种子，来自同一次运行保存的帧，没有为视频重跑或挑选更好布局。

## 文件

- `results/summary.json`：三组完整统计、运行时权重指纹。
- `results/episodes.csv`：300 个回合的逐回合指标。
- `results/<policy>/seed_*.npz`：实际输入状态、动作、T 覆盖率、控制器关节目标和初始物理状态。
- `results/videos/`：九段固定种子的回放；`manifest.json` 含哈希和帧数校验。
- `results/protocol.json`：冻结协议、种子、模型哈希、源码哈希和条件限制。
- `results/final_audit.json`、`results/paired_comparison.json`：完整性审计和配对区间。
- `results/algorithm_eligibility.json`：请求算法与实际模型的逐项对应及缺口。
- `interface_audit.json`：与作者推理逻辑的数值对照。
- `download_manifest.json`：原始模型与来源。

## 官方来源

- RAIN：https://github.com/rain-policy/RAIN ；模型：https://github.com/rain-policy/RAIN/releases/tag/v0.1.0
- PPO：https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations/tree/main/demos/PushT-v1/rl
- RNR-DP：https://github.com/zhuoqun-chen/rnrdp
- A2A：https://github.com/JIAjindou/A2A_Flow_Matching

服务器目录：`/home/catlab/pusht_multi_alg_direct_20261116`。本轮完成时间（北京时间）：{audit['finished_beijing']}。
"""
    (ROOT / "EVALUATION_REPORT.md").write_text(report, encoding="utf-8")
    with tarfile.open(ROOT / "evaluation_delivery.tar.gz", "w:gz") as archive:
        for name in ["results", "preflight", "interface_audit.json", "interface_audit_process.json",
                     "preflight_process.json", "evaluation_process.json", "logs", "EVALUATION_REPORT.md",
                     "download_manifest.json", "evaluate_frozen.py", "audit_inference.py", "analyze_results.py"]:
            archive.add(ROOT / name, arcname=name)
    dump(ROOT / "delivery_receipt.json", {"path": "evaluation_delivery.tar.gz", "sha256": sha(ROOT / "evaluation_delivery.tar.gz"),
          "bytes": (ROOT / "evaluation_delivery.tar.gz").stat().st_size, "audit": audit, "paired": paired})
    print(json.dumps({"audit": audit, "paired": paired, "delivery_bytes": (ROOT / "evaluation_delivery.tar.gz").stat().st_size}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
