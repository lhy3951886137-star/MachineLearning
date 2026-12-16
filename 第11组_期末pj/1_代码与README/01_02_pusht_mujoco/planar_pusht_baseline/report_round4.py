"""Generate a progress report from existing results only, never execute a model."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent


def get(p):
    path=ROOT/p
    return json.loads(path.read_text()) if path.exists() else None


def main():
    s=get('artifacts/round4_status.json') or {};lines=['# 第四轮：标准 CNN Diffusion Policy 与精细推动', '',
        f"当前状态：{s.get('status','preparation')}；阶段：{s.get('stage','preparation')}。",'',
        '先评测官方预训练 RGB CNN＋U-Net D0，通过接口和闭环门槛后只训练一个标准 D1（seed42）。原六个 ACT 权重冻结，最多使用物理 GPU4、7；暂不启动其他算法或模型网格。', '',
        'D0/D1：两帧96×96 RGB和推动器位置，K=16、H=8、100步DDPM、绝对目标[x,y]。D1用原164条训练示范，21条验证，训练集单独拟合limits归一化；完整官方3050epoch预算。', '',
        '## 官方模型接口审计']
    a=get('artifacts/interface_audit.json')
    if a:lines.extend([f"状态：{a['status']}；时序抽查{a['sequence_alignment_checks']}项；归一化往返误差{a['train_only_normalization_roundtrip_max_px']:.6g}px。",f"公开训练90条与本地划分交集：{a['public_data_overlap']}。D0作为外部参考，不属于同164条数据比较。"])
    else:lines.append('待官方权重下载完成后严格加载EMA并审计。')
    lines.extend(['','## D0及冻结ACT统一验收','', '|模型|回合数|成功率|最大覆盖率|反转|动作变化px|覆盖率下降|角速度变化rad/s|','|---|---:|---:|---:|---:|---:|---:|---:|'])
    for m in ['A0','A1','D0']:
        q=get(f'outputs/{m}/acceptance/summary.json')
        if q:lines.append(f"|{m}|{q['n']}|{q['success']:.1%}|{q['max_coverage']:.4f}|{q['pusher_direction_reversals']:.2f}|{q['action_total_variation_px']:.2f}|{q['coverage_cumulative_decline']:.4f}|{q['block_angular_velocity_total_variation_rad_s']:.4f}|")
    lines.extend(['','830000系列为本轮接入验收/诊断集，不能当作所有后续模型冻结后的独立测试。910000–910049在最终冻结前封存。官方文件名0.884是平均最大reward，不是成功率。'])
    p=get('runs/D1_rgb_cnn_s42/progress.json');v=get('runs/D1_rgb_cnn_s42/validation.json')
    lines.extend(['','## 单一标准D1'])
    if p:lines.append(f"步数{p['step']}/{p['total_steps']}，epoch{p['epoch']}/{p['total_epochs']}，最新噪声预测损失{p['loss']:.7f}。")
    else:lines.append('尚未开始；公开模型验收通过后启动。')
    if v:lines.append(f"最近开发集：成功率{v['success']:.1%}，平均最大覆盖率{v['max_coverage']:.4f}；历史最佳覆盖率{v['best_max_coverage']:.4f}，epoch{v['best_epoch']}。")
    lines.extend(['','## Near-Goal 数据准备'])
    n=get('near_goal/quality_report.json')
    if n:lines.extend([f"质量状态{n['status']}；{n['samples']}个窗口，来自{n['source_episodes']}条原训练示范。",f"覆盖率分层{n['coverage_bins']}：{n['coverage_counts']}。",'保留原轨迹身份；尾段未来动作有效掩码保存在train_indices.npz。成功示范尾段不能替代困难恢复示范；后续混合微调必须显式屏蔽填充动作。'])
    lines.extend(['','## 后续门槛与位置','',
        '标准D1验证通过后，再逐一增加Predicted-Keypoint几何基线和Near-Goal混合微调；混合微调需与等更新预算的原数据继续训练配对。多候选轨迹评分仍为条件后续阶段。',
        '真值位姿/速度仅作标签和诊断；任何真值MPC或真值关键点结果必须标记为Oracle参考。',
        f'服务器根目录：{ROOT}。协议与审计在artifacts/，权重在public/和runs/，同次原始执行帧在outputs/，Near-Goal索引与质量报告在near_goal/。',
        '官方代码：https://github.com/real-stanford/diffusion_policy',
        '公开检查点：https://diffusion-policy.cs.columbia.edu/data/experiments/image/pusht/diffusion_policy_cnn/train_0/checkpoints/'])
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
