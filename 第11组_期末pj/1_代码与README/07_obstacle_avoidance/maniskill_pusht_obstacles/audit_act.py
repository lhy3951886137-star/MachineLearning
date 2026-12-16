"""CPU-only zero-update audit before data collection or state-ACT training."""
import torch
from common import save, now
from state_act import initialize, loss
from act.detr.detr_vae import DETRVAE


def main():
    torch.set_num_threads(4)
    stats = dict(state_mean=[0.]*43, state_std=[1.]*43, action_mean=[0.]*3, action_std=[1.]*3)
    results = {}
    for branch in ['official', 'transfer']:
        model = initialize(branch, stats).eval()
        x, actions = torch.randn(2, 43), torch.randn(2, 50, 3)
        empty = torch.zeros(2, 50, dtype=torch.bool)
        with torch.no_grad():
            torch.manual_seed(150)
            baseline = DETRVAE.forward(model.model, x, actions)[0]
            torch.manual_seed(150)
            extended = model(x, actions, empty)[0]
            parity = float((baseline-extended).abs().max())
            assert parity <= 1e-6
            padding = empty.clone()
            padding[:, 25:] = True
            changed = actions.clone()
            changed[padding] = 999
            torch.manual_seed(151)
            a = model(x, actions, padding)[0]
            torch.manual_seed(151)
            b = model(x, changed, padding)[0]
            future_error = float((a-b).abs().max())
            assert future_error <= 1e-6
            prior = model.predict(x)
            assert prior.shape == (2, 50, 3) and torch.isfinite(prior).all()
        model.train()
        output = model(x, actions, padding)
        total, l1, kl = loss(model, output, actions, padding)
        total.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        results[branch] = dict(upstream_all_valid_output_error=parity, padded_target_invariance_error=future_error,
                               finite_prior=True, finite_loss_and_gradients=True, parameters=sum(p.numel() for p in model.parameters()))
        del model
    assert results['official']['parameters'] == results['transfer']['parameters']
    out = dict(status='PASS', optimizer_updates=0, CPU_only=True, checked_beijing=now(), branches=results,
               official_branch='Official state-ACT implementation, random initialization; no official pretrained ACT weight is claimed',
               transfer_branch='Same target state-ACT architecture with explicit compatible tensor transfer from nonofficial 2D RGB ACT',
               observation='Identical43D simulation state; no image input; not directly comparable to prior xArm7 RGB reaching experiment')
    save('artifacts/act_interface_audit.json', out)
    print(out, flush=True)


if __name__ == '__main__':
    main()
