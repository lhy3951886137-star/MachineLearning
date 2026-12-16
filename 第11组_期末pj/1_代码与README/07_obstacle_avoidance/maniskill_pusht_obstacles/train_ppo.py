"""Registered official-initialized PPO obstacle training; GPU2 only."""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '2')
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
import json
import time
import numpy as np
import torch
from common import ROOT, read, save, sha, now, init_torch, prepare_sapien, gpu_snapshot
from official_ppo import load_official
from env_factory import make_env


def evaluate(agent, env, seeds):
    env = env.unwrapped
    # Rebuild the evaluation scene so no previous policy's contact-solver cache
    # survives into a paired rollout. Training partial resets remain unchanged.
    obs, _ = env.reset(seed=seeds, options=dict(reconfigure=True))
    active = torch.ones(len(seeds), dtype=torch.bool, device='cuda')
    success = torch.zeros_like(active)
    collision = torch.zeros_like(active)
    maximum = torch.zeros(len(seeds), device='cuda')
    terminal = torch.zeros_like(maximum)
    initial = obs.detach().cpu().numpy().copy()
    # Physics buffers remain mutable across reset; inference_mode must not wrap environment stepping.
    with torch.no_grad():
        for _ in range(150):
            action = agent.action(obs).clamp(-1, 1)
            action[~active] = 0
            obs, _, _, _, info = env.step(action)
            maximum = torch.maximum(maximum, torch.where(active, info['coverage'], torch.zeros_like(maximum)))
            done = active & (info['success'] | info['collision'] | (env._elapsed_steps >= 150))
            success[done] = info['success'][done]
            collision[done] = info['collision'][done]
            terminal[done] = info['coverage'][done]
            active &= ~done
            if not active.any():
                break
    return dict(n=len(seeds), success=float(success.float().mean()), collision=float(collision.float().mean()),
                maximum_coverage=float(maximum.mean()), terminal_coverage=float(terminal.mean())), initial


def save_checkpoint(path, agent, optimizer, iteration, step, best, config):
    p = ROOT/path
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix('.tmp.pt')
    torch.save(dict(agent={k:v.detach().cpu() for k,v in agent.state_dict().items()}, optimizer=optimizer.state_dict(),
                    iteration=iteration, environment_steps=step, best=best, protocol_sha256=sha(ROOT/'artifacts/rl_protocol.json'), config=config), temp)
    temp.replace(p)


def main():
    device = init_torch()
    prepare_sapien()
    from legacy_control import enable
    enable()
    config = read('artifacts/rl_protocol.json')
    manifest = read('artifacts/rl_source_manifest.json')
    for name, expected in manifest['files'].items():
        assert sha(ROOT/name) == expected, name
    assert read('artifacts/obstacle_interface_audit.json')['status'] == 'PASS'
    assert not (ROOT/'runs/ppo/progress.json').exists(), 'Existing PPO progress must be reviewed before any resume/restart'
    count, length = config['num_envs'], config['rollout_steps']
    batch = count*length
    iterations = config['environment_steps']//batch
    assert iterations*batch == config['environment_steps']
    agent = load_official(ROOT/'vendor/official_ppo.pt', 43).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=config['learning_rate'], eps=1e-5)
    training = make_env(count)
    validation = make_env(len(config['development_seeds']))
    u = training.unwrapped
    agent.eval()
    initial_metrics, initial_dev_state = evaluate(agent, validation, config['development_seeds'])
    np.savez_compressed(ROOT/'preflight/ppo_development_initial_states.npz', observations=initial_dev_state)
    best = dict(step=0, **initial_metrics)
    save('runs/ppo/best_validation.json', best)
    save_checkpoint('runs/ppo/best.pt', agent, optimizer, 0, 0, best, config)
    obs, _ = u.reset(seed=310000000)
    reset_counter = 1
    storage = {name:torch.zeros(shape, device=device) for name, shape in {
        'obs':(length,count,43), 'actions':(length,count,3), 'logprob':(length,count),
        'reward':(length,count), 'value':(length,count), 'bootstrap':(length,count), 'done':(length,count)}.items()}
    start = time.time()
    recent_success, recent_collision = [], []
    optimizer_updates = 0
    executed_environment_steps = 0
    try:
        for iteration in range(1, iterations+1):
            # Three actual cubes are always present; first25% gradually moves from far placements to the full distribution.
            u.curriculum = min(1.0, (iteration-1)/max(1, iterations*0.25))
            agent.eval()
            with torch.no_grad():
                for t in range(length):
                    storage['obs'][t] = obs
                    action, logp, _, value = agent.sample(obs)
                    storage['actions'][t], storage['logprob'][t], storage['value'][t] = action, logp, value
                    next_obs, reward, _, _, info = u.step(action.clamp(-1, 1))
                    executed_environment_steps += count
                    terminal = info['success'] | info['collision']
                    done = terminal | (u._elapsed_steps >= 150)
                    storage['reward'][t], storage['done'][t] = reward, done.float()
                    storage['bootstrap'][t] = agent.critic(next_obs).squeeze(-1)*(~terminal)
                    if done.any():
                        recent_success.extend(info['success'][done].float().cpu().tolist())
                        recent_collision.extend(info['collision'][done].float().cpu().tolist())
                        next_obs, _ = u.reset(seed=310000000+reset_counter, options=dict(env_idx=torch.where(done)[0]))
                        reset_counter += 1
                    obs = next_obs
                    assert torch.isfinite(obs).all() and torch.isfinite(reward).all()
            advantage = torch.zeros_like(storage['reward'])
            tail = torch.zeros(count, device=device)
            for t in reversed(range(length)):
                delta = storage['reward'][t]+config['gamma']*storage['bootstrap'][t]-storage['value'][t]
                tail = delta+config['gamma']*config['gae_lambda']*(1-storage['done'][t])*tail
                advantage[t] = tail
            returns = advantage+storage['value']
            flat = {k:v.flatten(0,1) for k,v in storage.items()}
            adv, ret = advantage.flatten(), returns.flatten()
            agent.train()
            losses = []
            for epoch in range(config['update_epochs']):
                order = torch.randperm(batch, device=device)
                kl_value = 0.0
                for idx in order.split(batch//config['minibatches']):
                    _, logp, entropy, value = agent.sample(flat['obs'][idx], flat['actions'][idx])
                    ratio = (logp-flat['logprob'][idx]).exp()
                    aa = adv[idx]
                    aa = (aa-aa.mean())/(aa.std(unbiased=False)+1e-8)
                    policy = torch.maximum(-aa*ratio, -aa*ratio.clamp(1-config['clip'],1+config['clip'])).mean()
                    value_loss = 0.5*((value-ret[idx])**2).mean()
                    total = policy+config['value_coefficient']*value_loss-config['entropy_coefficient']*entropy.mean()
                    assert torch.isfinite(total)
                    optimizer.zero_grad(set_to_none=True)
                    total.backward()
                    torch.nn.utils.clip_grad_norm_(agent.parameters(), config['max_grad_norm'], error_if_nonfinite=True)
                    optimizer.step()
                    optimizer_updates += 1
                    kl_value = float(((ratio-1)-(logp-flat['logprob'][idx])).mean().detach())
                    losses.append([float(policy.detach()),float(value_loss.detach()),float(entropy.mean().detach())])
                if kl_value > config['target_kl']:
                    break
            lr = config['learning_rate']*(1-0.9*iteration/iterations)
            for group in optimizer.param_groups:
                group['lr'] = lr
            step = iteration*batch
            if iteration % config['evaluation_interval_iterations'] == 0 or iteration == iterations:
                agent.eval()
                metrics, states = evaluate(agent, validation, config['development_seeds'])
                assert np.array_equal(states, initial_dev_state), 'Development initial observations changed'
                save('runs/ppo/validation.json', dict(step=step, **metrics))
                if (metrics['success'],metrics['maximum_coverage']) > (best['success'],best['maximum_coverage']):
                    best = dict(step=step, **metrics)
                    save('runs/ppo/best_validation.json', best)
                    save_checkpoint('runs/ppo/best.pt', agent, optimizer, iteration, step, best, config)
            if True:
                row = dict(stage='obstacle_PPO', environment_steps=step, target_environment_steps=config['environment_steps'], iteration=iteration, total_iterations=iterations,
                           optimizer_updates=optimizer_updates, policy_loss=np.mean(losses,axis=0)[0], value_loss=np.mean(losses,axis=0)[1], entropy=np.mean(losses,axis=0)[2], approximate_kl=kl_value,
                           train_success_last256=np.mean(recent_success[-256:]) if recent_success else None, train_collision_last256=np.mean(recent_collision[-256:]) if recent_collision else None,
                           best_development=best, curriculum=u.curriculum, elapsed_seconds=time.time()-start, transitions_per_second=step/max(1,time.time()-start), updated_beijing=now(), physical_gpu=2)
                save('runs/ppo/progress.json', row)
                print(row, flush=True)
            if True:
                save_checkpoint('runs/ppo/last.pt', agent, optimizer, iteration, step, best, config)
        result = dict(status='complete', environment_steps=config['environment_steps'], optimizer_updates=optimizer_updates, selected_step=best['step'], best_development=best,
                      checkpoint_sha256=sha(ROOT/'runs/ppo/best.pt'), protocol_sha256=sha(ROOT/'artifacts/rl_protocol.json'), completed_beijing=now())
        save('runs/ppo/train_complete.json', result)
        save('artifacts/ppo_teacher_decision.json', dict(accepted=best['success'] >= 0.5, minimum_development_success=0.5, best=best, note='Data collection must additionally pass continuous-trajectory quality gates'))
    except BaseException as error:
        save_checkpoint('runs/ppo/failure_checkpoint.pt',agent,optimizer,iteration,executed_environment_steps,best,config)
        save('runs/ppo/failure_execution.json',dict(error=repr(error),iteration=iteration,optimizer_updates=optimizer_updates,executed_environment_steps=executed_environment_steps,
             note='Checkpoint preserves learner state for explicit review; partial-rollout environment accounting must be audited before resume',updated_beijing=now()))
        raise
    finally:
        training.close()
        validation.close()


if __name__ == '__main__':
    main()
