"""Matched official state-ACT computation with explicit padding and transfer audit."""
import sys
from types import SimpleNamespace
import torch
from torch import nn
from common import ROOT, save, sha

sys.path.insert(0, str(ROOT/'vendor/maniskill_official/examples/baselines/act'))
from act.detr.detr_vae import DETRVAE, build_encoder
from act.detr.transformer import build_transformer

K = 50


class MaskedDETRVAE(DETRVAE):
    def forward(self, state, actions=None, padding=None):
        if actions is None:
            return super().forward(state)
        batch = len(state)
        cls = self.cls_embed.weight[None].expand(batch, -1, -1)
        tokens = torch.cat([cls, self.encoder_state_proj(state)[:, None], self.encoder_action_proj(actions)], 1).transpose(0, 1)
        if padding is None:
            padding = torch.zeros(batch, K, dtype=torch.bool, device=state.device)
        mask = torch.cat([torch.zeros(batch, 2, dtype=torch.bool, device=state.device), padding], 1)
        encoded = self.encoder(tokens, pos=self.pos_table.detach().transpose(0, 1), src_key_padding_mask=mask)[0]
        mu, logvar = self.latent_proj(encoded).chunk(2, dim=-1)
        latent = self.latent_out_proj(mu + (logvar*0.5).exp()*torch.randn_like(mu))
        hidden = self.transformer(None, None, self.query_embed.weight, None, latent, self.input_proj_robot_state(state), self.additional_pos_embed.weight)[0]
        return self.action_head(hidden), [mu, logvar]


class StateACT(nn.Module):
    def __init__(self, statistics=None):
        super().__init__()
        # Width/layers match the nonofficial checkpoint; both branches use these identical settings.
        args = SimpleNamespace(hidden_dim=512, dropout=0.1, nheads=8, dim_feedforward=3200, enc_layers=4, dec_layers=1, pre_norm=False)
        self.model = MaskedDETRVAE(None, build_transformer(args), build_encoder(args), 43, 3, K)
        statistics = statistics or dict(state_mean=[0.]*43, state_std=[1.]*43, action_mean=[0.]*3, action_std=[1.]*3)
        for name, value in statistics.items():
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32))

    def forward(self, state, actions=None, padding=None):
        assert state.ndim == 2 and state.shape[-1] == 43
        norm_state = (state-self.state_mean)/self.state_std
        norm_action = None if actions is None else (actions-self.action_mean)/self.action_std
        return self.model(norm_state, norm_action, padding)

    @torch.inference_mode()
    def predict(self, state):
        assert not self.training
        prediction, _ = self(state)
        return prediction*self.action_std+self.action_mean


def initialize(branch, statistics):
    torch.manual_seed(42)
    model = StateACT(statistics)
    if branch == 'official':
        return model
    assert branch == 'transfer'
    from safetensors.torch import load_file
    path = ROOT/'vendor/nonofficial_act/model.safetensors'
    assert sha(path) == '0ab8605806082228ba0ac215d7cfda0c1d6f14dbf77a80eb7eb5c3927f8e8930'
    weights = {k.removeprefix('model.'): v for k, v in load_file(str(path), device='cpu').items() if k.startswith('model.')}
    target = model.model.state_dict()
    mapping = {}
    for name in target:
        if name.startswith('transformer.encoder.'):
            source = name.removeprefix('transformer.')
        elif name.startswith('transformer.decoder.'):
            source = name.removeprefix('transformer.')
        elif name.startswith('encoder.layers.'):
            source = 'vae_'+name
        else:
            roots = {'query_embed':'decoder_pos_embed', 'cls_embed':'vae_encoder_cls_embed',
                     'latent_proj':'vae_encoder_latent_output_proj', 'latent_out_proj':'encoder_latent_input_proj',
                     'additional_pos_embed':'encoder_1d_feature_pos_embed'}
            root, _, suffix = name.partition('.')
            source = roots.get(root, '__not_transferred__')+'.'+suffix
        if source in weights and weights[source].shape == target[name].shape:
            mapping[name] = source
    shared = {name:weights[source] for name, source in mapping.items()}
    result = model.model.load_state_dict(shared, strict=False)
    expected_new = {root+'.'+field for root in ['action_head', 'input_proj_robot_state', 'encoder_state_proj', 'encoder_action_proj'] for field in ['weight', 'bias']} | {'pos_table'}
    assert set(result.missing_keys) == expected_new and not result.unexpected_keys, result
    save('artifacts/nonofficial_act_transfer_audit.json', dict(status='PASS', source_sha256=sha(path),
        compatible_tensors=len(shared), retained_values=sum(v.numel() for v in shared.values()), target_values=sum(v.numel() for v in target.values()),
        mapping=mapping, fresh_tensors=sorted(expected_new), discarded='RGB backbone/image projections and original 2D normalizers; state/action interfaces rebuilt',
        target='Official ManiSkill state-ACT computation, common512/4encoder/1decoder/50query architecture for both branches',
        optimizer_updates=0, not_a_pretrained_43D_state_policy=True))
    return model


def loss(model, output, actions, padding):
    predicted, (mu, logvar) = output
    normalized = (actions-model.action_mean)/model.action_std
    valid = (~padding).unsqueeze(-1)
    per_sequence = ((predicted-normalized).abs()*valid).sum((1, 2))/(valid.sum((1, 2))*3).clamp_min(1)
    l1 = per_sequence.mean()
    kl = (-0.5*(1+logvar-mu.square()-logvar.exp())).sum(-1).mean()
    total = l1+10*kl
    assert torch.isfinite(total)
    return total, l1, kl
