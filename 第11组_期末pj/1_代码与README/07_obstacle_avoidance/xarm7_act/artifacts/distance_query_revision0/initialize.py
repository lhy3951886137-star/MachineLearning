"""Transfer and audit the exact user checkpoint before collecting/training."""
import torch
from common import ROOT,init_torch,save,sha,beijing
from actor import transfer_initialization,loss


def main():
    init_torch();a,audit=transfer_initialization();a=a.cuda().float().eval()
    obs=dict(state=torch.zeros(1,17,device='cuda'),images=torch.zeros(1,2,3,128,128,dtype=torch.uint8,device='cuda'))
    with torch.inference_mode():
        predicted=a.predict(obs);assert predicted.shape==(1,50,7) and torch.isfinite(predicted).all()
    try:a.predict(dict(obs,obstacle_centers=torch.zeros(3,3,device='cuda')))
    except AssertionError:pass
    else:raise AssertionError('Truth input boundary not enforced')
    a.train();target=torch.zeros(1,50,7,device='cuda');pad=torch.zeros(1,50,dtype=torch.bool,device='cuda');pad[:,30:]=True
    torch.manual_seed(42);out=a(obs,target,pad);total,l1,kl=loss(out,a,target,pad);total.backward()
    assert all(torch.isfinite(p.grad).all() for p in a.parameters() if p.grad is not None)
    a.zero_grad(set_to_none=True)
    with torch.no_grad():
        torch.manual_seed(123);x=a(obs,target,pad)[0]
        changed=target.clone();changed[:,30:]=1000.
        torch.manual_seed(123);y=a(obs,changed,pad)[0]
        err=float((x-y).abs().max());assert err<.0001,err
    (ROOT/'runs').mkdir(exist_ok=True)
    torch.save(dict(model=a.model.cpu().state_dict(),image_mean=a.image_mean.cpu(),image_std=a.image_std.cpu(),source_sha256=audit['checkpoint_sha256']),ROOT/'runs/initialization.pt')
    record=dict(status='PASS',checked_beijing=beijing(),transfer=audit,output_shape=list(predicted.shape),finite_training_loss=float(total.detach()),
        finite_L1=float(l1.detach()),finite_KL=float(kl.detach()),all_gradients_finite=True,future_padding_target_invariance_max_error=err,
        truth_input_rejected=True,optimizer_steps=0,initialization_sha256=sha(ROOT/'runs/initialization.pt'))
    save(ROOT/'artifacts/model_interface_audit.json',record);print(record,flush=True)


if __name__=='__main__':main()
