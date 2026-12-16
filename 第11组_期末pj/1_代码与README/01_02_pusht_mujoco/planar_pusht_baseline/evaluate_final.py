"""One frozen canonical policy, the previously sealed final cohort, same-run RGB."""
import argparse
from dp_common import ROOT, read, save, sha
from final_common import ensure_final, initialize_final, load_final
from evaluate_dp import evaluate


def main(label):
    initialize_final();spec=ensure_final()
    audit=read(ROOT/'artifacts/final_interface_audit.json');assert audit['status']=='PASS'
    unseal=read(ROOT/'artifacts/final_test_unseal.json')
    assert unseal['protocol_sha256']==sha(ROOT/'artifacts/final_protocol.json')
    assert label in spec['unique_evaluations']
    folder=ROOT/'outputs/final'/label;manifest=dict(label=label,protocol_sha256=unseal['protocol_sha256'],
        model_catalog_sha256=sha(ROOT/'artifacts/final_model_catalog.json'),seeds=spec['cohort'],
        batch_size=5,max_steps=300,raw_frames_same_execution=True)
    if (folder/'summary.json').exists():
        assert read(folder/'input_manifest.json')==manifest
        for seed in spec['cohort']:
            assert (folder/f'seed_{seed}.json').exists() and (folder/f'seed_{seed}.npz').exists()
        return
    assert not folder.exists(),'Partial final execution must be preserved and explicitly reviewed before retry'
    save(folder/'input_manifest.json',manifest)
    model,kind,stats,item=load_final(label)
    result=evaluate(model,spec['cohort'],folder,kind=kind,stats=stats,
        checkpoint_sha=item['checkpoint_sha256'],record=True,batch_size=5,max_steps=300)
    save(folder/'complete.json',dict(status='complete',label=label,n=50,checkpoint_sha256=item['checkpoint_sha256'],
        protocol_sha256=manifest['protocol_sha256'],same_run_raw_frames=True,summary=result))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--model',required=True)
    main(parser.parse_args().model)
