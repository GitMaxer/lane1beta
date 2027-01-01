"""Read-only source capability audit; never treats API presence as a native result."""
import argparse
import ast
import json
from pathlib import Path
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256

def audit(root):
    z=root/'ziwago'
    def names(path):
        tree=ast.parse((z/path).read_text())
        return {node.name for node in ast.walk(tree) if isinstance(node,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef))}
    sll=names('cortex/spiking_language.py')
    neuron=ast.parse((z/'core/neuron.py').read_text())
    neuron_kw={arg.arg for fn in ast.walk(neuron) if isinstance(fn,ast.FunctionDef) and fn.name=='step' for arg in fn.args.args+fn.args.kwonlyargs}
    flags={
        'sll_prediction': 'predict' in sll,
        'sll_learning': 'learn' in sll,
        'p389_research_readout_binding': 'bind_experimental_local_readout' in sll,
        'p389_threshold_offset': 'experimental_local_vth_offset' in neuron_kw,
        'scoped_synapse_credit_observer': (z/'core/local_credit_hooks.py').is_file(),
        'hmt9_skill_bank': (z/'core/native_harmonic_skill_binding.py').is_file(),
        'hmt12_graded_resonance': (z/'core/event_conditioned_graded_resonance.py').is_file(),
    }
    return {'scope':'source capability audit, no physical ticks','runtime':runtime_package_sha256(root),'capabilities':flags,'p389_required_interfaces_present':flags['p389_research_readout_binding'] and flags['p389_threshold_offset']}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);args=parser.parse_args()
    print(json.dumps(audit(args.root),indent=2,sort_keys=True))

if __name__=='__main__':main()
