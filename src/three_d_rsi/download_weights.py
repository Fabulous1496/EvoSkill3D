"""Download the pinned semantic models into the standard HF cache."""
import argparse
import json
from three_d_rsi.common import PROJECT

def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    from huggingface_hub import hf_hub_download,snapshot_download
    uni=json.loads((PROJECT/'configs/uni3d.json').read_text())
    hf_hub_download(uni['model_id'],uni['filename'],revision=uni['revision'])
    models=json.loads((PROJECT/'configs/vision_models.json').read_text())
    for spec in [models['dinov2']]:
        snapshot_download(spec['model_id'],revision=spec['revision'],allow_patterns=['*.json','*.safetensors'])

if __name__=='__main__':main()
