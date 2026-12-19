"""Export private keyed scores by running each system in its own environment."""
import argparse
import csv
import importlib
import json
import math
from pathlib import Path

from content import open_rgb
from continuation import digit_ids
from prepare import DOMAINS, sha
from protocol import protocol


def scorer(path):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    path = path.resolve(strict=True)
    proc = AutoProcessor.from_pretrained(path,local_files_only=True)
    digits = digit_ids(proc.tokenizer)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa'
    ).to('cuda').eval()

    @torch.inference_mode()
    def score(ds, image):
        cap = 1204224 if ds in DOMAINS['IQA'] else 602112
        proc.image_processor.size = {'shortest_edge':3136,'longest_edge':cap}
        prompt = protocol(ds,'direct_numeric')[0]
        chat = [{'role':'user','content':[{'type':'image'},{'type':'text','text':prompt}]}]
        text = proc.apply_chat_template(chat,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        batch = proc(text=[text],images=[image],return_tensors='pt').to('cuda')
        logits = model(**batch,use_cache=False,logits_to_keep=1).logits[0,-1,digits].float()
        return (logits.softmax(-1) * torch.arange(5,device=logits.device)).sum().item()
    return score


def two_views(ds, image, score, maximum):
    from PIL import ImageOps
    if image.mode != 'RGB':
        raise ValueError('Expected RGB')
    mirrored = ImageOps.mirror(image)
    values = [float(score(ds, im)) for im in (image,mirrored)]
    if not all(math.isfinite(x) and 0 <= x <= maximum for x in values):
        raise ValueError('Invalid scalar score')
    return values


def export(data, out, score, method):
    test = data/'test.jsonl'
    audit = json.loads((data/'data_audit.json').read_text())
    if sha(test) != audit['files']['test.jsonl']['sha256']:
        raise ValueError('Changed test manifest')
    seen = set()
    with test.open(encoding='utf-8') as src, out.open('x', newline='', encoding='utf-8') as dest:
        writer = csv.writer(dest)
        writer.writerow(['dataset','item_key',method,method+'_mirror'])
        for line in src:
            row = json.loads(line)
            ds = row['dataset']
            if ds not in DOMAINS['IQA']+DOMAINS['IAA']:
                continue
            k = ds,row['item_key']
            if k in seen:
                raise ValueError('Duplicate test key')
            seen.add(k)
            with open_rgb(row['image_path']) as image:
                writer.writerow([*k,*two_views(ds,image,score,4 if method=='storm' else 1)])
    if not seen:
        raise ValueError('No rating images')
    print(method,len(seen))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('out', type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--storm',type=Path)
    g.add_argument('--qalign',metavar='MODULE:FUNCTION',help='Trusted local callback (dataset, RGB image) -> scalar')
    a = p.parse_args()
    if a.storm:
        export(a.data,a.out,scorer(a.storm),'storm')
    else:
        module,fn = a.qalign.split(':')
        export(a.data,a.out,getattr(importlib.import_module(module),fn),'qalign')
