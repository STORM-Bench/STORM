"""Sequential replay of the two interleaved test shards on one GPU."""
import argparse, json
from collections import defaultdict
from pathlib import Path
from prepare import sha
import torch
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
from protocol import protocol,parse
from train import open_rgb


p=argparse.ArgumentParser(description=__doc__)
for name in ('model','data','out'):
    p.add_argument('--'+name,type=Path,required=True)
args=p.parse_args()
checkpoint=args.model.resolve(strict=True)
audit=json.loads((args.data/'data_audit.json').read_text())
cell=audit['cell']
test=args.data/'test.jsonl'
if sha(test)!=audit['files']['test.jsonl']['sha256']:
    raise ValueError('Unexpected test manifest')
by_ds=defaultdict(list)
with test.open(encoding='utf-8') as f:
    for line in f:
        row=json.loads(line)
        by_ds[row['dataset']].append({k:row[k] for k in ('image_path','item_key')})
device='cuda:0'
torch.cuda.set_device(device)
proc=AutoProcessor.from_pretrained(checkpoint,local_files_only=True)
proc.tokenizer.padding_side='left'
proc.image_processor.size={'shortest_edge':3136,'longest_edge':602112}
model=Qwen2_5_VLForConditionalGeneration.from_pretrained(checkpoint,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).to(device).eval()
def generate(ds,rows):
    query=protocol(ds,cell)[0]
    message=[{'role':'user','content':[{'type':'image'},{'type':'text','text':query}]}]
    prompt=proc.apply_chat_template(message,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    images=[open_rgb(r['image_path']) for r in rows]
    inputs=proc(text=[prompt]*len(rows),images=images,return_tensors='pt',padding=True).to(device)
    with torch.inference_mode():
        ans=model.generate(**inputs,do_sample=False,num_beams=1,max_new_tokens=64,use_cache=True)
    ids=ans[:,inputs.input_ids.shape[1]:]
    return proc.batch_decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)


with args.out.open('x',encoding='utf-8') as stream:
    for ds,shard in sorted(by_ds.items()):
        for rank in (0,1):
            rows=shard[rank::2]
            for i in range(0,len(rows),8):
                block=rows[i:i+8]
                try:
                    raw=generate(ds,block)
                except torch.cuda.OutOfMemoryError:
                    raw=None
                if raw is None:
                    torch.cuda.empty_cache()
                    raw=[generate(ds,[r])[0] for r in block]
                for r,answer in zip(block,raw,strict=True):
                    print(json.dumps(dict(dataset=ds,item_key=r['item_key'],cell=cell,raw=answer)),file=stream)
        stream.flush()
        print(ds,len(shard))
