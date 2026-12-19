"""One seeded pass over STORM Lite or Full, with assistant-only next-token loss."""
import argparse, hashlib, json, math, os, random, shutil, time
from datetime import datetime,timedelta,timezone
from functools import partial
from pathlib import Path
from batches import schedule
from continuation import digit_ids, rate, BOUNDS
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, StateDictType, FullStateDictConfig
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.data import DataLoader
from content import open_rgb
from prepare import sha
from safetensors import safe_open
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLDecoderLayer,Qwen2_5_VLVisionBlock

TZ=timezone(timedelta(hours=8))
def now():return datetime.now(TZ)
def atomic(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)

class Collator:
    def __init__(self,proc):self.proc=proc
    def __call__(self,rows):
        if 'soft' not in rows[0]:
            return self.pack(rows)
        # Process separately to preserve the task-specific image budget in mixed batches.
        pieces = []
        for row in rows:
            size = self.proc.image_processor.size
            cap = 1204224 if row['dataset'] in ('SPAQ','ChallengeDB') else 602112
            try:
                self.proc.image_processor.size = {'shortest_edge':3136, 'longest_edge':cap}
                pieces.append(self.pack([row]))
            finally:
                self.proc.image_processor.size = size
        width = max(x['input_ids'].size(1) for x in pieces)
        fills = dict(target=-100, input_ids=self.proc.tokenizer.pad_token_id,
                     attention_mask=0, mm_token_type_ids=0, token_type_ids=0)
        merged = {}
        for k in pieces[0]:
            if k in fills:
                merged[k] = torch.cat([F.pad(x[k],(0,width-x[k].size(1)),value=fills[k]) for x in pieces])
            elif k in ('pixel_values','image_grid_thw'):
                merged[k] = torch.cat([x[k] for x in pieces])
            else:
                raise ValueError('Unsupported processor output: '+k)
        merged['soft'] = torch.tensor([r['soft'] or [0.]*5 for r in rows],dtype=torch.float32)
        return merged

    def pack(self,rows):
        proc=self.proc;tokenizer=proc.tokenizer
        images=[open_rgb(r['image_path']) for r in rows]
        messages=[[{'role':'user','content':[{'type':'image'},{'type':'text','text':r['query']}]}] for r in rows]
        texts=[proc.apply_chat_template(m,tokenize=False,add_generation_prompt=True,enable_thinking=False) for m in messages]
        batch=proc(text=texts,images=images,padding=True,return_tensors='pt')
        ids=[];targets=[];types=[]
        for j,row in enumerate(rows):
            n=int(batch.attention_mask[j].sum())
            prefix=batch.input_ids[j,:n].tolist()
            suffix=tokenizer.encode(row['response'],add_special_tokens=False)+[tokenizer.convert_tokens_to_ids('<|im_end|>')]
            assert n+len(suffix)<=2048 and len(suffix)>1,(row['dataset'],n,len(suffix))
            ids.append(prefix+suffix)
            targets.append([-100]*n+suffix)
            if 'mm_token_type_ids' in batch:types.append(batch.mm_token_type_ids[j,:n].tolist()+[0]*len(suffix))
        width=max(map(len,ids))
        def pad(x,fill):return torch.tensor([v+[fill]*(width-len(v)) for v in x])
        batch['input_ids']=pad(ids,tokenizer.pad_token_id)
        batch['attention_mask']=pad([[1]*len(v) for v in ids],0)
        if types:batch['mm_token_type_ids']=pad(types,0)
        batch['target']=pad(targets,-100)
        return dict(batch)

def train(args):
    BASE=args.model.resolve(strict=True)
    TMP=OUT=args.out
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
    dist.init_process_group('nccl',timeout=timedelta(minutes=30));world=dist.get_world_size()
    torch.manual_seed(42);random.seed(42);torch.set_num_threads(2)
    if world not in (2,6) or rank!=dist.get_rank():raise ValueError('Use a single host with two Lite or six Full ranks')
    if rank==0:OUT.mkdir(parents=True,exist_ok=False,mode=0o700)
    dist.barrier()
    audit=json.loads((args.data/'data_audit.json').read_text());manifest=args.data/'train.jsonl'
    scoring=audit['training_split']=='continuation'
    if scoring:
        if (world,audit['samples'],audit['cell'])!=(6,131072,'direct_numeric'):
            raise ValueError('Invalid scoring-model run')
    elif audit['training_split']=='full':
        if (world,audit['samples'],audit['cell'])!=(6,527520,'coarse_mixed'):
            raise ValueError('Expected six-rank Joint Full')
    elif audit['training_split']!='lite' or world!=2 or audit['samples'] not in (123179,41937,38607,9836,32799):
        raise ValueError('Expected two-rank Lite or a Lite domain')
    assert sha(manifest)==audit['mounted_sha256']
    with manifest.open() as f:data=[json.loads(line) for line in f]
    assert len(data)==audit['samples']
    per_step=256;micro=4
    accum=math.ceil(per_step/(micro*world));steps=math.ceil(len(data)/per_step)
    order=list(range(len(data)))
    if not scoring:random.Random(42).shuffle(order)
    proc=AutoProcessor.from_pretrained(BASE,local_files_only=True)
    proc.image_processor.size={'shortest_edge':3136,'longest_edge':602112}
    proc.tokenizer.padding_side='right'
    if scoring:digits=torch.tensor(digit_ids(proc.tokenizer),device=rank)
    net=Qwen2_5_VLForConditionalGeneration.from_pretrained(BASE,dtype=torch.float32,attn_implementation='sdpa',local_files_only=True)
    net.requires_grad_(True);net.train();net.config.use_cache=False
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    n=sum(p.numel() for p in net.parameters() if p.requires_grad);assert n>3_000_000_000 and n==sum(p.numel() for p in net.parameters())
    policy=partial(transformer_auto_wrap_policy,transformer_layer_cls={Qwen2_5_VLDecoderLayer,Qwen2_5_VLVisionBlock})
    net=FSDP(net,auto_wrap_policy=policy,mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,reduce_dtype=torch.float32,buffer_dtype=torch.bfloat16),
             device_id=rank,use_orig_params=True,limit_all_gathers=True)
    peak=2e-6 if scoring else 5e-6
    opt=torch.optim.AdamW(net.parameters(),lr=peak,weight_decay=0.01,foreach=False)
    cfg=dict(model='Qwen2.5-VL-3B-Instruct',cell=audit['cell'],datasets=audit['datasets'],samples=len(data),epoch=1,global_batch=256,
             microbatch=micro,grad_accum=accum,steps=steps,lr=5e-6,schedule='cosine, no warmup',optimizer='AdamW',weight_decay=0.01,seed=42,world=world,training_split=audit['training_split'],
             max_tokens=2048,max_pixels=602112,parameters=n,training='full',mode='BF16 compute, FP32 optimizer, FSDP FULL_SHARD',
             train_sha256=audit['mounted_sha256'],code_sha256=sha(Path(__file__)),resume=False)
    cfg.update(scope=audit.get('scope','unknown'), order_sha256=hashlib.sha256(json.dumps(order).encode()).hexdigest())
    if scoring:
        cfg.update(lr=peak,schedule='26 warmup steps then cosine',quality_max_pixels=1204224,
                   soft_mixture=.5,train_bounds=BOUNDS)
    key=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    start=0
    if rank==0:atomic(OUT/'train_config.json',cfg)
    batches,ends=schedule(order,world,rank)
    assert len(ends)==steps and max(ends)==len(batches)
    loader=DataLoader(data,batch_sampler=batches,collate_fn=Collator(proc),num_workers=3,prefetch_factor=2,pin_memory=True)
    total_batches=len(loader);size=torch.tensor([total_batches],device=rank);dist.all_reduce(size)
    assert size.item()==world*total_batches
    opt.zero_grad(set_to_none=True)
    tally=torch.zeros(3,device=rank,dtype=torch.float64)
    begin=time.monotonic();seen=min(len(data),start*per_step);session_seen=0;step=start
    log=(OUT/'progress.jsonl').open('a',buffering=1) if rank==0 else None
    for j,values in enumerate(loader,1):
        batch={k:v.to(rank,non_blocking=True) for k,v in values.items()}
        soft=batch.pop('soft',None)
        target=batch.pop('target')[:,1:]
        valid=target!=-100
        cols=valid.any(0).nonzero().flatten()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=net(**batch,use_cache=False,logits_to_keep=cols).logits
            labels=target.index_select(1,cols)
            loss=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),labels.reshape(-1),ignore_index=-100,reduction='sum')
        if scoring:
            # The hard CE already contains logsumexp over the entire vocabulary.
            # A normalized target changes only its linear term at the first digit.
            idx=labels.ne(-100).long().argmax(dim=1)
            rows=torch.arange(len(idx),device=rank)
            first=logits[rows,idx].float()
            y=labels[rows,idx]
            mask=soft.sum(dim=1)>0
            assert torch.isin(y[mask],digits).all()
            loss=loss+.5*((first[rows,y]-(first[:,digits]*soft).sum(dim=1))*mask).sum()
        # Keep the loss scale close to unity during backward, then exactly normalize by token count.
        (loss/per_step).backward()
        tally[0]+=loss.detach();tally[1]+=valid.sum();tally[2]+=target.shape[0]
        if j not in ends:continue
        dist.all_reduce(tally);tokens=tally[1].item();images=int(tally[2].item())
        assert tokens>0 and images==min(per_step,len(data)-seen)
        for p in net.parameters():
            if p.grad is not None:p.grad.mul_(world*per_step/tokens)
        norm=net.clip_grad_norm_(1.)
        assert torch.isfinite(norm).item() and torch.isfinite(tally).all().item()
        lr=rate(step) if scoring else 5e-6*.5*(1+math.cos(math.pi*step/steps))
        for group in opt.param_groups:group['lr']=lr
        opt.step();opt.zero_grad(set_to_none=True)
        step+=1;seen+=images;session_seen+=images
        elapsed=time.monotonic()-begin
        if rank==0:
            s=dict(time=now().isoformat(),step=step,total_steps=steps,samples=seen,loss=tally[0].item()/tokens,grad_norm=norm.item(),lr=lr,
                   images_per_second=session_seen/elapsed,session_elapsed_s=elapsed,peak_GiB=torch.cuda.max_memory_allocated(rank)/2**30)
            log.write(json.dumps(s)+'\n');print('PROGRESS',json.dumps(s),flush=True)
        tally.zero_()

    assert step==steps and seen==len(data)
    with FSDP.state_dict_type(net,StateDictType.FULL_STATE_DICT,FullStateDictConfig(offload_to_cpu=True,rank0_only=True)):
        full=net.state_dict()
    if rank==0:
        model=Qwen2_5_VLForConditionalGeneration.from_pretrained(BASE,dtype=torch.bfloat16,local_files_only=True)
        model.load_state_dict(full,strict=True);del full
        path=TMP/'final.partial';path.mkdir(exist_ok=True)
        model.eval();model.save_pretrained(path,safe_serialization=True,max_shard_size='2GB')
        proc.save_pretrained(path)
        index=json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
        for shard in set(index.values()):
            with safe_open(str(path/shard),framework='pt') as f:
                assert set(f.keys())=={k for k,v in index.items() if v==shard}
        path.rename(TMP/'final')
        atomic(OUT/'complete.json',dict(step=step,samples=seen,final_checkpoint='final',time=now().isoformat(),config_hash=key))
    dist.barrier();dist.destroy_process_group()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('model','data','out'):
        p.add_argument('--'+name,type=Path,required=True)
    train(p.parse_args())
