"""Frozen UTK option sets, online routing and inference."""
import re, time
COARSE=[(1,7),(8,24),(25,47),(48,116)]
COHORTS=[(1,17),(18,29),(30,49),(50,116)]
SCALES=(8,16,32,64,116)
MODES=('direct','single_call_coarse_fine','crd')
SEED=20261130

def fine_bins(size):
    if not len(COARSE)<=size<=116:
        raise ValueError(f'unsupported granularity: {size}')
    bins=COARSE[:]
    while len(bins)<size:
        index=max(range(len(bins)),key=lambda i:bins[i][1]-bins[i][0])
        lo,hi=bins[index]
        middle=(lo+hi)//2
        bins[index:index+1]=[(lo,middle),(middle+1,hi)]
    assert [age for l,h in bins for age in range(l,h+1)]==list(range(1,117))
    return {i:pair for i,pair in enumerate(bins,1)}

def check_pair(ranges,index,age):
    lo,hi=ranges[index]
    return lo<=age<=hi

def age_id(age,ranges):
    return next(i for i in ranges if check_pair(ranges,i,age))

def group_of(bin_range):
    group=age_id(bin_range[0],dict(enumerate(COARSE,1)))
    assert COARSE[group-1][1]>=bin_range[1]
    return group

def split_nodes(ids,max_branch):
    width=min(max_branch,len(ids))
    each,more=divmod(len(ids),width)
    lo=0
    result=[]
    for i in range(width):
        hi=lo+each+int(i<more)
        result.append(ids[lo:hi])
        lo=hi
    assert [v for group in result for v in group]==ids
    return result

def format_choices(ranges,style):
    def describe(lo,hi):
        if style=='numeric':
            return str(lo) if lo==hi else f'{lo}-{hi}'
        return f'{lo} years old' if lo==hi else f'ages {lo} through {hi}'
    return '; '.join(f'{i}: {describe(lo,hi)}' for i,(lo,hi) in ranges.items())

PREFIX='Estimate the age of the person from their facial appearance. Age intervals are in years, with inclusive endpoints.'
SINGLE=' Answer with one option ID as an integer and nothing else.'
COARSE_RANGES=dict(enumerate(COARSE,1))

def parse_ints(raw,count):
    raw=raw.strip()
    pattern=r'([+-]?\d+)' if count==1 else r'([+-]?\d+)\s*,\s*([+-]?\d+)'
    m=re.fullmatch(pattern,raw)
    if not m:
        return None
    return tuple(int(x) for x in m.groups())

def decide(engine, image, method, bins, style, max_branch, calls):
    def query(title,ranges,context=''):
        call=engine.ask(image,f'{PREFIX} {context} {title}: {format_choices(ranges,style)}.{SINGLE}')
        call['candidates']={i:list(v) for i,v in ranges.items()}
        calls.append(call)
        values=parse_ints(call['raw'],1)
        if values is None:
            return None,'format'
        choice=values[0]
        if choice not in ranges:
            return None,'outside_options'
        call['selected']=choice
        return choice,'ok'
    if method=='direct':
        fine,status=query('Fine options',bins)
        return fine,None,status,[]
    if method=='single_call_coarse_fine':
        prompt=(f'{PREFIX} Coarse options: {format_choices(COARSE_RANGES,style)}. '
                f'Fine options: {format_choices(bins,style)}. '
                'Choose the coarse option first, then the fine option within it. '
                'Answer with two integer option IDs as coarse ID, fine ID and nothing else.')
        call=engine.ask(image,prompt)
        call['coarse_candidates']={i:list(v) for i,v in COARSE_RANGES.items()}
        call['candidates']={i:list(v) for i,v in bins.items()}
        calls.append(call)
        values=parse_ints(call['raw'],2)
        if values is None:
            return None,None,'format',[]
        coarse,fine=values
        if coarse not in COARSE_RANGES or fine not in bins:
            return None,None,'outside_options',[]
        return fine,coarse,'ok',[]
    coarse,status=query('Coarse options',COARSE_RANGES)
    if coarse is None:
        return None,None,status,[]
    current=[i for i,bounds in bins.items() if group_of(bounds)==coarse]
    path=[list(COARSE_RANGES[coarse])]
    while len(current)>1:
        context=f'The previously selected range is {path[-1][0]}-{path[-1][1]} years.'
        if len(current)<=max_branch:
            fine,status=query('Fine options',{i:bins[i] for i in current},context)
            if fine is not None:
                path.append(list(bins[fine]))
            return fine,coarse,status,path
        children=dict(enumerate(split_nodes(current,max_branch),1))
        ranges={i:(bins[group[0]][0],bins[group[-1]][1]) for i,group in children.items()}
        selected,status=query('Narrower options',ranges,context)
        if selected is None:
            return None,coarse,status,path
        current=children[selected]
        path.append(list(ranges[selected]))
    return current[0],coarse,'ok',path

class Engine:
    def __init__(self,args):
        import torch
        from PIL import Image
        import transformers
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        torch.manual_seed(SEED)
        if torch.cuda.device_count()!=(1 if args.device=='cuda' else 0):
            raise RuntimeError('expected one visible GPU in CUDA mode or zero in CPU mode')
        self.torch=torch
        self.device=args.device
        self.image=Image
        self.dtype=torch.float32 if args.device=='cpu' else torch.bfloat16
        self.processor=AutoProcessor.from_pretrained(args.weights,local_files_only=True,use_fast=False,max_pixels=args.max_pixels,min_pixels=3136)
        self.model=Qwen2_5_VLForConditionalGeneration.from_pretrained(args.weights,local_files_only=True,torch_dtype=self.dtype,
            device_map={'':args.device},attn_implementation='sdpa').eval()
        self.model.generation_config.do_sample=False
        self.model.generation_config.temperature=None
        self.cap=args.max_new_tokens

    def sync(self):
        if self.device=='cuda':
            self.torch.cuda.synchronize()

    def ask(self,image,prompt):
        self.sync()
        begin=time.perf_counter()
        messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':prompt}]}]
        text=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        inputs=self.processor(text=[text],images=[image],return_tensors='pt').to(self.device)
        input_len=int(inputs.input_ids.shape[1])
        visual=int((inputs.input_ids==self.model.config.image_token_id).sum())
        with self.torch.inference_mode():
            output=self.model.generate(**inputs,max_new_tokens=self.cap,do_sample=False)
        self.sync()
        tokens=output[0,input_len:]
        raw=self.processor.decode(tokens,skip_special_tokens=True)
        return dict(prompt=prompt,raw=raw,input_tokens=input_len,image_tokens=visual,generated_tokens=len(tokens),
                    reached_token_cap=len(tokens)==self.cap,seconds=time.perf_counter()-begin)

INSTRUCTIONS = {
    'direct': 'Choose the most likely fine category from the candidates. Return its ID as a single integer, with no extra text.',
    'coarse_fine': 'Choose the coarse category first, then the fine category within it. Return only their integer IDs separated by a comma.',
}

def prompt(k,m):
 return f'{PREFIX} Coarse options: {format_choices(COARSE_RANGES,"numeric")}. Fine options: {format_choices(fine_bins(k),"numeric")}. '+INSTRUCTIONS[m]
keys={'D16':(16,'direct'),'G16':(16,'coarse_fine'),'D116':(116,'direct'),'G116':(116,'coarse_fine')}
prompts={c:prompt(*v) for c,v in keys.items()}
def score(c,call,age):
 k,m=keys[c];two=m=='coarse_fine';bins=fine_bins(k);gold=age_id(age,bins)
 ids=parse_ints(call['raw'],2 if two else 1)
 valid=ids is not None and ids[-1] in bins and (not two or ids[0] in COARSE_RANGES)
 pred=ids[-1] if valid else None
 return dict(K=k,method=m,gold=gold,pred=pred,valid=valid,correct=pred==gold,coarse_consistent=(ids[0]==group_of(bins[pred])) if two and valid else None)
