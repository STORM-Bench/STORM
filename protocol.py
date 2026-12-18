"""Matched ordinal target vocabularies for the STORM-Lite factorial experiment."""
import re
from functools import lru_cache

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()
def words(n):
    if n < 20: return ONES[n]
    if n >= 100: return "one hundred" + (" " + words(n-100) if n > 100 else "")
    return TENS[n//10] + ("-" + ONES[n%10] if n%10 else "")

@lru_cache(None)
def spec(ds):
    if ds in ("AVA","TAD66K","Aesthetic"):
        return "aesthetic quality",0,["unacceptable","flawed","average","professional","excellent"],[1,2,4],["below average","average","above average"]
    if ds in ("SPAQ","ChallengeDB","KonIQ"):
        return "image quality",0,["bad","poor","fair","good","excellent"],[1,2,4],["below fair","fair","above fair"]
    if ds in ("Eyepacs","DeepDRiD","APTOS"):
        return "diabetic retinopathy severity",0,["no retinopathy","mild NPDR","moderate NPDR","severe NPDR","PDR"],[0,2,4],["normal","early","advanced"]
    if ds=="Adience":
        return "age group",0,["zero to two years","four to six years","eight to thirteen years","fifteen to twenty years","twenty-five to thirty-two years","thirty-eight to forty-three years","forty-eight to fifty-three years","over sixty years"],[1,3,5,7],["baby","teenager","adult","elder"]
    if ds=="HistoricalColor":
        return "decade",0,["nineteen thirties","nineteen forties","nineteen fifties","nineteen sixties","nineteen seventies"],[1,2,4],["early","mild","late"]
    lo,hi={"CACD":(14,62),"Morph":(16,77),"UTK":(1,116)}[ds]
    cuts,names=([7,24,47,hi],["baby","teenager","adult","elder"]) if ds=="UTK" else ([24,47,hi],["teenager","adult","elder"])
    return "age in years",lo,[words(n) for n in range(lo,hi+1)],cuts,names

def label(n,name,style):
    return {"numeric":str(n),"text":name,"mixed":f"{n} ({name})"}[style]

@lru_cache(None)
def protocol(ds,cell):
    mode,style=cell.split("_")
    task,lo,names,cuts,groups=spec(ds)
    fine={n:label(n,x,style) for n,x in enumerate(names,lo)}
    coarse={g:label(g,x,style) for g,x in enumerate(groups)}
    prompt=f"Estimate the {task} in this image. "
    if task=="age in years":
        prompt+=f"Fine labels are whole years from {lo} to {cuts[-1]}. "
    else:
        prompt+="Fine labels: "+", ".join(f"{i} = {x}" for i,x in enumerate(names,lo))+". "
    starts=[lo]+[x+1 for x in cuts[:-1]]
    prompt+="Coarse labels (fine IDs): "+", ".join(f"{i} = {g} ({a}-{b})" for i,(g,a,b) in enumerate(zip(groups,starts,cuts)))+". "
    prompt+={"numeric":"Use the numeric ID for each label. ","text":"Use only the English label name, spelling out ages in words. ","mixed":"Use the numeric ID followed by its English name in parentheses, spelling out ages in words in the name. "}[style]
    prompt+=("Return only the fine label." if mode=="direct" else "Return the coarse label, then a vertical bar, then the fine label.")
    return prompt,fine,coarse

def response(ds,cell,y):
    _,fine,coarse=protocol(ds,cell)
    g=next(i for i,hi in enumerate(spec(ds)[3]) if y<=hi)
    return (coarse[g]+" | " if cell.startswith("coarse_") else "")+fine[y]

def original_target(row):
    tail=row["response"].split(",")[-1]
    found=re.findall(r"\d+",tail)
    assert len(found)==1,(row,found)
    return int(found[0])

def norm(s):
    return " ".join(s.lower().strip().rstrip(".").replace("-"," ").split())

@lru_cache(None)
def inverse(ds,cell):
    _,fine,coarse=protocol(ds,cell)
    return ({norm(v):k for k,v in fine.items()},{norm(v):k for k,v in coarse.items()})

def parse(ds,cell,s):
    fine,coarse=inverse(ds,cell)
    parts=s.strip().split("|")
    if cell.startswith("coarse_"):
        if len(parts)!=2: return None,None
        return fine.get(norm(parts[1])),coarse.get(norm(parts[0]))
    return fine.get(norm(s)),None
