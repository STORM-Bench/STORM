"""Local tests use synthetic records. No image, model, accelerator or network required."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import age
import prepare as p
from run_age import plan, predict
from protocol import protocol, parse, response
from score import pair, summarize
from audit.scoring_rules.scoring import score as audit_score


class Dummy:
    """Emulate an engine that picks the first permitted option."""
    image = None

    def __init__(self):
        self.image = self

    def sync(self):
        pass

    def open(self, image):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def convert(self, mode):
        return self

    def ask(self, image, prompt):
        two = 'separated by a comma' in prompt or 'as coarse ID, fine ID' in prompt
        return dict(raw='1, 1' if two else '1',input_tokens=99,image_tokens=12,generated_tokens=3)


class Tests(unittest.TestCase):
    def test_targets(self):
        total = 0
        for ds in p.META['counts']:
            for c in p.CELLS:
                for y in protocol(ds,c)[1]:
                    text = response(ds,c,y)
                    parsed = parse(ds,c,text)
                    other = audit_score(ds,c,text,y)
                    self.assertEqual(parsed, (other['fine'],other['coarse']))
                    self.assertEqual(parsed[0],y)
                    total += 1
        self.assertEqual(total,1710)

    def test_key(self):
        self.assertEqual(p.item_key('UTK','É.jpg'),p.item_key('UTK','E\u0301.JPG'))
        self.assertEqual(p.item_key('UTK','A.PNG'),hashlib.sha256(b'storm-split-v1\x00UTK\x00a.png').hexdigest())
        self.assertNotEqual(p.item_key('UTK','A.PNG'),p.item_key('CACD','A.PNG'))

    def test_cut_points(self):
        for ds, splits in p.EDGES.items():
            for split, bounds in splits.items():
                for i, x in enumerate(bounds):
                    self.assertEqual(p.target(dict(dataset=ds,mos=str(x)),split),max(0,i-1))
        self.assertEqual(p.target(dict(dataset='Aesthetic',votes='5 4 2 4 5'),'test'),1)
        with self.assertRaises(ValueError):
            p.target(dict(dataset='UTK',fine_label='0'),'test')

    def test_private_join(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = root/'local.csv'
            index.write_text('dataset,image_path,fine_label\nUTK,x.jpg,7\nCACD,y.jpg,27\n',encoding='utf-8')
            for name in ('x.jpg','y.jpg'):
                (root/name).touch()
            selected = {'UTK','CACD'}
            x,y = p.item_key('UTK','X.JPG'),p.item_key('CACD','y.jpg')
            manifest = {'lite':[('CACD',y)], 'test':[('UTK',x)]}
            for cell in p.CELLS:
                audit = p.build(index,root/cell,cell,selected,manifest)
                self.assertEqual(audit['samples'],1)
                self.assertEqual(json.loads((root/cell/'test.jsonl').read_text())['target'],7)
                self.assertEqual(json.loads((root/cell/'train.jsonl').read_text())['response'],response('CACD',cell,27))
            for extra in ['', 'UTK,x.jpg,7\nUTK,x.jpg,7\n']:
                index.write_text('dataset,image_path,fine_label\n'+extra)
                with self.assertRaises(ValueError):
                    p.build(index,root/'bad',cell,selected,manifest)

    def test_metrics(self):
        t = {('UTK',str(i)):{'target':7} for i in range(3)}
        def answers(c,*texts):
            return {k:dict(cell=c,raw=s) for k,s in zip(t,texts,strict=True)}
        a = answers('direct_numeric','7','9','0')
        b = answers('coarse_numeric','1 | 7','0 | 7','bad')
        first = summarize(t,a,'direct_numeric')
        second = summarize(t,b,'coarse_numeric')
        self.assertEqual(first['datasets']['UTK']['explicit_out_of_range'],1)
        self.assertEqual(first['datasets']['UTK']['mae_valid'],1)
        self.assertEqual(second['datasets']['UTK']['conflicts'],1)
        self.assertEqual(second['datasets']['UTK']['other_invalid'],1)
        self.assertEqual(second['micro_acc'],2/3)
        self.assertEqual(pair(t,a,b)['by_dataset']['UTK']['delta_mae_common'],-1)
        with self.assertRaises(ValueError):
            summarize(t,{},'direct_numeric')

    def test_age_paths(self):
        for k in age.SCALES:
            bins=age.fine_bins(k)
            for j in bins:
                for style in ('text','numeric'):
                    for m in age.MODES:
                        class Chooser:
                            def ask(self,image,prompt):
                                if m=='direct':
                                    return {'raw':str(j)}
                                group=age.group_of(bins[j])
                                if m=='single_call_coarse_fine':
                                    return {'raw':f'{group}, {j}'}
                                if 'Coarse options:' in prompt:
                                    return {'raw':str(group)}
                                if 'Fine options:' in prompt:
                                    return {'raw':str(j)}
                                import re
                                weight=bins[j][0]
                                for option in prompt.split('Narrower options: ')[1].split('. Answer')[0].split('; '):
                                    ids=list(map(int,re.findall(r'\d+',option)))
                                    if ids[1]<=weight<=ids[-1]:
                                        return {'raw':str(ids[0])}
                                raise ValueError('Lost requested path')
                        fine,_,status,_=age.decide(Chooser(),None,m,bins,style,5,[])
                        self.assertEqual((fine,status),(j,'ok'))

    def test_shards_and_timing(self):
        row=dict(item_key='dummy',image_path='no_file',target=1)
        for matched in (True,False):
            rows = list(plan([row]*31,matched,3))
            self.assertEqual(len(rows),31)
            rank,sample,order=rows[0]
            scored=predict(Dummy(),sample,order,matched)
            self.assertEqual(len(scored),4 if matched else 30)
            self.assertTrue(all(r['correct'] for r in scored))


if __name__ == '__main__':
    unittest.main()
