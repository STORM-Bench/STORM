"""Single-process regression checks with generated inputs and no model download."""
import contextlib
import io
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from batches import schedule
from continuation import soft, project, rate
import local_splits
import paired
import prepare
import ratings
import score
from views import two_views


def cli(main, *args):
    capture = io.StringIO()
    with patch.object(sys, 'argv', ['check',*map(str,args)]), contextlib.redirect_stdout(capture):
        main()
    return capture.getvalue()


class Workflows(unittest.TestCase):
    def test_updates(self):
        for n,world,steps,count in [(527520,6,2061,22667),(131072,6,512,5632),
                                   (123179,2,482,15398),(41937,2,164,5243),
                                   (38607,2,151,4826),(9836,2,39,1230),(32799,2,129,4100)]:
            order = range(n)
            plans = [schedule(order,world,r) for r in range(world)]
            batches,ends = plans[0]
            self.assertEqual((len(batches),len(ends)), (count,steps))
            self.assertTrue(all(e==ends and len(b)==count for b,e in plans))
            start = 0
            for i,stop in enumerate(sorted(ends)):
                local = [[x for batch in b[start:stop] for x in batch] for b,_ in plans]
                self.assertEqual(sorted(sum(local,[])),list(order[256*i:256*i+256]))
                # Uneven local token counts. FSDP averages per-rank gradients.
                tokens = sum(sum(x%7+1 for x in part) for part in local)
                grad = [sum(x%13-4 for x in part) for part in local]
                self.assertAlmostEqual(sum(g/256 for g in grad)/world*world*256/tokens,sum(grad)/tokens)
                start = stop
            if world==6:
                self.assertEqual([len(b[-1]) for b,_ in plans],[4,4,2,2,2,2])

    def test_targets(self):
        q = soft('AVA','1 0 0 0 0 0 0 0 0 1','')
        self.assertEqual(q,[.5,0,0,0,.5])
        self.assertEqual(soft('SPAQ','',49),project(2))
        self.assertEqual(soft('TAD66K','',9.3),project(4))
        self.assertEqual(soft('ChallengeDB','',3.42),project(0))
        self.assertIsNone(soft('Morph','',''))
        with self.assertRaises(ValueError):
            soft('AVA','0 '*10,'')
        self.assertAlmostEqual(rate(25),2e-6)
        self.assertLess(rate(511),rate(27))
        z = np.array([.1,.2,.5,.6,-.1,3.,2.])
        logp = z-np.log(np.exp(z).sum())
        loss = -logp[2]+.5*(z[2]-np.dot(z[:5],q))
        self.assertAlmostEqual(loss,-.5*(logp[2]+np.dot(q,logp[:5])))

    def test_undefined(self):
        key = ('UTK','fake')
        bad = {key:dict(cell='direct_numeric',raw='???')}
        r = paired.intervals({key:dict(target=20)},bad,bad,8)
        self.assertEqual(r['by_dataset']['UTK']['undefined_mae'],8)
        self.assertIsNone(r['by_dataset']['UTK']['mae'])

    def test_local(self):
        with TemporaryDirectory(dir='.') as tmp:
            p = Path(tmp)
            a = p/'members.csv'
            a.write_text('split,dataset,original_basename\nfull,AVA,a.png\nfull,AVA,b.png\n'
                         'lite,AVA,b.png\ntest,AVA,c.png\ntest,AVA,d.png\n')
            root = p/'keys'
            local_splits.convert(a,root)
            with self.assertRaises(ValueError):
                prepare.check(root)
            for i,k in enumerate('abcd'):
                Image.new('RGB',(4,3),(i%3,0,0)).save(p/(k+'.png'),compress_level=i)
            index = p/'index.csv'
            index.write_text('dataset,image_path,fine_label\n'+''.join('AVA,'+k+'.png,2\n' for k in 'abcd'))
            for s in ('lite','full'):
                cli(prepare.main,root,'--local','--index',index,'--out',p/s,'--split',s,'--cell','coarse_mixed')
                self.assertEqual(len((p/s/'train.jsonl').read_text().splitlines()),1+int(s=='full'))
            for k,raw in [('first','1'),('second','2')]:
                data = score.read(p/'lite'/'test.jsonl')
                (p/k).write_text(''.join(json.dumps(dict(dataset=d,item_key=x,cell='direct_numeric',raw=raw))+'\n' for d,x in data))
            out = json.loads(cli(score.main,p/'lite',p/'first','--against',p/'second',
                                 '--intervals','--exclude-training',p/'full'))
            self.assertEqual(out['first']['n'],2)
            self.assertEqual(out['content_audit']['rgb_matches'],1)
            self.assertEqual(out['sensitivity']['first']['n'],1)
            self.assertEqual(out['sensitivity']['paired_95']['micro_pp'],[100.,100.])
            self.assertEqual(out['second_minus_first']['by_dataset']['AVA']['delta_mae_common'],-1)
            a.write_text(a.read_text()+'test,AVA,A.PNG\n')
            with self.assertRaises(ValueError):
                local_splits.convert(a,p/'bad')

    def test_experts(self):
        with TemporaryDirectory(dir='.') as tmp:
            root = Path(tmp)
            gold = root/'test.jsonl'
            joint = root/'joint.jsonl'
            ds = sorted(prepare.META['counts'])
            groups = prepare.DOMAINS
            y = {d:prepare.spec(d)[1] for d in ds}
            def dump(path, rows):
                path.write_text(''.join(json.dumps(x)+chr(10) for x in rows))
            dump(gold,[dict(dataset=d,item_key='fake',target=y[d]) for d in ds])
            (root/'data_audit.json').write_text(json.dumps(dict(
                files={'test.jsonl':dict(sha256=prepare.sha(gold))})))
            def pred(d):
                return dict(dataset=d,item_key='fake',cell='coarse_mixed',
                            raw=prepare.response(d,'coarse_mixed',y[d]))
            dump(joint,[pred(d) for d in ds])
            full = json.loads(cli(score.main,root,joint))
            self.assertEqual(full['first']['n'],14)
            self.assertEqual(full['first']['datasets']['HistoricalColor']['correct'],1)
            for domain,members in groups.items():
                dump(root/domain,[pred(d) for d in members])
            args = [root,joint,'--domain-comparison','--against',*[root/x for x in groups]]
            paired = json.loads(cli(score.main,*args))
            self.assertEqual(paired['first']['n'],13)
            self.assertEqual(paired['second_minus_first']['macro_pp'],0)
            dump(root/'FAE',[pred('HistoricalColor')])
            with self.assertRaises(ValueError):
                cli(score.main,*args)

    def test_views(self):
        image = Image.new('RGB',(2,1))
        image.putpixel((0,0),(1,0,0))
        self.assertEqual(two_views('AVA',image,lambda d,im: im.getpixel((0,0))[0],1), [1.,0.])
        with TemporaryDirectory(dir='.') as tmp:
            ref,storm,q = (Path(tmp)/k for k in ('reference','storm','q'))
            keys = [(ds,i) for ds in ratings.MAIN for i in range(6)]
            ref.write_text('dataset,item_key,mos,main,rgb_match\n'+''.join(
                f'{d},{i},{i//2},1,{int(i==0)}\n' for d,i in keys))
            storm.write_text('dataset,item_key,storm,storm_mirror\n'+''.join(
                f'{d},{i},{i//2},{i//2}\n' for d,i in keys[::-1]))
            q.write_text('dataset,item_key,qalign,qalign_mirror\n'+''.join(
                f'{d},{i},{1-i//2/2},{1-i//2/2}\n' for d,i in keys))
            groups = ratings.align(ref,storm,q)
            with self.assertRaises(ValueError):
                ratings.analyze(groups,draws=10)
            result = ratings.analyze(groups,local=True,draws=40)
            self.assertEqual(result['main_no_rgb']['equal_dataset']['n'],30)
            self.assertAlmostEqual(result['main']['equal_dataset']['two_view']['SRCC']['delta'],2.)
            z = ratings.correlations(np.ones((4,5)))
            self.assertTrue(np.isnan(z).all())
            with q.open('a') as f:
                f.write('AVA,0,0,1\n')
            with self.assertRaises(ValueError):
                ratings.align(ref,storm,q)


if __name__ == '__main__':
    unittest.main()
