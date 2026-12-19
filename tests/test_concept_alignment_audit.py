import copy
import csv
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
from PIL import Image

from repairlab import concept_alignment as a

CONFIG = json.loads(Path('configs/concept_alignment_audit.json').read_text())


class ConceptAlignmentTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('node'), 'Node is required for synthetic JavaScript regression')
    def test_synthetic_csv_safety_json_and_delayed_cleanup(self):
        script = a.page([]).split('<script>', 1)[1].split('</script>', 1)[0]
        setup = r"""
global.Blob=require('buffer').Blob;
const values=['=1','+1','-1','@x','\tfoo','\nfoo','  =1','\x00+x',
              '\u00a0@x','ordinary "quoted", text',''];
const nodes=values.map((v,i)=>{const select={value:i===1?'+response':'present'};
 const input={get value(){return this.current;},
  set value(v){this.current=String(v).replace(/\r\n?/g,'\n');}};input.value=v;
 return {dataset:{pair:i===0?'=pair':'p_'+i},select,input,
 querySelector:s=>s==='select'?select:input};});
let blobs=[],revoked=[],timers=[],downloads=[],now=0,events=[];
const countElement={textContent:''};
global.document={querySelectorAll:()=>nodes,addEventListener:()=>{},
 getElementById:()=>countElement,
 createElement:()=>({click(){downloads.push(this.download);events.push('click:'+this.href);}})};
global.URL={createObjectURL:b=>{blobs.push(b);return 'blob:'+blobs.length;},
 revokeObjectURL:u=>{revoked.push(u);events.push('revoke:'+u);}};
global.setTimeout=(fn,ms)=>timers.push({fn,due:now+ms});
global.alert=message=>{throw Error(message);};
function advance(ms){now+=ms;const due=timers.filter(t=>t.due<=now);
 timers=timers.filter(t=>t.due>now);due.forEach(t=>t.fn());}
"""
        harness = r"""
(async()=>{
saveAnswers('csv');saveAnswers('json');
if(revoked.length||timers.length!==2||timers.some(t=>t.due!==60000))throw Error('cleanup timing');
advance(59999);
if(revoked.length)throw Error('early cleanup');
const text=await Promise.all(blobs.map(b=>b.text()));
const saved=JSON.parse(text[1]);saved[1].response='absent';
nodes.forEach(n=>{n.select.value='';n.input.value='changed';});
await restore({files:[{text:async()=>JSON.stringify(saved)}]});
if(nodes.some((n,i)=>n.input.value!==values[i]||n.select.value!==saved[i].response)||
 countElement.textContent!==nodes.length+' / '+nodes.length)throw Error('restore failed');
advance(1);
if(timers.length||events.join('|')!=='click:blob:1|click:blob:2|revoke:blob:1|revoke:blob:2')
 throw Error('download/cleanup order');
console.log(JSON.stringify({text,revoked,downloads,values}));
})().catch(e=>{console.error(e);process.exitCode=1;});
"""
        result = subprocess.run(['node', '-e', setup+'\n'+script+'\n'+harness], capture_output=True,
                                text=True, encoding='utf-8', timeout=20, check=True)
        output = json.loads(result.stdout)
        # Python 3.10's csv reader rejects NUL; substitute only for parsing and
        # assert separately that the exported bytes retain the original control.
        self.assertIn("'\x00+x", output['text'][0])
        csv_text = output['text'][0].lstrip('\ufeff').replace('\x00', '\u2400')
        rows = list(csv.DictReader(io.StringIO(csv_text, newline='')))
        self.assertEqual([r['notes'] for r in rows],
                         [("'"+v).replace('\x00', '\u2400') for v in output['values'][:9]]
                         +output['values'][9:])
        self.assertEqual(rows[0]['pair_id'], "'=pair")
        self.assertEqual(rows[1]['response'], "'+response")
        self.assertEqual([r['notes'] for r in json.loads(output['text'][1])], output['values'])
        self.assertEqual(output['revoked'], ['blob:1', 'blob:2'])
        self.assertEqual(output['downloads'], ['annotations.csv', 'annotations.json'])

    @unittest.skipUnless(shutil.which('node'), 'Node is required for synthetic JavaScript regression')
    def test_multiline_import_raw_until_input_and_reimport_reset(self):
        page = a.page([{'pair_id': 'p_0', 'concept': '<unsafe>', 'image': 'x.png'}])
        self.assertIn('<textarea aria-label="notes"', page)
        self.assertNotIn('<input aria-label="notes"', page)
        self.assertNotIn('innerHTML', page)
        self.assertIn('&lt;unsafe&gt;', page)
        script = page.split('<script>', 1)[1].split('</script>', 1)[0]
        setup = r"""
global.Blob=require('buffer').Blob;
const values=['a\nb','a\r\nb','a\rb','"quoted"\r\nnext','=SUM(1)\r\nnext',
 '+x\rnext','-x\nnext','@x\r\nnext','\r=1','<img onerror="bad">\r\nend'];
const handlers={},blobs=[],revoked=[],timers=[];
const nodes=values.map((v,i)=>{
 const field={current:'',get value(){return this.current;},
  set value(v){this.current=String(v).replace(/\r\n?/g,'\n');}};
 const select={value:''};
 return {dataset:{pair:'p_'+i},field,select,
  querySelector:s=>s==='select'?select:s==='textarea'?field:null};
});
global.document={querySelectorAll:()=>nodes,
 addEventListener:(name,fn)=>handlers[name]=fn,
 getElementById:()=>({textContent:''}),createElement:()=>({click(){}})};
global.URL={createObjectURL:b=>{blobs.push(b);return 'blob:'+blobs.length;},
 revokeObjectURL:u=>revoked.push(u)};
global.setTimeout=(fn,ms)=>timers.push({fn,ms});
global.alert=m=>{throw Error(m);};
const original=values.map((notes,i)=>({pair_id:'p_'+i,response:'present',notes}));
const load=rows=>restore({files:[{text:async()=>JSON.stringify(rows)}]});
const eq=(x,y,label)=>{if(JSON.stringify(x)!==JSON.stringify(y))throw Error(label);};
"""
        harness = r"""
(async()=>{
 await load(original);
 eq(nodes.map(n=>n.field.value),values.map(v=>v.replace(/\r\n?/g,'\n')),'display LF');
 eq(answers(),original,'untouched raw');
 nodes[0].select.value='absent';handlers.change({target:nodes[0].select});
 eq(answers().map(a=>a.notes),values,'response change preserves raw');
 saveAnswers('json');saveAnswers('csv');
 // An actual input event makes the field dirty even if it ends at the same displayed value.
 nodes.forEach(n=>{
  const display=n.field.value;n.field.value=display+'!';handlers.input({target:n.field});
  n.field.value=display;handlers.input({target:n.field});
 });
 const edited=values.map(v=>v.replace(/\r\n?/g,'\n'));
 eq(answers().map(a=>a.notes),edited,'edited LF');
 saveAnswers('json');saveAnswers('csv');
 await load(original);
 eq(answers(),original,'reimport resets dirty');
 saveAnswers('json');
 if(revoked.length||timers.some(t=>t.ms!==60000))throw Error('cleanup timing');
 const text=await Promise.all(blobs.map(b=>b.text()));
 timers.forEach(t=>t.fn());
 eq(revoked,['blob:1','blob:2','blob:3','blob:4','blob:5'],'cleanup');
 console.log(JSON.stringify({text,values,edited}));
})().catch(e=>{console.error(e);process.exitCode=1;});
"""
        result = subprocess.run(['node', '-e', setup+'\n'+script+'\n'+harness],
                                capture_output=True, text=True, encoding='utf-8',
                                timeout=20, check=True)
        output = json.loads(result.stdout)
        for index, expected in ((0, output['values']), (2, output['edited']),
                                (4, output['values'])):
            self.assertEqual([r['notes'] for r in json.loads(output['text'][index])], expected)
        for index, expected in ((1, output['values']), (3, output['edited'])):
            rows = list(csv.DictReader(io.StringIO(output['text'][index].lstrip('\ufeff'),
                                                  newline='')))
            self.assertEqual([r['notes'] for r in rows],
                             ["'"+v if v.startswith(('=', '+', '-', '@', '\r', '\n'))
                              else v for v in expected])

    def fixture(self, root):
        records = []
        for split, names in [('train', list('hgfedcba')), ('dev', list('lkji'))]:
            for name in names:
                path = root/'images'/f'{name}.png'
                path.parent.mkdir(exist_ok=True)
                Image.new('RGB', (12, 10), (10, 20, 30)).save(path)
                records.append({'image_id': name, 'split': split, 'path': str(path.relative_to(root)),
                                'sha256': a.digest(path)})
        scores = np.zeros((15, 64), np.float32)
        for split in ('feedback_pool', 'reference', 'test_unseen'):
            records.append({'image_id': split+'_sentinel', 'split': split,
                            'path': 'never_open_this', 'sha256': 'never_hash_this'})
        scores[12:] = np.nan
        concepts = ['visible concept '+str(i) for i in range(64)]
        for path in (*a.CODE, a.MANIFEST, a.CONCEPTS, a.PROVENANCE, a.CACHE):
            (root/path).parent.mkdir(parents=True, exist_ok=True)
            (root/path).write_text('{}')
        (root/a.MANIFEST).write_text(json.dumps(records))
        (root/a.CONCEPTS).write_text(json.dumps({'concepts': concepts}))
        np.savez(root/a.CACHE, image_ids=np.array([r['image_id'] for r in records]), concepts=scores)
        (root/a.PROVENANCE).write_text(json.dumps({'manifest_sha256': a.digest(root/a.MANIFEST),
                                                 'concepts_sha256': a.digest(root/a.CONCEPTS)}))
        config = copy.deepcopy(CONFIG)
        config['input_sha256'] = {p: a.digest(root/p) for p in config['input_sha256']}
        config_path = root/'config.json'
        config_path.write_text(json.dumps(config))
        return records, scores, concepts, config, config_path

    def test_isolation_determinism_ties_and_384_unique_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            records, scores, concepts, _, _ = self.fixture(Path(tmp))
            plan = a.select_pairs(records, scores, concepts)
            self.assertEqual(plan, a.select_pairs(records, scores, concepts))
            self.assertEqual(len(plan), 384)
            self.assertEqual(len({p['pair_id'] for p in plan}), 384)
            self.assertEqual({p['split'] for p in plan}, {'train', 'dev'})
            for ci in range(64):
                rows = [p for p in plan if p['concept_index'] == ci]
                self.assertEqual(len({p['image_id'] for p in rows}), 6)
                self.assertEqual({p['image_id'] for p in rows if p['split'] == 'train' and
                                  p['stratum'] == 'top'}, {'a', 'b'})
                self.assertEqual({p['image_id'] for p in rows if p['split'] == 'dev' and
                                  p['stratum'] == 'top'}, {'i'})
                for split, n in [('train', 2), ('dev', 1)]:
                    top = {p['image_id'] for p in rows if p['split'] == split and p['stratum'] == 'top'}
                    random = {p['image_id'] for p in rows if p['split'] == split and p['stratum'] == 'random'}
                    self.assertEqual(len(random), n)
                    self.assertFalse(top & random)
            # Non-train/dev sentinel values and order never affect selected plan.
            changed = scores.copy()
            changed[12:] = 1e20
            self.assertEqual(plan, a.select_pairs(records, changed, concepts))
            with self.assertRaisesRegex(ValueError, 'Insufficient'):
                a.select_pairs(records[:3], scores[:3], concepts)

    def test_preflight_hashes_missing_images_and_finiteness(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, _, config, _ = self.fixture(root)
            plan, audit = a.prepare(root, config, a.Limits())
            self.assertEqual(audit['pair_count'], 384)
            self.assertEqual(audit['excluded_before_sampling'], 3)
            self.assertFalse((root/'artifacts/concept_alignment').exists())
            bad = copy.deepcopy(config)
            bad['input_sha256'][a.CACHE] = 'wrong'
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                a.prepare(root, bad, a.Limits())
            path = root/plan[0]['source_path']
            original = path.read_bytes()
            path.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'Image hash mismatch'):
                a.prepare(root, config, a.Limits())
            path.write_bytes(original)
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                a.prepare(root, config, a.Limits())

    def test_blind_export_schema_empty_annotations_and_directory_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, _, config, config_path = self.fixture(root)
            limits = a.Limits()
            plan, audit = a.prepare(root, config, limits)
            output = root/'artifacts/concept_alignment/fixed'
            out = a.export_materials(root, config, plan, audit, limits, output, config_path)
            self.assertEqual(out, output)
            for name in ('rater_1', 'rater_2'):
                folder = out/'blind'/name
                pairs = json.loads((folder/'pairs.json').read_text())
                self.assertEqual(len(pairs), 384)
                self.assertTrue(all(set(p) == {'pair_id', 'concept', 'image'} for p in pairs))
                for pair in pairs:
                    self.assertRegex(pair['pair_id'], r'^p_[0-9a-f]{24}$')
                    self.assertRegex(pair['image'], r'^\.\./images/i_[0-9a-f]{24}\.png$')
                    self.assertTrue((folder/pair['image']).is_file())
                text = (folder/'index.html').read_text(encoding='utf-8')
                for sensitive in ('source_path', 'image_id', 'score', 'stratum', 'train', 'dev',
                                  'environment', 'feedback', 'correctness', 'sentinel'):
                    self.assertNotIn(sensitive, text)
                self.assertIn('saveAnswers', text)
                self.assertIn('cannot_judge', text)
                answers = list(csv.DictReader(io.StringIO((folder/'annotations.csv').read_text())))
                self.assertEqual(len(answers), 384)
                self.assertTrue(all(set(r) == {'pair_id', 'response', 'notes'} and
                                    r['response'] == r['notes'] == '' for r in answers))
            for path in (out/'blind/rater_1').iterdir():
                self.assertEqual(path.read_bytes(), (out/'blind/rater_2'/path.name).read_bytes())
            private = json.loads((out/'private/sampling_manifest.json').read_text())
            for p in private:
                self.assertEqual(a.digest(out/'blind/images'/p['image_alias']), p['source_sha256'])
            total = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
            self.assertLess(total, limits.max_bytes)
            before = (out/'private/completion.json').read_bytes()
            with self.assertRaises(FileExistsError):
                a.export_materials(root, config, plan, audit, a.Limits(), output, config_path)
            self.assertEqual(before, (out/'private/completion.json').read_bytes())
            with self.assertRaises(ValueError):
                a.export_materials(root, config, plan, audit, a.Limits(), root/'outside', config_path)

    def test_resource_limits_and_nonfinite_retained_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records, scores, concepts, config, config_path = self.fixture(root)
            scores[0, 0] = np.nan
            with self.assertRaisesRegex(ValueError, 'Nonfinite'):
                a.select_pairs(records, scores, concepts)
            with self.assertRaises(ValueError):
                a.Limits(max_bytes=501*1024*1024)
            with self.assertRaises(TimeoutError):
                a.Limits(seconds=1, start=0).check()
            plan, audit = a.prepare(root, config, a.Limits())
            tiny = a.Limits(max_bytes=100)
            with self.assertRaisesRegex(ValueError, 'byte budget'):
                a.export_materials(root, config, plan, audit, tiny, config_path=config_path)


if __name__ == '__main__':
    unittest.main()
