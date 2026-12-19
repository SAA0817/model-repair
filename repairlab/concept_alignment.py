"""Deterministic train/dev sampling and human-only offline blind materials."""
import csv
import hashlib
import html
import io
import json
from pathlib import Path
import time
import uuid

import numpy as np
from PIL import Image

CODE = ('repairlab/concept_alignment.py', 'scripts/prepare_concept_alignment_audit.py',
        'tests/test_concept_alignment_audit.py')
MANIFEST = 'data/processed/metashift/manifest.json'
CONCEPTS = 'configs/concepts.json'
CACHE = 'artifacts/features/metashift_clip.npz'
PROVENANCE = 'artifacts/features/provenance.json'


class Limits:
    def __init__(self, seconds=300, max_bytes=500*1024*1024, start=None):
        if not 0 < seconds <= 300 or not 0 < max_bytes <= 500*1024*1024:
            raise ValueError('Maximum allowed: 300 seconds and 500 MiB')
        self.start = time.monotonic() if start is None else start
        self.seconds, self.max_bytes, self.written = seconds, max_bytes, 0

    def check(self, extra=0):
        if time.monotonic()-self.start > self.seconds:
            raise TimeoutError('Audit preparation exceeded time budget; preserve output and stop')
        if self.written+extra > self.max_bytes:
            raise ValueError('Audit preparation exceeds byte budget; preserve output and stop')

    def write(self, path, data):
        if isinstance(data, str):
            data = data.encode('utf-8')
        self.check(len(data))
        with path.open('xb') as stream:
            stream.write(data)
        self.written += len(data)
        self.check()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def token(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode('utf-8')).hexdigest()


def select_pairs(records, raw_scores, concepts, seed=20261120):
    """Strip non-train/dev before finite checks, ranking or random candidate work."""
    if len(concepts) != 64 or len(set(concepts)) != 64:
        raise ValueError('Need exactly 64 unique concepts')
    if raw_scores.shape != (len(records), 64):
        raise ValueError('Feature dimensions do not match manifest/vocabulary')
    mask = np.array([r['split'] in ('train', 'dev') for r in records])
    safe = [r for r, keep in zip(records, mask) if keep]
    scores = np.array(raw_scores[mask], dtype=np.float32)
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite train/dev concept scores')
    if len({str(r['image_id']) for r in safe}) != len(safe):
        raise ValueError('Duplicate retained image IDs')
    result = []
    for ci, concept in enumerate(concepts):
        for split, ntop, nrandom in (('train', 2, 2), ('dev', 1, 1)):
            indices = [i for i, r in enumerate(safe) if r['split'] == split]
            if len(indices) < ntop+nrandom:
                raise ValueError(f'Insufficient {split} rows: need {ntop+nrandom}')
            ranked = sorted(indices, key=lambda i: (-float(scores[i, ci]), str(safe[i]['image_id'])))
            top = ranked[:ntop]
            remaining = sorted(set(indices)-set(top), key=lambda i: str(safe[i]['image_id']))
            rng = np.random.default_rng(int(token(seed, ci, split)[:16], 16))
            random = rng.choice(remaining, size=nrandom, replace=False).tolist()
            for stratum, selected in (('top', top), ('random', random)):
                for i in selected:
                    row = safe[i]
                    image_id = str(row['image_id'])
                    result.append({'pair_id': 'p_'+token(seed, ci, image_id)[:24],
                                   'concept': concept, 'concept_index': ci, 'image_id': image_id,
                                   'split': split, 'stratum': stratum, 'score': float(scores[i, ci]),
                                   'source_path': row['path'], 'source_sha256': row['sha256'],
                                   'image_alias': 'i_'+token(seed, image_id)[:24]+Path(row['path']).suffix.lower()})
    # Independent deterministic shuffle; no rank/split/concept ordering is exposed.
    return sorted(result, key=lambda p: token(seed, 'blind_order', p['pair_id']))


def blind_pairs(plan):
    return [{'pair_id': p['pair_id'], 'concept': p['concept'],
             'image': '../images/'+p['image_alias']} for p in plan]


def source_path(root, relative):
    path = (root/relative).resolve()
    if root.resolve() not in path.parents:
        raise ValueError('Image path escapes workspace')
    return path


def prepare(root, config, limits):
    if (config['seed'] != 20261120 or config['concept_count'] != 64 or config['pair_count'] != 384
            or config['sampling'] != {'train': {'top': 2, 'random': 2}, 'dev': {'top': 1, 'random': 1}}):
        raise ValueError('This package requires the fixed authorized 64-concept/384-pair plan')
    if set(config['input_sha256']) != {MANIFEST, CONCEPTS, CACHE, PROVENANCE}:
        raise ValueError('Missing exact input hash pins')
    actual = {}
    for name, expected in config['input_sha256'].items():
        limits.check()
        actual[name] = digest(root/name)
        if actual[name] != expected:
            raise ValueError(f'Input hash mismatch: {name}')
    records = json.loads((root/MANIFEST).read_text(encoding='utf-8'))
    vocab = json.loads((root/CONCEPTS).read_text(encoding='utf-8'))
    provenance = json.loads((root/PROVENANCE).read_text(encoding='utf-8'))
    if (provenance['manifest_sha256'] != actual[MANIFEST]
            or provenance['concepts_sha256'] != actual[CONCEPTS]):
        raise ValueError('Stale cache provenance')
    with np.load(root/CACHE, allow_pickle=False) as cache:
        if cache['image_ids'].tolist() != [r['image_id'] for r in records]:
            raise ValueError('Feature row IDs do not match manifest')
        plan = select_pairs(records, cache['concepts'], vocab['concepts'], config['seed'])
    unique_images = {p['image_alias']: p for p in plan}
    image_bytes = 0
    for pair in unique_images.values():
        limits.check()
        path = source_path(root, pair['source_path'])
        if digest(path) != pair['source_sha256']:
            raise ValueError(f'Image hash mismatch: {path}')
        with Image.open(path) as im:
            im.verify()
        image_bytes += path.stat().st_size
    # Every planned generated byte is budgeted again during export.
    limits.check(image_bytes)
    audit = {'status': 'awaiting_human_annotation_not_semantic_validation',
             'seed': config['seed'], 'pair_count': len(plan), 'concept_count': 64,
             'unique_images': len(unique_images), 'original_image_bytes': image_bytes,
             'retained_rows': sum(r['split'] in ('train', 'dev') for r in records),
             'excluded_before_sampling': sum(r['split'] not in ('train', 'dev') for r in records),
             'sampling': config['sampling'], 'sampling_order': 'top first; random without replacement from remaining, ID-sorted',
             'top_tie_rule': 'raw cosine similarity descending, image ID string ascending',
             'plan_sha256': token(plan), 'input_sha256': actual,
             'code_sha256': {p: digest(root/p) for p in CODE},
             'responses_filled': 0, 'human_reviewers_required': 2,
             'training_runs': 0, 'test_predictions': 0}
    limits.check()
    return plan, audit


INSTRUCTIONS = """人工概念对齐盲评 / Human-only visual audit

本材料尚未标注。请独立完成384项，不查看另一位标注者答案或研究者私有记录。
只根据图片中的可见证据判断所示概念：存在 present / 不存在 absent /
无法判断 cannot_judge；不确定、遮挡、太小或语义模糊时选无法判断并记录原因。
不能根据数据集类别、背景标签、文件来源或对模型的猜测推断答案。
关系概念必须有可见关系；如 on a leash 不等于旁边出现绳子。
状态概念如 sleeping 不等于仅仅 lying down；不充分证据应选无法判断。
室内/室外与 kitchen/living room 等场景词需可见场景线索，无法区分时不要强猜。
身体属性如 claws/whiskers 必须能看清，不能由猫狗类别直接推断；
宽泛类别概念也只根据可见主体判断。概念歧义请在备注说明。
点击图片可打开同一份完整分辨率原图。未裁剪、未重编码；页面仅等比例缩放。
请选择答案并经常导出JSON/CSV；页面不联网、不自动保存，刷新/关闭会丢失未导出内容。
导出的JSON可重新导入继续；勿导入其他标注者文件。也可离线填写空白annotations.csv，
CSV为电子表格安全起见可能在字段前加单引号；JSON保留原文，适合继续标注。
多行备注：导入后未编辑时JSON保留原始换行（含CR/CRLF）；编辑后使用文本框实际值，
浏览器将CR/CRLF归一化为LF。重新导入会重置编辑状态。
保留pair_id不变，response只使用present/absent/cannot_judge，未判定保留空白。
两名标注者使用相同pair ID的独立副本；完成独立标注后再由人类裁决分歧，
保留原始答案。若只有一位标注者，明确单标，不能声称双人一致性。

研究者后续负责描述统计、不可判断率、标注一致性及裁决。
抽检不是全词表语义有效性证明，图文相似度不是概念概率。
不得把自动分数当人工标注；不得根据抽检结果静默替换词表。
仅向每位标注者发放其独立文件夹和公共images文件夹，不发放private或另一副本。
"""


def page(pairs):
    cards = []
    for p in pairs:
        pid, concept, image = [html.escape(p[k], quote=True) for k in ('pair_id', 'concept', 'image')]
        cards.append(f'<section data-pair="{pid}"><h2>{concept}</h2><p>{pid}</p>'
                     f'<a href="{image}" target="_blank"><img loading="lazy" src="{image}" alt="{pid}"></a>'
                     '<p><select aria-label="response"><option value="">未标注</option>'
                     '<option value="present">存在</option><option value="absent">不存在</option>'
                     '<option value="cannot_judge">无法判断</option></select>'
                     '<textarea aria-label="notes" rows="3" placeholder="备注（可选）"></textarea></p></section>')
    return ('<!doctype html><html lang="zh"><meta charset="utf-8"><title>Human visual audit</title>'
            '<style>body{font-family:sans-serif;max-width:1100px;margin:auto;padding:20px}'
            'section{border:1px solid #aaa;margin:16px 0;padding:12px}'
            'img{max-width:100%;max-height:650px;object-fit:contain}textarea{width:95%;display:block}'
            'header{position:sticky;top:0;background:white;padding:10px;border:1px solid #aaa}</style>'
            '<h1>人工图片—概念判断：尚未标注</h1><pre style="white-space:pre-wrap">'+html.escape(INSTRUCTIONS)+
            '</pre><header><button onclick="saveAnswers(\'csv\')">导出CSV</button>'
            '<button onclick="saveAnswers(\'json\')">导出JSON</button>'
            '<label>导入本人JSON <input type="file" accept=".json" onchange="restore(this)"></label>'
            '<span id="count">0 / 384</span></header>'+''.join(cards)+
            r"""<script>
const cards=()=>Array.from(document.querySelectorAll('section'));
const importedNotes=new WeakMap();
document.addEventListener('input',event=>{
 const state=importedNotes.get(event.target);
 if(state)state.dirty=true;
});
function notesValue(c){
 const field=c.querySelector('textarea'),state=importedNotes.get(field);
 return state&&!state.dirty&&field.value===state.display?state.raw:field.value;
}
function answers(){return cards().map(c=>({pair_id:c.dataset.pair,response:c.querySelector('select').value,
 notes:notesValue(c)}));}
function count(){document.getElementById('count').textContent=answers().filter(a=>a.response).length+' / '+cards().length;}
document.addEventListener('change',count);
function saveAnswers(format){
 const rows=answers(),safe=x=>{const s=String(x);return /^[\s\x00-\x1f\x7f-\x9f=+\-@]/u.test(s)?"'"+s:s;};
 const quote=x=>'"'+safe(x).replace(/"/g,'""')+'"';
 const text=format==='json'?JSON.stringify(rows,null,2):'\ufeff'+
 ['pair_id,response,notes',...rows.map(a=>[a.pair_id,a.response,a.notes].map(quote).join(','))].join('\r\n');
 const url=URL.createObjectURL(new Blob([text],{type:format==='json'?'application/json':'text/csv;charset=utf-8'}));
 const a=document.createElement('a');a.href=url;a.download='annotations.'+format;a.click();
 setTimeout(()=>URL.revokeObjectURL(url),60000);
}
async function restore(input){
 try{
  const rows=JSON.parse(await input.files[0].text()),valid=new Set(['','present','absent','cannot_judge']);
  const byId=new Map(rows.map(r=>[r.pair_id,r]));
  if(rows.length!==cards().length||byId.size!==rows.length||cards().some(c=>!byId.has(c.dataset.pair))||
     rows.some(r=>!valid.has(r.response)||typeof r.notes!=='string'))throw Error('不匹配的答案文件');
   cards().forEach(c=>{
    const a=byId.get(c.dataset.pair),field=c.querySelector('textarea');
    c.querySelector('select').value=a.response;
    field.value=a.notes;
    importedNotes.set(field,{raw:a.notes,display:field.value,dirty:false});
   });
  count();
 }catch(error){alert('导入失败：'+error.message);}
}
</script></html>""")


def export_materials(root, config, plan, audit, limits, output=None,
                     config_path='configs/concept_alignment_audit.json'):
    parent = (root/'artifacts/concept_alignment').resolve()
    out = Path(output).resolve() if output else parent/('run-'+uuid.uuid4().hex)
    if parent not in out.parents:
        raise ValueError('Output must be below artifacts/concept_alignment')
    limits.check()
    out.mkdir(parents=True, exist_ok=False)
    private, blind = out/'private', out/'blind'
    private.mkdir()
    (blind/'images').mkdir(parents=True)
    def write(path, value):
        limits.write(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    write(private/'config.json', config)
    write(private/'audit.json', audit)
    write(private/'sampling_manifest.json', plan)
    limits.write(private/'researcher_instructions.txt',
                 '待人工标注，不能自动填写。高分层与随机层、train/dev分别报告；随机层来自去除top后的剩余池，'
                 '不能当整个数据集的无偏样本。保留独立原始答案后人工裁决，报告无法判断率及人数；'
                 '单标不报告双人一致性。不因抽检结果静默换词表。勿向标注者发放private目录。')
    for path in CODE:
        dest = private/'snapshot'/path
        dest.parent.mkdir(parents=True, exist_ok=True)
        limits.write(dest, (root/path).read_bytes())
    limits.write(private/'source_config.json', Path(config_path).read_bytes())
    for p in {p['image_alias']: p for p in plan}.values():
        limits.check()
        src = source_path(root, p['source_path'])
        # Recheck exact bytes immediately before copying; a failure retains incomplete output.
        data = src.read_bytes()
        if hashlib.sha256(data).hexdigest() != p['source_sha256']:
            raise ValueError('Image changed after preflight')
        limits.write(blind/'images'/p['image_alias'], data)
    pairs = blind_pairs(plan)
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer)
    writer.writerow(['pair_id', 'response', 'notes'])
    writer.writerows((p['pair_id'], '', '') for p in pairs)
    for name in ('rater_1', 'rater_2'):
        folder = blind/name
        folder.mkdir()
        write(folder/'pairs.json', pairs)
        limits.write(folder/'index.html', page(pairs))
        limits.write(folder/'annotations.csv', buffer.getvalue())
        limits.write(folder/'instructions.txt', INSTRUCTIONS)
    write(private/'completion.json', {'status': config['status'], 'complete': True,
                                      'pair_count_per_reviewer': len(plan), 'reviewers': 2,
                                      'responses_filled': 0, 'originals_copied_without_transformation': True,
                                      'generated_bytes_before_completion': limits.written,
                                      'wall_seconds': time.monotonic()-limits.start,
                                      'training_runs': 0, 'test_predictions': 0})
    actual_bytes = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
    limits.check()
    if actual_bytes > limits.max_bytes:
        raise ValueError('Final output exceeds byte budget; preserve and stop')
    return out
