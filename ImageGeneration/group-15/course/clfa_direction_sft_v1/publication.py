"""Publish every real native comparison and prepare empty AI review forms.

No model, scoring, inferred labels, hidden role claim, or image retouching.
"""
from __future__ import annotations
import argparse
import html
import json
import os
from pathlib import Path
import shutil

from course.bcanvas_motion_v1.common import ROOT, binding, read_bound, require, save_new, sha
from . import evaluate

PUBLICATION_SCHEMA = 'clfa_direction_actual_native_publication_v1'
REVIEW_SCHEMA = 'clfa_direction_actual_native_AI_review_v1'


def inventory(protocol, terminal):
    """Byte-unique originals with all source/arm aliases retained."""
    items = []; by_sha = {}
    def add(reference, role, cid, arm=None):
        if reference is None: return
        require(sha(reference['path']) == reference['sha256'], 'Actual native image changed')
        if reference['sha256'] not in by_sha:
            record = dict(image_id='img%03d' % len(items), **reference, uses=[])
            items.append(record); by_sha[reference['sha256']] = record
        by_sha[reference['sha256']]['uses'].append(dict(role=role, candidate_id=cid, arm=arm))
    for row in protocol['records']:
        for key, role in [('A','A'),('B','B'),('teacher','Xprime')]: add(row.get(key), role, row['candidate_id'])
    for record in terminal['records']:
        for role in ('G0','G1'): add(record[role].get('output'), role, record['candidate_id'], record['arm'])
    return items


def native(reference):
    from PIL import Image
    require(sha(reference['path']) == reference['sha256'], 'Original image changed')
    with Image.open(reference['path']) as image:
        require(image.mode == 'RGB' and image.size == (512,512), 'Actual RGB512 original required')
        image.load(); return image.copy()


def font(size):
    from PIL import ImageFont
    for path in ('C:/Windows/Fonts/arial.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(path).is_file(): return ImageFont.truetype(path,size)
    return ImageFont.load_default()


def publish(terminal_ref, protocol_ref, out):
    from PIL import Image, ImageDraw
    protocol = evaluate.validate_protocol(protocol_ref); terminal = read_bound(terminal_ref)
    require(terminal.get('schema') == evaluate.TERMINAL_SCHEMA and terminal.get('protocol') == protocol_ref,
        'Actual current evaluation terminal required')
    expected = [(arm,r['candidate_id']) for arm in protocol['arms'] for r in protocol['records']]
    require([(r['arm'],r['candidate_id']) for r in terminal['records']] == expected,
        'Retain all frozen comparison/failure slots')
    audit_error = None
    try: audit = evaluate.audit_terminal(terminal_ref,protocol_ref)
    except Exception as error: audit = None; audit_error = type(error).__name__ + ': ' + str(error)
    originals = inventory(protocol,terminal)
    out = Path(out).resolve()
    require(out.is_relative_to(ROOT/'results/bcanvas_motion_v1'), 'Existing website publication namespace required')
    out.mkdir(parents=True,exist_ok=False); (out/'assets').mkdir(); (out/'panels').mkdir()
    copies = {}
    for item in originals:
        native(item); destination = out/'assets'/(item['image_id']+'.png'); shutil.copyfile(item['path'],destination)
        require(sha(destination) == item['sha256'],'Byte-identical original copy required')
        copies[item['sha256']] = dict(image_id=item['image_id'], **binding(destination))
    rows = {r['candidate_id']:r for r in protocol['records']}; panels = []; sections = []
    # The course arm is the primary visual comparison, while runtime order stays frozen.
    ordered = sorted(terminal['records'],key=lambda r:(r['arm']!='course_E_only',list(rows).index(r['candidate_id'])))
    for record in ordered:
        row = rows[record['candidate_id']]; arm = record['arm']; cid = row['candidate_id']
        refs = [row['A'],row['B'],row.get('teacher'),record['G0'].get('output'),record['G1'].get('output')]
        labels = ['A: expression / pose','B: appearance canvas','Xprime: training teacher','G0: unchanged base','G1: actual fine-tuned G']
        panel = Image.new('RGB',(2560,656),'white'); draw = ImageDraw.Draw(panel)
        for i,(reference,label) in enumerate(zip(refs,labels)):
            draw.text((512*i+10,12),label,font=font(22),fill='black')
            if reference is not None: panel.paste(native(reference),(512*i,48))
            else:
                draw.rectangle((512*i,48,512*i+511,559),fill='#ddd')
                draw.text((512*i+15,260),'No actual image / retained NA',font=font(20),fill='black')
        is_pair = bool(record.get('paired')) and evaluate.paired(record['G0'],record['G1']) and audit is not None
        draw.text((12,575),cid+' | '+arm+' | '+('trace-matched pair' if is_pair else 'FAILED / UNPAIRED: paired metrics NA'),font=font(25),fill='black')
        draw.text((12,617),'TRAIN sanity; not generalization' if protocol['stage']=='sanity' else 'Distinct held-out sources; historical exposure disclosed',font=font(20),fill='black')
        destination = out/'panels'/(arm+'_'+cid+'.png'); panel.save(destination)
        result = dict(candidate_id=cid,sample_id=row['sample_id'],arm=arm,seed=protocol['seed'],paired=is_pair,
            G0_status=record['G0']['status'],G1_status=record['G1']['status'],
            errors=[record[k].get('error') for k in ('G0','G1') if record[k].get('error')],panel=binding(destination))
        panels.append(result)
        links = ' / '.join('<a href="assets/'+copies[ref['sha256']]['image_id']+'.png">'+html.escape(label)+' native512</a>' for ref,label in zip(refs,labels) if ref)
        sections.append('<section><h2>'+html.escape(arm+' / '+cid+' / '+row['sample_id'])+'</h2><p>'+('Trace-matched' if is_pair else 'Failed/unpaired: paired metrics NA')+'</p><a href="panels/'+destination.name+'"><img src="panels/'+destination.name+'"></a><p>'+links+'</p><p>'+html.escape(str(result['errors']))+'</p></section>')
    introduction = '<h1>真实微调对比：A / B / Xprime / G0 / G1</h1><p>主比较为 course_E_only：关闭 FaRL，同一 B、seed、初始状态与 46 步噪声，A 只通过冻结 E 输入 G。native_FaRL_on 为额外参考：G0/G1 都接完整 A 的 FaRL 引导，可能携带身份信息。两臂使用同一组训练权重。</p><p>训练样本 sanity 只检验当前能力，不能称泛化；留出验证单独报告。所有失败和实际输出保留。角色公开，本页无指标、无自动好坏结论。Xprime 是有近似误差的监督目标。</p>'
    page = '<!doctype html><meta charset="utf-8"><title>真实匿名化微调对比</title><style>body{font:18px Arial;max-width:2560px;margin:auto;padding:16px;background:#eee}section{background:white;margin:22px 0;padding:12px}img{width:100%;height:auto}p{line-height:1.5}</style>'+introduction+''.join(sections)
    (out/'index.html').write_text(page,encoding='utf8')
    report = dict(schema=PUBLICATION_SCHEMA,evaluation_terminal=terminal_ref,protocol=protocol_ref,
        stage=protocol['stage'],unique_actual_originals=originals,public_copies=copies,records=panels,
        required_native_panels_in_exact_order=[r['panel'] for r in panels],audit=audit,audit_error=audit_error,
        roles_visible=True,hidden_role_blindness_claimed=False,numerical_scores_read=False,
        original_image_resize_performed=False,new_inference=False,GPU_used=False,
        generalization_claimed=False,quality_improvement_claimed=False,renderer=binding(__file__))
    save_new(out/'publication.json',report)
    return dict(publication=binding(out/'publication.json'),index=binding(out/'index.html'),panels=len(panels),unique_originals=len(originals))


def scaffold(publication_ref,measurement_ref,reviewer_name,out):
    publication = read_bound(publication_ref); measurement = read_bound(measurement_ref)
    require(publication.get('schema') == PUBLICATION_SCHEMA and publication.get('numerical_scores_read') is False
        and measurement.get('schema') == 'clfa_direction_CPU_measurement_plan_v1'
        and measurement.get('frozen') is True and measurement['protocol'] == publication['protocol'],
        'Actual native-only publication and frozen current measurement plan required')
    require(bool(reviewer_name.strip()),'Actual reviewer name required')
    value = dict(schema=REVIEW_SCHEMA,frozen=False,review_completed=False,reviewer_kind='AI',reviewer_name=reviewer_name,
        evaluation_terminal=publication['evaluation_terminal'],measurement_plan=measurement_ref,native_publication=publication_ref,
        numerical_scores_read=False,roles_visible=True,hidden_role_blindness_claimed=False,
        required_native_originals_in_exact_order=publication['unique_actual_originals'],actual_native_originals_viewed=[],
        required_native_panels_in_exact_order=publication['required_native_panels_in_exact_order'],actual_native_panels_viewed=[],
        cases=[dict(**{k:r[k] for k in ('candidate_id','sample_id','arm','seed','paired')},verdict='',reason='',
            naturalness='',A_motion_preservation='',identity_change_from_A='') for r in publication['records']],
        scaffold_only=True,images_viewed_by_scaffold_generator=False,judgments_assigned=0,
        completion_instruction='Actually open every original and panel independently. Fill all judgments and reasons, record only actually viewed inventories, and save a separate frozen completed review. This empty scaffold cannot unlock scoring.')
    out=Path(out).resolve();require(out.is_relative_to(evaluate.NAMESPACE),'Exclusive current outputs namespace required')
    out.parent.mkdir(parents=True,exist_ok=False);save_new(out,value);return binding(out)


def findings(score_ref,publication_ref,export_ref,out):
    from . import measurement
    score=read_bound(score_ref);published=read_bound(publication_ref);tables=read_bound(export_ref)
    require(score.get('schema')==measurement.REPORT_SCHEMA and score.get('measurement_process_closed') is True
        and published.get('schema')==PUBLICATION_SCHEMA and score['evaluation_terminal']==published['evaluation_terminal']
        and tables.get('schema')=='clfa_direction_actual_score_export_v1' and tables['score_report']==score_ref,
        'Same actual closed score, native publication and CSV export required')
    _,_,_,_,originals,_=measurement.actual_inputs(score['measurement_plan'],score['evaluation_terminal'])
    reviews=measurement.validate_reviews(score['native_reviews'],score['measurement_plan'],score['evaluation_terminal'],originals)
    out=Path(out).resolve();require(out.is_relative_to(ROOT/'results/bcanvas_motion_v1'),'Existing website findings namespace required')
    out.mkdir(parents=True,exist_ok=False);(out/'reviews').mkdir()
    for name,reference in [('score_report.json',score_ref),('actual_arms.csv',tables['CSV'])]:
        require(sha(reference['path'])==reference['sha256'],'Closed score/CSV bytes changed');shutil.copyfile(reference['path'],out/name)
    for i,reference in enumerate(score['native_reviews']):shutil.copyfile(reference['path'],out/'reviews'/('AI'+str(i+1)+'.json'))
    relative=os.path.relpath(Path(publication_ref['path']).parent,out).replace('\\','/')
    def escaped(value):return html.escape(str(value))
    def number(value):return 'NA' if value is None else format(value,'.6f')
    sections=[]
    for arm in sorted(score['per_arm'],key=lambda name:name!='course_E_only'):
        blocks=[]
        for target,values in score['per_arm'][arm].items():
            rows=[]
            for name,value in values.items():
                cells=[name,number(value['G0_mean']),number(value['G1_mean']),number(value['G1_minus_G0_mean']),
                    number(value['G1_minus_G0_median']),str(value['improved'])+'/'+str(value['regressed'])+'/'+str(value['ties']),
                    str(value['valid_pairs'])+'/'+str(value['fixed_source_denominator'])]
                rows.append('<tr>'+''.join('<td>'+escaped(c)+'</td>' for c in cells)+'</tr>')
            blocks.append('<h3>'+escaped(target)+'</h3><table><tr><th>Metric</th><th>G0 mean</th><th>G1 mean</th><th>G1-G0 mean</th><th>median</th><th>better/worse/tie</th><th>valid/fixed</th></tr>'+''.join(rows)+'</table>')
        sections.append('<h2>'+escaped(arm)+('（主比较）' if arm=='course_E_only' else '（额外参考）')+'</h2>'+''.join(blocks))
    for record in published['records']:
        source=relative+'/panels/'+Path(record['panel']['path']).name
        require(sha(record['panel']['path'])==record['panel']['sha256'],'Actual comparison panel changed')
        block='<section><h2>'+escaped(record['arm']+' / '+record['candidate_id'])+'</h2><a href="'+source+'"><img src="'+source+'"></a>'
        for review in reviews:
            row=next(r for r in review['cases'] if (r['arm'],r['candidate_id'])==(record['arm'],record['candidate_id']))
            block+='<p><strong>'+escaped(review['reviewer_name']+' / '+row['verdict'])+'</strong> '+escaped(row['reason'])+'</p>'
        sections.append(block+'</section>')
    intro='<h1>真实 G0 / G1 微调结果</h1><p>主比较关闭 FaRL；额外 native 参考保留完整 A 的 FaRL。两臂使用同一组实际训练权重，只在各臂内比较同 seed 的 G0/G1。两份 AI 原图判断先冻结，随后才计算指标。所有失败、NA 与回退保留。</p><p>当前阶段：'+escaped(score['stage'])+'。TRAIN sanity 不能称泛化；留出验证的历史曝光另行披露。E 与学生条件重叠，FaceNet/ArcFace 为身份代理，数值不能认证自然度或隐私。</p><p>量测全局错误：'+escaped(score['global_errors'])+'</p><p><a href="actual_arms.csv">完整 CSV</a> / <a href="score_report.json">原始指标报告</a> / <a href="'+relative+'/index.html">真实原图与全部对比</a> / <a href="reviews/AI1.json">AI 评审 1</a> / <a href="reviews/AI2.json">AI 评审 2</a></p>'
    page='<!doctype html><meta charset="utf-8"><title>真实微调结果</title><style>body{font:18px Arial;max-width:2560px;margin:auto;padding:16px;background:#eee}section{background:white;margin:22px 0;padding:12px}img{width:100%;height:auto}table{border-collapse:collapse;background:white}td,th{padding:7px;border:1px solid #bbb}</style>'+intro+''.join(sections)
    (out/'index.html').write_text(page,encoding='utf8')
    save_new(out/'publication.json',dict(schema='clfa_direction_actual_findings_publication_v1',score_report=score_ref,
        native_publication=publication_ref,table_export=export_ref,native_reviews=score['native_reviews'],
        renderer=binding(__file__),new_inference=False,new_measurements=False,GPU_used=False,
        generalization_claimed=False,privacy_certified=False,quality_improvement_claimed=False))
    return dict(index=binding(out/'index.html'),publication=binding(out/'publication.json'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--mode',choices=('publish','scaffold','findings'),required=True)
    for name in ('evaluation-terminal','protocol','publication','measurement-plan','score-report','table-export'):
        parser.add_argument('--'+name);parser.add_argument('--'+name+'-sha256')
    parser.add_argument('--reviewer-name');parser.add_argument('--out',required=True);args=parser.parse_args()
    def ref(name):
        key=name.replace('-','_');path=getattr(args,key);digest=getattr(args,key+'_sha256')
        require(path and digest,'Exact reference required: '+name);return dict(path=str(Path(path).resolve()),sha256=digest)
    if args.mode=='publish':result=publish(ref('evaluation-terminal'),ref('protocol'),args.out)
    elif args.mode=='findings':result=findings(ref('score-report'),ref('publication'),ref('table-export'),args.out)
    else:result=dict(scaffold=scaffold(ref('publication'),ref('measurement-plan'),args.reviewer_name or '',args.out),judgments_assigned=0)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
