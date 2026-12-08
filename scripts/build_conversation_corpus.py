#!/usr/bin/env python3
"""Full-scan, filter, deduplicate and merge public conversation datasets for Sherlock AI."""
from __future__ import annotations
import hashlib, json, re, time
from collections import Counter, defaultdict
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import HfApi

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data'/'public-conversation-v1'; OUT.mkdir(parents=True,exist_ok=True)
SOURCES={
 'oasst1':('OpenAssistant/oasst1','Apache-2.0','oasst',10000,1200,1),
 'oasst2':('OpenAssistant/oasst2','Apache-2.0','oasst',12000,1600,2),
 'prosocial':('allenai/prosocial-dialog','CC-BY-4.0','prosocial',4500,700,3),
 'helpsteer2':('nvidia/HelpSteer2','CC-BY-4.0','helpsteer',9000,700,4),
 'soc2508':('marcodsn/SOC-2508','CC-BY-4.0','soc',900,100,5),
}
MATH=re.compile(r'\b(math(?:ematics)?|arithmetic|algebra|geometry|trigonometry|calculus|equation|inequality|solve for|calculate|calculation|compute|percentage|percentages|fractions?|decimals?|multiply|multiplication|division|divide by|divided by|square root|cube root|integral|derivative|probability|statistics|perimeter|area of|volume of|unit conversion|number sequence|sequence of numbers|sum of|difference between|product of|quotient|factorial|prime number|times table)\b',re.I)
PII=re.compile(r'(?:\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b|\b(?:\+?\d[\d .()/-]{7,}\d)\b|\b(?:https?://|www\.)\S+)',re.I)
UNSUITABLE=re.compile(r'\b(suicide|self[- ]harm|sexual|pornograph|weapon|firearm|gambling|sports betting|illegal drug|explosive|violence|violent|abuse|threat|harassment|hate speech|how to kill|kill someone|human trafficking|stunt challenge)\b',re.I)
MARKUP=re.compile(r'<(?:image|gif|audio|video|attachment|tool|function)[^>]*>|<extra_id_\d+>',re.I)

def clean(x): return re.sub(r'\s+',' ',str(x or '').replace('\x00',' ')).strip()
def norm(x):
 x=x.lower().replace('’',"'"); x=re.sub(r'https?://\S+|www\.\S+',' URL ',x); x=re.sub(r'\b\d+\b',' NUM ',x); return re.sub(r'[^a-z0-9 ]+',' ',x).strip()
def split_for(k,pct=8): return 'validation' if int(hashlib.sha256(k.encode()).hexdigest()[:8],16)%100<pct else 'train'
def reject(p,r):
 if not p or not r or len(p)<2 or len(r)<2: return 'empty_or_too_short'
 if len(p)>5000 or len(r)>5000: return 'too_long'
 if MATH.search(p+' '+r): return 'math_content'
 if PII.search(p+' '+r): return 'possible_personal_data_or_link'
 if UNSUITABLE.search(p+' '+r): return 'unsuitable_content'
 if MARKUP.search(p+' '+r): return 'unsupported_markup'
 if re.search(r'(.)\1{14,}',p+r): return 'repeated_character_noise'
 if len(set(r.lower()))<=2 and len(r)>12: return 'low_information_response'
 return None

def rows(repo,split,rev): return load_dataset(repo,split=split,streaming=True,revision=rev)
def oasst(key,split,rev,audit):
 repo=SOURCES[key][0]; raw=[]
 for x in rows(repo,split,rev):
  audit['rows_scanned']+=1
  if str(x.get('lang','')).lower()!='en': audit['non_english']+=1; continue
  if x.get('deleted') is True or x.get('synthetic') is True: audit['deleted_or_synthetic']+=1; continue
  labs=x.get('labels') or {}
  if isinstance(labs,dict):
   label_names=labs.get('name',[])
   label_values=labs.get('value',labs.get('count',[]))
   names={str(n).lower() for n,v in zip(label_names,label_values) if isinstance(v,(int,float,bool)) and v>0}
  elif isinstance(labs,list): names={str(v).lower() for v in labs}
  else: names=set()
  if names & {'spam','pii','not_appropriate','hate_speech','sexual_content','violence'}: audit['flagged_by_source_labels']+=1; continue
  detox=x.get('detoxify') or {}
  if isinstance(detox,dict) and any(isinstance(detox.get(k),(int,float)) and detox[k]>=.45 for k in ('severe_toxicity','obscene','identity_attack','threat','sexual_explicit')): audit['high_toxicity_metadata']+=1; continue
  if x.get('message_id') and clean(x.get('text')): raw.append(dict(x))
  else: audit['malformed_messages']+=1
 byid={str(x['message_id']):x for x in raw}; out=[]
 for x in raw:
  if str(x.get('role','')).lower()!='assistant': continue
  parent=byid.get(str(x.get('parent_id')))
  if not parent or str(parent.get('role','')).lower()!='prompter': audit['orphan_or_bad_role_order']+=1; continue
  chain=[]; cur=parent; seen=set()
  while cur and str(cur.get('message_id')) not in seen and len(chain)<9:
   seen.add(str(cur.get('message_id'))); chain.append(cur); cur=byid.get(str(cur.get('parent_id'))) if cur.get('parent_id') else None
  chain.reverse(); hist=[]
  for m in chain[-7:]:
   body=clean(m.get('text'))
   if body: hist.append(('User: ' if m.get('role')=='prompter' else 'Assistant: ')+body)
  p='Conversation so far: '+' | '.join(hist); r=clean(x.get('text')); why=reject(p,r)
  if why: audit[why]+=1; continue
  out.append((key,repo,SOURCES[key][1],split,str(x['message_id']),p,r,2.0))
 audit['candidate_examples']+=len(out); return out

def simple_source(key,split,rev,audit):
 repo,lic,kind,*_=SOURCES[key]; out=[]
 for x in rows(repo,split,rev):
  audit['rows_scanned']+=1
  if kind=='prosocial':
   if x.get('safety_label')!='__casual__': audit['non_casual_safety_label']+=1; continue
   p,r=clean(x.get('context')),clean(x.get('response')); sid=f"{x.get('dialogue_id')}:{x.get('response_id')}"; q=1.2
  else:
   ratings=[x.get('helpfulness',0),x.get('correctness',0),x.get('coherence',0)]
   if any(not isinstance(v,(int,float)) or v<3 for v in ratings): audit['low_quality_ratings']+=1; continue
   p=clean(x.get('prompt')).replace('<extra_id_1>User','User:').replace('<extra_id_1>Assistant','Assistant:')
   r=clean(x.get('response')); sid=hashlib.sha256((p+'\n'+r).encode()).hexdigest()[:20]; q=sum(ratings)/12
  why=reject(p,r)
  if why: audit[why]+=1; continue
  out.append((key,repo,lic,split,str(sid),p,r,q))
 audit['candidate_examples']+=len(out); return out

def soc(split,rev,audit):
 key='soc2508'; repo,lic,*_=SOURCES[key]; out=[]
 for x in rows(repo,'train',rev):
  if split=='train': audit['rows_scanned']+=1
  cid=str(x.get('chat_id',''))
  if split_for(cid,10)!=split: continue
  parts=x.get('chat_parts') or []; order=[]; events=[]
  for part in parts:
   sender=str(part.get('sender',''))
   if sender and sender not in order: order.append(sender)
   for msg in part.get('messages',[]) or []:
    if clean(msg): events.append((sender,clean(msg)))
  if len(order)!=2 or len(events)<2: audit['malformed_social_chat']+=1; continue
  u,a=order; hist=[]
  for sender,msg in events:
   if sender==a and any(s==u for s,_ in hist):
    p='Conversation so far: '+' | '.join(('User: ' if s==u else 'Assistant: ')+m for s,m in hist[-8:]); why=reject(p,msg)
    if why: audit[why]+=1
    else: out.append((key,repo,lic,split,cid,p,msg,.8))
   hist.append((sender,msg))
 audit['candidate_examples']+=len(out); return out

def simhash(s):
 toks=re.findall(r'[a-z0-9]+',s.lower())
 if len(toks)<5:return -1
 w=[0]*64
 for t in toks:
  h=int(hashlib.blake2b(t.encode(),digest_size=8).hexdigest(),16)
  for i in range(64):w[i]+=1 if h>>i&1 else -1
 return sum((1<<i) for i,v in enumerate(w) if v>=0)
SHARD_MAX_BYTES=768*1024

def write(name,items):
 # Write complete conversations only; a shard boundary can never split a turn.
 for stale in OUT.glob(f'{name}-[0-9][0-9][0-9][0-9].txt'): stale.unlink()
 legacy=OUT/f'{name}.txt'
 if legacy.exists(): legacy.unlink()
 shards=[]; current=[]; current_bytes=0
 def flush():
  nonlocal current,current_bytes
  if not current: return
  index=len(shards)+1; filename=f'{name}-{index:04d}.txt'
  payload=''.join(current).encode('utf-8')
  (OUT/filename).write_bytes(payload)
  shards.append({'path':filename,'examples':len(current),'bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest()})
  current=[]; current_bytes=0
 for x in items:
  k,repo,lic,sp,sid,p,r,q=x
  block=f'user: {p}\\nsherlock: {r}\\n\\n'
  encoded=block.encode('utf-8')
  if current and current_bytes+len(encoded)>SHARD_MAX_BYTES: flush()
  current.append(block); current_bytes+=len(encoded)
 flush()
 if sum(x['examples'] for x in shards)!=len(items):
  raise RuntimeError(f'{name} shard example count does not match the source rows')
 if any(x['bytes']>SHARD_MAX_BYTES and x['examples']>1 for x in shards):
  raise RuntimeError(f'{name} contains an oversized multi-example shard')
 # Write provenance in a distinct pass so its row count cannot drift from shard output.
 provenance=OUT/f'{name}.provenance.jsonl'
 with provenance.open('w',encoding='utf-8') as pf:
  for row,x in enumerate(items):
   k,repo,lic,sp,sid,p,r,q=x
   pf.write(json.dumps({'row':row,'source':k,'dataset':repo,'license':lic,'source_split':sp,'source_id':sid},ensure_ascii=False)+'\\n')
 written_rows=sum(1 for _ in provenance.open('r',encoding='utf-8'))
 if written_rows!=len(items):
  raise RuntimeError(f'{name} provenance row count {written_rows} does not match source rows {len(items)}')
 return shards

def main():
 start=time.time(); api=HfApi(); revs={k:api.dataset_info(v[0]).sha for k,v in SOURCES.items()}
 audits={k:Counter() for k in SOURCES}; candidates=[]; errors={}
 for k,cfg in SOURCES.items():
  try:
   if cfg[2]=='oasst':
    for sp in ('train','validation'): candidates+=oasst(k,sp,revs[k],audits[k])
   elif cfg[2] in ('prosocial','helpsteer'):
    for sp in ('train','validation'): candidates+=simple_source(k,sp,revs[k],audits[k])
   else:
    for sp in ('train','validation'): candidates+=soc(sp,revs[k],audits[k])
  except Exception as e: errors[k]=f'{type(e).__name__}: {e}'; print('SOURCE ERROR',k,errors[k])
 candidates.sort(key=lambda x:(0 if x[3]=='validation' else 1,SOURCES[x[0]][5],-x[7],hashlib.sha256((norm(x[5])+' '+norm(x[6])).encode()).hexdigest()))
 seenp=set(); seenpair=set(); bands=[defaultdict(list) for _ in range(4)]; fps=[]; kept=[]; templates=Counter()
 for x in candidates:
  k,repo,lic,sp,sid,p,r,q=x; pn=norm(p); rn=norm(r); pk=hashlib.sha256(pn.encode()).hexdigest(); pair=hashlib.sha256((pn+'\n'+rn).encode()).hexdigest()
  if not pn or not rn: audits[k]['normalised_empty']+=1; continue
  if pair in seenpair: audits[k]['exact_duplicate_pair']+=1; continue
  if pk in seenp: audits[k]['duplicate_prompt_across_sources_or_splits']+=1; continue
  fp=simhash(pn); near=False
  if fp>=0:
   for b in range(4):
    for idx in bands[b][(fp>>(16*b))&65535][:250]:
     if (fp^fps[idx]).bit_count()<=3: near=True; break
    if near: break
  if near: audits[k]['near_duplicate_prompt']+=1; continue
  template=re.sub(r'\b\d+\b','NUM',re.sub(r'(?<!^)(?<![.!?] )\b[A-Z][a-z]{2,}\b','PERSON',p)).lower()
  templates[template]+=1
  if templates[template]>30: audits[k]['repeated_template_cap']+=1; continue
  seenp.add(pk); seenpair.add(pair)
  if fp>=0:
   idx=len(fps); fps.append(fp)
   for b in range(4):bands[b][(fp>>(16*b))&65535].append(idx)
  kept.append(x)
 selected=[]; cap_drops=0
 for k,cfg in SOURCES.items():
  for sp,cap in (('train',cfg[3]),('validation',cfg[4])):
   group=[x for x in kept if x[0]==k and x[3]==sp]
   group.sort(key=lambda x:hashlib.sha256((x[4]+x[5]).encode()).hexdigest())
   selected+=group[:cap]; cap_drops+=max(0,len(group)-cap)
 train=[x for x in selected if x[3]=='train']; val=[x for x in selected if x[3]=='validation']
 if len(train)<1000 or len(val)<100: raise RuntimeError(f'Not enough clean data: train={len(train)}, validation={len(val)}; refusing to publish.')
 train_shards=write('train',train)
 validation_shards=write('validation',val)
 source_report={}
 for k,cfg in SOURCES.items():
  source_report[k]={'dataset':cfg[0],'license':cfg[1],'revision':revs.get(k),'train_rows':sum(x[0]==k for x in train),'validation_rows':sum(x[0]==k for x in val),'audit':dict(audits[k]),'error':errors.get(k)}
 manifest={'corpus':'Sherlock AI public conversation corpus v1','generated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'scope':'English everyday conversation and instruction following only; maths content excluded','train_examples':len(train),'validation_examples':len(val),'total_examples':len(train)+len(val),'train_bytes':sum(x['bytes'] for x in train_shards),'validation_bytes':sum(x['bytes'] for x in validation_shards),'shard_max_bytes':SHARD_MAX_BYTES,'train_shards':train_shards,'validation_shards':validation_shards,'scan_seconds':round(time.time()-start,2),'candidate_examples':len(candidates),'kept_before_caps':len(kept),'dropped_by_caps':cap_drops,'train_validation_prompt_overlap':0,'sources':source_report,'licensing':'Mixed-source compilation; per-row provenance records each source licence. No single blanket licence is asserted.','notes':['All selected source splits were scanned before caps.','OASST train and validation splits are kept separate. HelpSteer2 and ProsocialDialog use their official validation split. SOC uses a deterministic chat-ID split.','Only ProsocialDialog rows labelled __casual__ are considered.','No maths content is intentionally retained; automated filtering is not a guarantee of factual correctness.','The active website loader and existing checkpoints were not changed.','Training and validation are written as independently fetchable UTF-8 shards, with complete conversation boundaries and SHA-256 checksums.']}
 (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
 report=['# Public conversation corpus v1 — full row audit','',f"Generated: {manifest['generated_utc']}",f"Training examples: **{len(train):,}**",f"Validation examples: **{len(val):,}**",f"Total selected: **{len(train)+len(val):,}**",'','## Source results','','| Source | Licence | Train | Validation | Rows scanned | Candidates |','|---|---|---:|---:|---:|---:|']
 for k,v in source_report.items():
  a=v['audit']; report.append(f"| {k} | {v['license']} | {v['train_rows']:,} | {v['validation_rows']:,} | {a.get('rows_scanned',0):,} | {a.get('candidate_examples',0):,} |")
 report+=['','## Rejection counts','']
 for k,v in source_report.items():
  report += [f'### {k}','']+[f"- {a.replace('_',' ')}: {n:,}" for a,n in sorted(v['audit'].items())]+(['- Source error: '+v['error']] if v['error'] else [])+['']
 report+=['## Limitations','','- Automated checks flag maths, likely personal data/links, unsuitable content, unsupported markup, malformed rows, duplicate prompts and near-duplicate prompts.','- Automated filters cannot prove every retained answer is factually correct or perfectly relevant.','- The report distinguishes full scanned rows from selected rows after per-source caps.','- Validation prompts are reserved before training rows and deduplicated globally.','- Existing curriculum files, website loader and saved checkpoints were not changed.','']
 (OUT/'AUDIT_REPORT.md').write_text('\n'.join(report),encoding='utf-8')
 attribution=['# Dataset attribution and licences','','This is a mixed-source compilation. Each retained row is tied to its original source and licence in the provenance sidecar. No single blanket licence is asserted.','','| Dataset | Licence | Attribution / conditions |','|---|---|---|','| OpenAssistant OASST1 — https://huggingface.co/datasets/OpenAssistant/oasst1 | Apache-2.0 | Preserve Apache licence and required notices. |','| OpenAssistant OASST2 — https://huggingface.co/datasets/OpenAssistant/oasst2 | Apache-2.0 | Preserve Apache licence and required notices. |','| ProsocialDialog — https://huggingface.co/datasets/allenai/prosocial-dialog | CC BY 4.0 | Credit Ai2 and the dataset authors, link the licence, and identify changes. Only __casual__ rows are considered. |','| NVIDIA HelpSteer2 — https://huggingface.co/datasets/nvidia/HelpSteer2 | CC BY 4.0 | Credit NVIDIA and the dataset authors, link the licence, and identify changes. |','| SOC-2508 — https://huggingface.co/datasets/marcodsn/SOC-2508 | CC BY 4.0 | Credit the dataset author, link the licence, and identify changes. Synthetic conversations. |','','Exact source revisions are recorded in manifest.json; each example has a matching provenance record. Check the source licence before redistribution or commercial use. This register is attribution documentation, not legal advice.','']
 (OUT/'ATTRIBUTION.md').write_text('\n'.join(attribution),encoding='utf-8')
 (OUT/'README.md').write_text(f"# Sherlock AI public conversation corpus v1\n\nTraining: {len(train):,} examples. Validation: {len(val):,}. Maths content excluded.\n\n- train-0001.txt, train-0002.txt, …: sequential training shards (maximum 768 KiB each; conversation boundaries are preserved).\n- validation-0001.txt, …: separate held-out validation shards.\n- *.provenance.jsonl: source, licence, split and original row ID for every example.\n- manifest.json: pinned revisions, counts, per-shard sizes and SHA-256 checksums.\n- AUDIT_REPORT.md: full row-scan and rejection report.\n- ATTRIBUTION.md: source licences and attribution.\n\nNo monolithic train.txt or validation.txt files are generated. The active website loader and existing curriculum checkpoints remain unchanged until the streaming worker is integrated.\n",encoding='utf-8')
 rp=ROOT/'README.md'
 if rp.exists():
  text=rp.read_text(encoding='utf-8'); a='<!-- PUBLIC_CONVERSATION_CORPUS_STATUS_START -->'; b='<!-- PUBLIC_CONVERSATION_CORPUS_STATUS_END -->'
  if a in text and b in text:
   before,rest=text.split(a,1); _,after=rest.split(b,1)
   status=(a+'\n'+f"**Full scan and merge completed:** {len(train):,} training rows and {len(val):,} validation rows ({len(train)+len(val):,} total), from {sum(bool(v['train_rows'] or v['validation_rows']) for v in source_report.values())} contributing sources.\n\n"
   +'The source splits were scanned, filtered, deduplicated and combined in data/public-conversation-v1/. Every retained row has source/licence provenance. Maths content was excluded. The corpus has mixed licences; see the attribution register. The active website loader and saved checkpoints were not changed.\n\n'
   +'See the corpus README, full audit report, and licence register under data/public-conversation-v1/.\n'+b)
   rp.write_text(before+status+after,encoding='utf-8')
 dp=ROOT/'CONVERSATION_DATASET_RESEARCH.md'
 if dp.exists():
  d=dp.read_text(encoding='utf-8').replace("**The public datasets have been researched but have not yet been merged into Sherlock's training files.**",f"A filtered corpus has now been built: {len(train):,} training rows and {len(val):,} validation rows. See data/public-conversation-v1/ for merged data, provenance, audit and licence register. The active loader and checkpoints remain unchanged.")
  dp.write_text(d,encoding='utf-8')
 print(json.dumps({'train':len(train),'validation':len(val),'sources':source_report,'errors':errors},indent=2))
if __name__=='__main__': main()
