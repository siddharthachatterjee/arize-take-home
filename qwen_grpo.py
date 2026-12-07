"""Originle Qwen3-0.6B LoRA/GRPO: a contextual decision-policy experiment.

Fine-tunes model WEIGHTS to emit GUESS/REVEAL using reward on one-step state examples.
It is not multi-turn episodic GRPO. Held-out game rollouts measure the real objective.
No ground truth or future clues are included in inference prompts.
"""
from __future__ import annotations
import argparse, csv, json, os, random, re, time
from pathlib import Path
from contextlib import nullcontext

from originle_rl import (load_rows,split_rows,Originle,heuristic_beliefs,get_gemini_beliefs,
                        normalize,phoenix_tracer,summarize,run_game)

MODEL='Qwen/Qwen3-0.6B'

def parse_candidates(text):
    match=re.search(r'\{.*\}',text,re.S)
    try:
        obj=json.loads(match.group(0) if match else text)
        choices=obj.get('candidates',[])
    except Exception:
        choices=[]
    result=[];seen=set()
    for c in choices:
        try:
            name=str(c['country']).strip();conf=float(c.get('confidence',0.5))
            if name and normalize(name) not in seen:
                result.append({'country':name,'confidence':max(0.,min(1.,conf))})
                seen.add(normalize(name))
        except (KeyError,ValueError,TypeError):pass
    return result[:2]

def qwen_beliefs(rows, cache_path, model_name=MODEL, max_countries=None):
    """Build frozen Qwen country guesses WITHOUT gold answer or future clues in prompts."""
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    path=Path(cache_path);path.parent.mkdir(parents=True,exist_ok=True)
    payload=json.loads(path.read_text()) if path.exists() else {'model':model_name,'beliefs':{}}
    if payload['model']!=model_name:raise ValueError('Cache model mismatch')
    tok=AutoTokenizer.from_pretrained(model_name)
    model=AutoModelForCausalLM.from_pretrained(model_name,torch_dtype='auto',device_map='auto')
    model.eval()
    done_rows=rows[:max_countries] if max_countries else rows
    for row in done_rows:
        levels=payload['beliefs'].setdefault(row['id'],{})
        for k in range(1,6):
            if str(k) in levels:continue
            # Key fix: inclusive of newest revealed clue.
            clues=[row[f'clue_{i}'] for i in range(1,k+1)]
            question=('Given ONLY these clues, name the top two possible countries with self-estimated confidence. '
                      'Output ONLY JSON: {"candidates":[{"country":"...","confidence":0.6}, '
                      '{"country":"...","confidence":0.3}]} . Do not invent a clue.\n'
                      +'\n'.join(f'{i}. {v}' for i,v in enumerate(clues,1)))
            chat=[{'role':'user','content':question}]
            enc=tok.apply_chat_template(chat,tokenize=True,add_generation_prompt=True,
                                        enable_thinking=False,return_tensors='pt').to(model.device)
            with torch.no_grad():out=model.generate(enc,max_new_tokens=100,do_sample=False,
                                                     pad_token_id=tok.eos_token_id)
            raw=tok.decode(out[0,enc.shape[-1]:],skip_special_tokens=True)
            picks=parse_candidates(raw)
            if not picks:
                # Record a harmless wrong answer; never replace with the gold country.
                picks=[{'country':'UNKNOWN','confidence':0.0}]
            levels[str(k)]=picks
            path.write_text(json.dumps(payload,indent=2,ensure_ascii=False))
            print(f'Qwen cache {row["id"]} {k}/5',flush=True)
    del model
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return unpack_beliefs(payload,done_rows)

def unpack_beliefs(payload,rows):
    out={}
    for row in rows:
        levels=payload['beliefs'].get(row['id'],{})
        if all(str(i) in levels for i in range(1,6)):
            out[row['id']]=[levels[str(i)] for i in range(1,6)]
    return out

def load_or_generate_beliefs(rows,source,cache,model_name,rpm):
    path=Path(cache)
    if source=='synthetic':return heuristic_beliefs(rows)
    if source=='gemini':return get_gemini_beliefs(rows,path,model=model_name,rpm=rpm)
    if source=='qwen':return qwen_beliefs(rows,path,model_name=MODEL)
    raise ValueError(source)

def decision_prompt(game):
    opts=game.candidates()
    best=opts[0] if opts else {'country':'UNKNOWN','confidence':0.0}
    second=opts[1] if len(opts)>1 else {'country':'NONE','confidence':0.0}
    cost= [250,1250,2250,3250,0][game.clue]
    visible='\n'.join(f'- {game.row[f"clue_{i}"]}' for i in range(1,game.clue+2))
    # Do not include gold country, future clues or whether a candidate is correct.
    return ("You are the decision policy for a geography guessing agent. "
            "Choose GUESS (submit the leading candidate) or REVEAL (buy another clue). "
            "A correct guess ends the game. A wrong guess costs 1000. "
            "The game starts at 10000 points. Maximize the final remaining score. "
            "Reply with exactly one token: GUESS or REVEAL.\n"
            f"Visible clues:\n{visible}\n"
            f"Leading candidate: {best['country']} (self-estimated confidence {best['confidence']:.2f})\n"
            f"Second candidate: {second['country']} (confidence {second['confidence']:.2f})\n"
            f"Points: {game.points}. Incorrect guesses already this clue: {game.guesses_at_clue}. "
            f"Reveal price: {cost if game.clue<4 else 'not available'}.\nDecision:")

def build_states(rows,beliefs):
    """Construct off-policy single-step states; no oracle information in prompts."""
    samples=[]
    for row in rows:
        for clue in range(5):
            for wrongs in (0,1):
                g=Originle(row,beliefs);g.clue=clue;g.guesses_at_clue=wrongs
                g.points=10000-sum([250,1250,2250,3250][:clue])-1000*wrongs
                if g.points<1000:continue
                if wrongs:
                    # Simulate one prior rejected top candidate if available.
                    prev=g.candidates()
                    if prev:g.guessed.add(normalize(prev[0]['country']))
                opts=g.candidates()
                if not opts:continue
                correct=normalize(opts[0]['country']) in g.accepted
                next_correct=False
                if clue<4:
                    next_options=beliefs[row['id']][clue+1]
                    next_correct=any(normalize(c['country']) in g.accepted for c in next_options)
                samples.append({'prompt':decision_prompt(g),
                                'correct_now':correct,'next_correct':next_correct,
                                'points':g.points,'reveal_cost':([250,1250,2250,3250,0][clue]),
                                'reveal_available':clue<4,'clue_index':clue})
    return samples

def action_reward(action, correct_now, next_correct, points, reveal_cost, reveal_available, **kwargs):
    """One-step proxy rewards; NOT terminal episode reward.
    Future correctness is used ONLY as a training reward label, never passed to model.
    """
    if action=='GUESS':
        return (max(0,(points-1000)/10000) if correct_now else -0.25)
    if action=='REVEAL' and reveal_available:
        # Value-of-information proxy: cheap reveal beneficial if it changes outcome.
        # Explicit approximation, validated by actual game scores after training.
        return (0.65 if next_correct and not correct_now else 0.12 if next_correct else -0.10) - reveal_cost/10000
    return -0.6

def extract_action(text):
    t=str(text).upper().strip()
    t=re.sub(r'<THINK>.*?</THINK>','',t,flags=re.S).strip()
    m=re.search(r'\b(GUESS|REVEAL)\b',t)
    return m.group(1) if m else 'INVALID'

def grpo_reward(completions, correct_now, next_correct, points, reveal_cost, reveal_available, **kwargs):
    results=[]
    for completion,c,n,p,cost,available in zip(completions,correct_now,next_correct,points,reveal_cost,reveal_available):
        if isinstance(completion,list):
            text=' '.join(str(m.get('content','')) for m in completion)
        else:text=str(completion)
        act=extract_action(text)
        results.append(action_reward(act,bool(c),bool(n),int(p),int(cost),bool(available)))
    return results

def load_policy(model_path=None):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import PeftModel
    tok=AutoTokenizer.from_pretrained(MODEL)
    model=AutoModelForCausalLM.from_pretrained(MODEL,torch_dtype='auto',device_map='auto')
    if model_path:model=PeftModel.from_pretrained(model,str(model_path))
    model.eval()
    return tok,model

def generate_decision(tok,model,prompt):
    import torch
    encoded=tok(prompt,return_tensors='pt',truncation=True,max_length=1024).to(model.device)
    with torch.no_grad():
        out=model.generate(**encoded,max_new_tokens=6,do_sample=False,pad_token_id=tok.eos_token_id)
    return extract_action(tok.decode(out[0,encoded['input_ids'].shape[-1]:],skip_special_tokens=True))

def qwen_rollout(row,beliefs,tok,model,name='qwen',tracer=None):
    game=Originle(row,beliefs)
    ctx=tracer.start_as_current_span('originle.qwen.game') if tracer else nullcontext(None)
    with ctx as span:
        if span:span.set_attribute('originle.policy',name);span.set_attribute('originle.country_id',row['id'])
        for _ in range(25):
            if game.done:break
            guess,reveal=game.actions()
            if not (guess or reveal):break
            prompt=decision_prompt(game)
            raw=generate_decision(tok,model,prompt)
            act={'GUESS':'guess','REVEAL':'reveal'}.get(raw)
            if act=='guess' and not guess:act='reveal' if reveal else None
            if act=='reveal' and not reveal:act='guess' if guess else None
            if act is None:act='guess' if guess else 'reveal'
            child=tracer.start_as_current_span('originle.qwen.decision') if tracer else nullcontext(None)
            with child as s:
                if s:
                    s.set_attribute('input.value',prompt)
                    s.set_attribute('originle.raw_action',raw)
                    s.set_attribute('originle.action',act)
                    s.set_attribute('originle.points_before',game.points)
                game.step(act)
                if s:s.set_attribute('originle.points_after',game.points)
        r=game.result(name)
        if span:span.set_attribute('originle.score',r['score']);span.set_attribute('originle.won',r['won'])
    return r

def train_grpo(train_rows,beliefs,out_dir,steps=30):
    from datasets import Dataset
    from trl import GRPOTrainer,GRPOConfig
    from peft import LoraConfig
    from transformers import AutoTokenizer
    states=build_states(train_rows,beliefs)
    if len(states)<8:raise ValueError('Not enough states to train')
    dataset=Dataset.from_list(states)
    tok=AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:tok.pad_token=tok.eos_token
    config=GRPOConfig(output_dir=str(out_dir),per_device_train_batch_size=2,
          gradient_accumulation_steps=4,num_generations=2,
          max_completion_length=8,
          learning_rate=3e-5,num_train_epochs=1,max_steps=steps,
          logging_steps=5,save_steps=steps,report_to='none',
          bf16=True,gradient_checkpointing=True,
          temperature=0.9,remove_unused_columns=False,
          model_init_kwargs={"dtype":"bfloat16"})
    lora=LoraConfig(r=8,lora_alpha=16,lora_dropout=0.05,bias='none',
                    task_type='CAUSAL_LM',target_modules=['q_proj','v_proj'])
    trainer=GRPOTrainer(model=MODEL,args=config,train_dataset=dataset,
                        reward_funcs=grpo_reward,peft_config=lora,processing_class=tok)
    trainer.train()
    adapter=Path(out_dir)/'adapter'; trainer.save_model(str(adapter))
    del trainer
    import torch
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return adapter

def run(args):
    import torch
    random.seed(42);torch.manual_seed(42)
    rows=load_rows(args.csv)
    if args.limit:rows=rows[:args.limit]
    if len(rows)<12:raise ValueError('Need at least 12 rows for country-disjoint evaluation')
    train,val,test=split_rows(rows,seed=args.seed)
    print(f'Country split: {len(train)} train / {len(val)} validation / {len(test)} test')
    cache=args.cache or f'cache/{args.beliefs}_{args.model.replace("/","_")}.json'
    beliefs=load_or_generate_beliefs(rows,args.beliefs,cache,args.model,args.rpm)
    print('Cached beliefs',len(beliefs),'countries')
    if len(beliefs)<len(rows):raise ValueError('Incomplete beliefs cache')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    (out/'split.json').write_text(json.dumps({'train':[r['id'] for r in train],
         'val':[r['id'] for r in val],'test':[r['id'] for r in test]},indent=2))
    provider=None;tracer=None
    if args.phoenix:
        tracer,provider=phoenix_tracer(args.phoenix.rstrip('/')+'/v1/traces')
    try:
        before=[];after=[]
        if args.phase in ('all','evaluate'):
            tok,base=load_policy()
            before=[qwen_rollout(r,beliefs,tok,base,'qwen_base',tracer) for r in test]
            del base
            if torch.cuda.is_available():torch.cuda.empty_cache()
        if args.phase in ('all','train'):
            adapter=train_grpo(train,beliefs,out/'qwen_grpo',args.steps)
        else:adapter=Path(args.adapter)
        if args.phase in ('all','evaluate'):
            tok,tuned=load_policy(adapter)
            after=[qwen_rollout(r,beliefs,tok,tuned,'qwen_grpo',tracer) for r in test]
            del tuned
            if torch.cuda.is_available():torch.cuda.empty_cache()
            baselines=[]
            for policy in ('all_clues','one_guess','two_guesses','threshold'):
                baselines.extend(run_game(r,beliefs,policy,tracer=tracer)[0] for r in test)
            outputs=before+after+baselines
            (out/'test_games.json').write_text(json.dumps(outputs,indent=2))
            stats=summarize(outputs)
            with (out/'summary.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(stats[0]));w.writeheader();w.writerows(stats)
            print(json.dumps(stats,indent=2))
    finally:
        if provider:provider.force_flush()

def cli():
    p=argparse.ArgumentParser()
    p.add_argument('--csv',default='countries.csv')
    p.add_argument('--beliefs',choices=['gemini','qwen','synthetic'],default='qwen')
    p.add_argument('--model',default='gemini-3.5-flash-lite',help='Gemini model for beliefs source=gemini')
    p.add_argument('--cache',default='')
    p.add_argument('--rpm',type=int,default=8)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--steps',type=int,default=30)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--phase',choices=['train','evaluate','all'],default='all')
    p.add_argument('--adapter',default='results/qwen_grpo/adapter')
    p.add_argument('--phoenix',default='',help='Phoenix accessible URL from this runtime, e.g. http://localhost:6006')
    p.add_argument('--out',default='results')
    args=p.parse_args()
    if args.beliefs=='synthetic':print('SYNTHETIC SMOKE TEST ONLY: oracle-assisted guesses; do NOT report as evaluation evidence.')
    run(args)
if __name__=='__main__':cli()
