"""Originle: frozen Gemini beliefs + learned information-acquisition policy.

Train a genuine stochastic binary policy using episodic REINFORCE, not LLM fine-tuning.
Actual geography answers are never observed by the policy, only environment scorer.
"""
import csv, json, math, os, random, time, re
from pathlib import Path
from contextlib import nullcontext
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

START=10000
GUESS_PRICE=1000
REVEAL=(250,1250,2250,3250)
FEATURES=('confidence','margin','clue_fraction','points_fraction','guesses_left','next_reveal_fraction','candidates_left')


def load_rows(path):
    with open(path,encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
    for row in rows:
        assert row.get('id') and row.get('country') and all(row.get('clue_'+str(i)) for i in range(1,6)), row
    return rows


def split_rows(rows,seed=42):
    rows=list(rows); random.Random(seed).shuffle(rows)
    # Country-disjoint train/validation/test (~60/20/20).
    n=len(rows); ntest=max(2,round(.2*n)); nval=max(2,round(.2*n))
    assert n>ntest+nval
    return rows[:n-ntest-nval], rows[n-ntest-nval:n-ntest], rows[n-ntest:]


def normalize(s):
    return re.sub(r'[^a-z0-9]+',' ',str(s).casefold()).strip()


def heuristic_beliefs(rows):
    """Synthetic smoke-test beliefs. NEVER report as Gemini evidence."""
    out={}
    for row in rows:
        country=row['country']
        out[row['id']]=[]
        for k in range(5):
            # Intentionally imperfect low-clue guesses, oracle-assisted for unit tests only.
            if k < 2:
                answers=[{'country':'Canada','confidence':.43},{'country':country,'confidence':.29}]
            else:
                answers=[{'country':country,'confidence':min(.98,.69+.10*(k-2))},
                         {'country':'Canada','confidence':.08}]
            out[row['id']].append(answers)
    return out


def get_gemini_beliefs(rows,cache_path,model='gemini-3.5-flash-lite',rpm=8):
    """Get 2 ranked countries per clue level; no unrevealed clues or gold in prompt.
    Checkpoint after each response and honor rate limits. Keep model fixed across policies.
    """
    if not os.getenv('GEMINI_API_KEY'):
        raise RuntimeError('Set GEMINI_API_KEY for real evaluations, or use synthetic smoke mode')
    from google import genai
    from google.genai import types
    client=genai.Client(api_key=os.environ['GEMINI_API_KEY'])
    cache_path=Path(cache_path); cache_path.parent.mkdir(parents=True,exist_ok=True)
    payload=json.loads(cache_path.read_text()) if cache_path.exists() else {'model':model,'beliefs':{}}
    if payload['model']!=model:
        raise ValueError('Cache model mismatch: do not reuse beliefs across different Gemini models')
    beliefs=payload['beliefs']; last_call=[0.0]
    for row in rows:
        key=row['id']; beliefs.setdefault(key,{})
        for k in range(1,6):
            if str(k) in beliefs[key]: continue
            prompt=("Country identification. Given ONLY these clues, return two different most likely "
                    "country names ranked by your estimated probability of correctness. "
                    "Return JSON with a 'candidates' array of objects {country, confidence} "
                    "where confidence is your subjective probability from 0 to 1. "
                    "Do not use external tools. Do not return more than two countries. "
                    "Clues: "+json.dumps([row['clue_'+str(i)] for i in range(1,k+1)],ensure_ascii=False))
            for attempt in range(7):
                elapsed=time.monotonic()-last_call[0]
                if elapsed<60/max(rpm,1):time.sleep(60/max(rpm,1)-elapsed)
                last_call[0]=time.monotonic()
                try:
                    response=client.models.generate_content(model=model,contents=prompt,
                        config=types.GenerateContentConfig(temperature=0,
                            response_mime_type='application/json'))
                    candidate_list=json.loads(response.text or '{}').get('candidates',[])
                    clean=[]; seen=set()
                    for c in candidate_list:
                        name=str(c.get('country','')).strip(); n=normalize(name)
                        if name and n not in seen:
                            seen.add(n); clean.append({'country':name,'confidence':max(0,min(1,float(c.get('confidence',0))))})
                    if not clean:raise ValueError('Empty response; retry')
                    beliefs[key][str(k)]=clean[:2]
                    cache_path.write_text(json.dumps(payload,indent=2))
                    print('Cached',key,'clue',k,flush=True)
                    break
                except Exception as e:
                    if attempt==6:raise
                    msg=str(e); match=re.search(r'(?:retry in |retryDelay.{0,8})([\d.]+)s',msg,re.I)
                    delay=max(float(match.group(1)) if match else 0,8*2**min(attempt,3))+2
                    print('Gemini retry:',str(e)[:100],'sleep',delay,flush=True)
                    time.sleep(delay)
    return {cid:[levels[str(k)] for k in range(1,6)] for cid,levels in beliefs.items() if all(str(k) in levels for k in range(1,6))}


class Originle:
    def __init__(self,row,beliefs):
        self.row=row; self.beliefs=beliefs[row['id']]; self.clue=0; self.points=START
        self.guesses_at_clue=0; self.guessed=set(); self.done=False; self.won=False
        self.history=[]
        self.accepted={normalize(row['country'])} | {normalize(x.strip()) for x in row.get('aliases','').split('|') if x.strip()}
    def candidates(self):
        return [p for p in self.beliefs[self.clue] if normalize(p['country']) not in self.guessed]
    def features(self):
        opts=self.candidates(); conf=float(opts[0]['confidence']) if opts else 0.
        second=float(opts[1]['confidence']) if len(opts)>1 else 0.
        cost=REVEAL[self.clue] if self.clue<4 else 0
        return np.array([conf,max(0,conf-second),self.clue/4,self.points/START,
                         (2-self.guesses_at_clue)/2,cost/START,min(1,len(opts)/2)],dtype=np.float32)
    def actions(self):
        can_guess=self.guesses_at_clue<2 and bool(self.candidates()) and self.points>=GUESS_PRICE
        can_reveal=self.clue<4 and self.points>=REVEAL[self.clue]
        if not can_guess and not can_reveal:self.done=True
        return can_guess,can_reveal
    def step(self,action):
        if self.done:raise RuntimeError('Game over')
        guess_ok,reveal_ok=self.actions()
        if action=='guess' and guess_ok:
            answer=self.candidates()[0]; country=answer['country']; self.points-=GUESS_PRICE
            self.guesses_at_clue+=1; self.guessed.add(normalize(country))
            correct=normalize(country) in self.accepted
            self.history.append({'action':'guess','clue':self.clue+1,'country':country,
                'confidence':answer['confidence'],'correct':correct,'remaining':self.points})
            if correct:self.won=True;self.done=True
            elif self.guesses_at_clue>=2:
                if self.clue==4:self.done=True
                elif self.points>=REVEAL[self.clue]:self.step('reveal')
                else:self.done=True
        elif action=='reveal' and reveal_ok:
            self.points-=REVEAL[self.clue]; self.clue+=1;self.guesses_at_clue=0
            self.history.append({'action':'reveal','clue':self.clue+1,'remaining':self.points})
        else:raise ValueError(f'Illegal {action}, allowed {guess_ok,reveal_ok}')
        if not self.done:self.actions()
        return self.reward if self.done else 0.
    @property
    def reward(self):return (self.points/START) if self.won else 0.
    def result(self,policy):
        return {'id':self.row['id'],'country':self.row['country'],'policy':policy,
            'won':self.won,'score':self.points if self.won else 0,'reward':self.reward,
            'guesses':sum(a['action']=='guess' for a in self.history),
            'clues_seen':self.clue+1,'actions':self.history}


class DecisionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(len(FEATURES),32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,2))
    def forward(self,x):return self.net(x)


def action_for(policy,game,net=None,stochastic=False):
    guess,reveal=game.actions()
    if not (guess or reveal):return None,None,None
    if not reveal:return 'guess',None,None
    if not guess:return 'reveal',None,None
    if policy=='all_clues':return 'reveal',None,None
    if policy=='two_guesses':return 'guess',None,None
    if policy=='one_guess':return ('guess' if game.guesses_at_clue==0 else 'reveal'),None,None
    if policy=='threshold':return ('guess' if game.features()[0]>=.75 else 'reveal'),None,None
    if policy=='rl':
        device=next(net.parameters()).device
        x=torch.tensor(game.features(),device=device).unsqueeze(0)
        logits=net(x).squeeze(0)
        mask=torch.tensor([guess,reveal],device=device)
        logits=logits.masked_fill(~mask,-1e9)
        dist=Categorical(logits=logits)
        selected=dist.sample() if stochastic else logits.argmax()
        return ['guess','reveal'][selected.item()],dist.log_prob(selected),dist.entropy()
    raise ValueError(policy)


def run_game(row,beliefs,policy,net=None,stochastic=False,tracer=None):
    game=Originle(row,beliefs)
    ctx=tracer.start_as_current_span('originle.game') if tracer else nullcontext(None)
    with ctx as span:
        if span:
            span.set_attribute('originle.policy',policy);span.set_attribute('originle.country_id',row['id'])
        logps=[]; entropies=[]
        for _ in range(25):
            if game.done:break
            x=game.features().tolist();act,lp,entropy=action_for(policy,game,net,stochastic)
            if act is None:break
            decision_ctx=tracer.start_as_current_span('originle.decision') if tracer else nullcontext(None)
            with decision_ctx as decision:
                if decision:
                    decision.set_attribute('input.value',json.dumps({'features':x,'clue':game.clue+1,'points':game.points}))
                    decision.set_attribute('originle.action',act)
                    decision.set_attribute('originle.confidence',float(x[0]))
                before=len(game.history)
                game.step(act)
                if decision:decision.set_attribute('output.value',json.dumps(game.history[before:]))
            if lp is not None:logps.append(lp);entropies.append(entropy)
        else:raise RuntimeError('Exceeded maximum actions')
        result=game.result(policy)
        if span:
            span.set_attribute('originle.win',result['won']);span.set_attribute('originle.score',result['score'])
            span.set_attribute('output.value',json.dumps({k:v for k,v in result.items() if k!='actions'}))
    return result,logps,entropies


def train_policy(train_rows,val_rows,beliefs,epochs=1500,seed=42,lr=0.003,tracer=None):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=DecisionNet().to(device); optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    baseline=.0; hist=[]; best=-1;best_weights=None; max_score=0
    for epoch in range(1,epochs+1):
        row=random.choice(train_rows)
        result,logps,entropies=run_game(row,beliefs,'rl',model,True)
        reward=result['reward']; baseline=.95*baseline+.05*reward
        if logps:
            advantage=reward-baseline
            loss= -torch.stack(logps).sum()*advantage - .005*torch.stack(entropies).sum()
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
        if epoch % 50==0 or epoch==1:
            val_results=[run_game(r,beliefs,'rl',model,False)[0] for r in val_rows]
            val_mean=float(np.mean([r['score'] for r in val_results]))
            hist.append({'epoch':epoch,'training_reward':reward,'baseline':baseline,
                         'val_mean_score':val_mean,'val_win_rate':float(np.mean([r['won'] for r in val_results]))})
            if tracer:
                with tracer.start_as_current_span('originle.rl.validation') as span:
                    for k,v in hist[-1].items():span.set_attribute('originle.'+k,v)
            if val_mean>best:
                best=val_mean;best_weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            print(f"epoch {epoch:4d} | training reward {reward:.2f} | val score {val_mean:.0f}")
    if best_weights:model.load_state_dict(best_weights)
    return model,hist


def compare(rows,beliefs,model,tracer=None,untrained=None):
    results=[]
    with torch.no_grad():
        policies=['all_clues','one_guess','two_guesses','threshold','rl']
        if untrained is not None:policies.insert(-1,'untrained')
        for policy in policies:
            for row in rows:
                r,_,_=run_game(row,beliefs,'rl' if policy=='untrained' else policy,
                                  untrained if policy=='untrained' else model,False,tracer)
                r['policy']=policy
                results.append(r)
    return results


def summarize(results):
    summary=[]
    for policy in sorted(set(r['policy'] for r in results)):
        subset=[r for r in results if r['policy']==policy]
        summary.append({'policy':policy,'n':len(subset),'mean_score':round(float(np.mean([r['score'] for r in subset])),1),
          'win_rate':round(float(np.mean([r['won'] for r in subset])),3),
          'avg_guesses':round(float(np.mean([r['guesses'] for r in subset])),2),
          'avg_clues':round(float(np.mean([r['clues_seen'] for r in subset])),2)})
    return summary


def write_results(folder,results,history,summary):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    (folder/'test_games.json').write_text(json.dumps(results,indent=2))
    (folder/'training_history.json').write_text(json.dumps(history,indent=2))
    with (folder/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    (folder/'summary.json').write_text(json.dumps(summary,indent=2))


def phoenix_tracer(endpoint='',api_key=''):
    if not endpoint:
        print('Phoenix disabled: set a publicly reachable PHOENIX_COLLECTOR_ENDPOINT for Colab. localhost on your Mac is not reachable from Colab.')
        return None,None
    from phoenix.otel import register
    kwargs={'project_name':'originle-rl','endpoint':endpoint, 'protocol':'http/protobuf', 'batch':True}
    if api_key:kwargs['api_key']=api_key
    provider=register(**kwargs)
    return provider.get_tracer('originle.rl'),provider
