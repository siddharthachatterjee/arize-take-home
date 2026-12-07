"""Publish *saved* Qwen held-out rollouts to self-hosted Phoenix. No GPU or LLM required.
This creates new replay spans from saved outcomes, not original Colab training traces.
"""
import argparse,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--results',default='results/test_games.json')
    p.add_argument('--endpoint',default='http://localhost:6006')
    p.add_argument('--project',default='originle-qwen-eval')
    args=p.parse_args()
    from phoenix.otel import register
    provider=register(project_name=args.project,endpoint=args.endpoint.rstrip('/')+'/v1/traces',
                      protocol='http/protobuf',batch=True)
    tracer=provider.get_tracer('originle.replay')
    games=json.loads(Path(args.results).read_text())
    for game in games:
        with tracer.start_as_current_span('originle.replayed_game') as span:
            span.set_attribute('originle.policy',game['policy'])
            span.set_attribute('originle.country_id',game['id'])
            span.set_attribute('originle.score',int(game['score']))
            span.set_attribute('originle.won',bool(game['won']))
            span.set_attribute('originle.replayed_from_saved_results',True)
            for i,act in enumerate(game['actions']):
                with tracer.start_as_current_span('originle.saved_decision') as child:
                    child.set_attribute('originle.step',i)
                    child.set_attribute('originle.action',act['action'])
                    child.set_attribute('originle.clue',int(act['clue']))
                    child.set_attribute('originle.points_after',int(act['remaining']))
                    if 'country' in act:child.set_attribute('originle.guess',act['country'])
                    if 'confidence' in act:child.set_attribute('originle.confidence',float(act['confidence']))
                    if 'correct' in act:child.set_attribute('originle.correct',bool(act['correct']))
    provider.force_flush()
    print(f'Replayed {len(games)} saved games to {args.endpoint} project {args.project}')
if __name__=='__main__':main()
