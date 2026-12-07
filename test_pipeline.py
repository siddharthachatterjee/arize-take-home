import unittest
from pathlib import Path
from originle_rl import load_rows,split_rows,heuristic_beliefs,Originle
from qwen_grpo import parse_candidates,extract_action,build_states,grpo_reward,action_reward,decision_prompt
ROOT=Path(__file__).resolve().parent
class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=load_rows(ROOT/'countries.csv')
        cls.beliefs=heuristic_beliefs(cls.rows)
    def test_dataset(self):
        self.assertGreaterEqual(len(self.rows),90)
        self.assertEqual(len({r['id'] for r in self.rows}),len(self.rows))
    def test_disjoint(self):
        tr,va,te=split_rows(self.rows)
        a,b,c=map(lambda rows:{r['id'] for r in rows},(tr,va,te))
        self.assertFalse(a&b or a&c or b&c)
    def test_five_clues(self):
        self.assertTrue(all(all(r[f'clue_{i}'] for i in range(1,6)) for r in self.rows))
    def test_rewards(self):
        self.assertGreater(action_reward('GUESS',True,False,10000,250,True),action_reward('GUESS',False,True,10000,250,True))
        self.assertLess(action_reward('REVEAL',False,False,10000,3250,True),0)
    def test_training_states_no_gold(self):
        states=build_states(self.rows[:2],self.beliefs)
        self.assertGreater(len(states),4)
        # The prompts may mention a country as a candidate, but never expose the hidden reward label.
        self.assertNotIn('correct_now',states[0]['prompt'])
        self.assertIn('Visible clues',states[0]['prompt'])
    def test_extract_action(self):
        self.assertEqual(extract_action('REVEAL'), 'REVEAL')
        self.assertEqual(extract_action('<think>x</think> GUESS'),'GUESS')
    def test_grpo_reward(self):
        scores=grpo_reward(['GUESS','REVEAL'],[True,False],[False,True],[10000,10000],[250,250],[True,True])
        self.assertEqual(len(scores),2)
        self.assertGreater(scores[0],scores[1])
    def test_country_prediction_parse(self):
        self.assertEqual(parse_candidates('{"candidates":[{"country":"Japan","confidence":0.8}]}')[0]['country'],'Japan')
    def test_game(self):
        g=Originle(self.rows[0],self.beliefs); g.step('reveal');self.assertEqual(g.points,9750)
if __name__=='__main__':unittest.main()
