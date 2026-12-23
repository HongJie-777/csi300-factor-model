"""Small deterministic tests of the validation-only trend policy and its budget."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from eval.early import rolling_check,robust_slope
from scripts.study import train_with_reviews


def series(n):
    t=np.arange(1,n+1)
    return pd.DataFrame(dict(epoch=t, name='full', year=2025, net=t*.01, rank_ic=t*.001,
                             icir=t*.002, sharpe=-t, score=-t))


class TimingTests(unittest.TestCase):
    def test_plateau_and_minimum(self):
        df=series(16)
        df[['net','icir','rank_ic']]=0.
        self.assertFalse(any(c['stop'] for c in rolling_check(df.iloc[:9])))
        self.assertEqual(next(c['epoch'] for c in rolling_check(df) if c['stop']),10)

    def test_direction(self):
        df=series(14)
        df['icir'] *= -1
        self.assertTrue(all(c['improved']==2 and not c['stop'] for c in rolling_check(df)))
        df['rank_ic'] *= -1
        self.assertTrue(rolling_check(df.iloc[:10])[-1]['stop'])
        self.assertAlmostEqual(robust_slope([1,2,3,1000,5,6]),1.)

    def test_patience_and_no_lookahead(self):
        df=series(18)
        df.loc[8:,['net','icir','rank_ic']]=0.
        checks=rolling_check(df.sample(frac=1,random_state=1))
        when=next(c['epoch'] for c in checks if c['stop'])
        self.assertGreater(when,10)
        self.assertEqual(checks[when-6]['streak'],3)
        altered=df.copy()
        altered.loc[when:,['net','icir','rank_ic']]=1.
        self.assertEqual(rolling_check(altered)[:when-5],rolling_check(df.iloc[:when]))
        self.assertFalse(rolling_check(altered)[-3]['stop'])

    def test_guardrails(self):
        for invalid in [series(10).iloc[1:],series(10).assign(year=2026),
                        series(10).assign(name='O02'),series(10).assign(net=np.nan)]:
            with self.assertRaises(ValueError):
                rolling_check(invalid)

    def test_budget(self):
        with patch('scripts.study.run') as run,patch('eval.early.review') as review,patch('eval.study.save') as save:
            review.side_effect=[None,None,12]
            self.assertEqual(train_with_reviews(None,30),12)
            self.assertEqual([c.args[1] for c in run.call_args_list],[10,11,12])
            self.assertEqual(save.call_args.args[1]['reason'],'trend')
            review.side_effect=[None,None]
            self.assertEqual(train_with_reviews(None,11),11)
            self.assertEqual(save.call_args.args[1]['reason'],'budget')


if __name__=='__main__':
    unittest.main()
