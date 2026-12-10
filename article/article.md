# How far does a leaderboard have to move before the winner changes?

Every few weeks a new AI model "tops the leaderboard". The headline says model A beats model B. Almost nobody asks the next question: beats it by how much, and how fragile is that win?

I recently worked on exactly that question for one kind of leaderboard and wrote it up as a paper. Here is what I did and what I found, in plain words.

## First, what is being ranked

When a chatbot is trained to give better answers, there is usually a second model in the background acting as a judge. It looks at two answers and says which one is better. That judge is called a **reward model**, and the chatbot learns from its verdicts. If the judge has bad taste, the chatbot learns bad taste.

So people built leaderboards for judges. The best known is **RewardBench** (from the Allen Institute for AI), and its newer version, **RewardBench 2**. They show each judge thousands of pairs of answers where the better one is known, and count how often the judge picks correctly.

## A leaderboard score is a recipe

You don't get one number out of a benchmark. You get a score for each part, and then someone decides how to mix them.

![A leaderboard score is a recipe](img/0-recipe.png)

RewardBench mixes four parts equally: everyday chat, harder chat, safety, and reasoning (maths and code). 25% each. That is a sensible choice. But it is a choice. Someone who cares more about safety might reasonably use 30%. Someone building a coding assistant might give reasoning more.

Here is why that matters. Take two made-up models:

![Same scores, different weights, different winner](img/1-toy-flip.png)

Model A is better at chat. Model B is better at safety. With a 50/50 mix, A wins. Move just 5% of the weight from chat to safety and B wins. Nobody's scores changed. Only the recipe did.

So the useful question is not "who is first?" It is: **how much would the recipe have to change before the order changes?** If the answer is "a lot", the win is solid. If it is "a tiny bit", the win is mostly a product of the recipe.

## What I measured

For any two models, I calculated the smallest change to the mix that makes them tie. I measure it as "what share of the total weight do you have to move from some parts to others". I'll call it the **flip distance**.

- Flip distance of 2%: shuffle 2% of the weight around and the lead is gone. Fragile.
- Flip distance of 50%: you would have to rebuild half the recipe. Solid.
- Some pairs can never tie: the leader is better at every single part, so no mix saves the other model.

The nice part is that this has an exact answer, not a guess. You don't need to try thousands of random recipes. Take weight away from the parts where the leader is furthest ahead, give it to the part where the leader is weakest, and stop the moment the gap closes. That greedy rule is provably the cheapest way to do it. (The paper has the proof, and I also checked it against a standard optimisation solver on every case: they agree.)

I did this using the public, question-by-question results that RewardBench releases for every submitted model, so I could rebuild every score from scratch.

## Finding 1: the #1 spot on RewardBench is close

On RewardBench, the top judge (INF-ORM-Llama3.1-70B) leads the second (QRM-Gemma-2-27B) by 0.67 points out of 100.

![The real #1 vs #2 on RewardBench](img/2-real-flip.png)

Moving about 6% of the weight is enough to make it a tie: take a little from two test sets (one adversarial chat test, and one that checks the model doesn't refuse harmless questions) and give it to a safety test called DoNotAnswer.

Is that a reasonable recipe? That is a judgement call, and that's the point. The leaderboard doesn't show you that this judgement call decides first place.

There is a second, separate wobble. If you randomly resample which questions are in the test, the order of these two models already reverses about 8% of the time, with the recipe left untouched.

## Finding 2: about half the top-10 matchups are this close

There are 45 possible pairs among the top 10 models. For each one I computed the flip distance.

![How much weight must move to tie two top-10 models](img/3-tie-curve.png)

Read the blue line like this: on RewardBench, if you allow yourself to move 10% of the weight, more than half of all top-10 matchups can be tied.

![Half the top-10 matchups can be tied with a 10% nudge](img/4-counts.png)

- **RewardBench:** 23 of 45 pairs can be tied by moving at most 10% of the weight. 9 of them need 5% or less.
- **RewardBench 2 (five parts):** only 12 of 45. It looks much more stable.
- **RewardBench 2 with all six parts:** back to 23 of 45.

Why does RewardBench 2 have two versions here? That brings me to the surprise.

## Finding 3: some of the published numbers don't add up

To check my rebuilt scores, I compared them with the numbers the leaderboard publishes. Most matched exactly. Some did not.

RewardBench 2 has a part called **Ties**, which tests questions with several equally correct answers. For every one of the 174 models with complete Ties results, the published Ties score differs from the plain average of that model's own Ties questions. The typical gap is 9 points out of 100.

![Published Ties score vs the plain average of its items](img/5-ties-audit.png)

To be fair to the authors: the Ties score is meant to be more than a plain average. It also uses how confidently the judge separates good from bad answers. But the public description isn't detailed enough for me to rebuild it, so I couldn't verify it. That's why I ran RewardBench 2 both without Ties (which I could rebuild exactly) and with the published Ties numbers. And as you saw, that one choice changes the result from "quite stable" to "as fragile as RewardBench".

A few other things turned up:

- 16 result files for the original RewardBench are missing the maths questions entirely.
- In 12 of 188 RewardBench 2 runs, at least one other part doesn't match its published score, in one case by 44 points.

None of this means anyone did something wrong on purpose. Big public datasets drift. But if a leaderboard is going to decide which judge people use to train their models, its numbers should be rebuildable by anyone.

## Finding 4: who could be number one?

I also asked: for each model, what is the smallest recipe change that would put it in first place (or tied for first)?

- **RewardBench:** within a 10% change, three different models can be #1: the current leader, QRM-Gemma-2-27B (at about 6%), and Skywork-Reward-Gemma-2-27B-v0.2 (at about 6.5%).
- **RewardBench 2 (five parts):** the leader, Skywork-Reward-V2-Llama-3.1-8B, is the only possible winner until you change almost 70% of the recipe. That is a genuinely solid lead.

So the answer isn't "leaderboards are meaningless". Some wins are rock solid. Some are a coin toss dressed up as a ranking. Right now you can't tell which is which from the leaderboard itself.

## What I'd change

One small addition would fix most of this: **show the flip distance next to each gap.**

"Model A beats model B by 0.7 points (flip distance 6%)" tells you something very different from "Model A beats model B by 5 points (no mix of these tasks reverses it)".

It's cheap to compute. It's the greedy rule above, and it takes milliseconds. Leaderboard maintainers could add it as a column tomorrow.

And if you're the one picking a model: decide what you care about first (safety? code? chat?), reweight the parts to match, and see whether the winner survives. If it doesn't, the leaderboard order shouldn't be your deciding factor.

## What this does not show

I want to be clear about the limits:

- I only change the mix of the existing parts. I don't test whether the questions themselves are good.
- A recipe that flips a ranking isn't automatically a sensible recipe. The flip distance tells you how close the call is, not which recipe is right.
- I didn't test whether a better-ranked judge actually trains a better chatbot.
- The results are from public submissions made by many different people with different settings.

## The paper and code

The full paper, with the proof and every table: https://github.com/Kaustubh1235/leaderboard-flip-distance/blob/main/paper/paper.pdf

Code and data to reproduce every number: https://github.com/Kaustubh1235/leaderboard-flip-distance

If you maintain a leaderboard, or you think I got something wrong, I'd genuinely like to hear it. Reply or DM me.
