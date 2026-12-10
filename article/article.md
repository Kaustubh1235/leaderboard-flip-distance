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

## Finding 1: a close race at the top of RewardBench

I could only include models that publish their question-by-question results. Among those, the top judge (INF-ORM-Llama3.1-70B) leads the next one (QRM-Gemma-2-27B) by 0.67 points out of 100. (On the official leaderboard there's another model between them, LDL-Reward-Gemma-2-27B, which only publishes its totals. So this is #1 vs #3 on the official board.)

![#1 vs #2 among models with full results](img/2-real-flip.png)

Moving about 6% of the weight is enough to make it a tie: take a little from two test sets (one adversarial chat test, and one that checks the model doesn't refuse harmless questions) and give it to a safety test called DoNotAnswer.

Is that a reasonable recipe? Maybe, maybe not. It more than doubles the weight on DoNotAnswer. But that's exactly the kind of judgement call the leaderboard never shows you.

There is a second, separate wobble. If you randomly resample which questions are in the test, the order of these two models already reverses in about 8% of resamples, with the recipe left untouched.

## Finding 2: about half the top-10 matchups are this close

There are 45 possible pairs among the top 10 models. For each one I computed the flip distance.

![How much weight must move to tie two top-10 models](img/3-tie-curve.png)

Read the blue line like this: on RewardBench, if you allow yourself to move 10% of the weight, about half of all top-10 matchups can be tied.

![Half the top-10 matchups can be tied with a 10% nudge](img/4-counts.png)

- **RewardBench:** 23 of 45 pairs can be tied by moving at most 10% of the weight. 9 of them need 5% or less.
- **RewardBench 2 (the official score, six parts):** also 23 of 45.
- **RewardBench 2 without its "Ties" part:** only 12 of 45.

Why the two RewardBench 2 versions? Ties is the one part whose official score uses a more complex formula (it also looks at how confidently a judge separates right from wrong answers), so I can't rebuild it question by question. The five-part version is the one I could rebuild exactly. The fact that leaving out one part halves the count is itself the lesson: how stable a leaderboard looks depends on how it's put together.

Also note what this is not: it isn't one recipe that ties 23 pairs at once, and it isn't a 51% chance of anything. Each pair has its own nearest tie.

## Finding 3: who could be number one?

I also asked: for each model, what is the smallest recipe change that would put it in first place (or tied for first)?

- **RewardBench:** within a 10% change, three different models can be #1: the current leader, QRM-Gemma-2-27B (at about 6%), and Skywork-Reward-Gemma-2-27B-v0.2 (at about 6.5%).
- **RewardBench 2 (five parts):** the leader, Skywork-Reward-V2-Llama-3.1-8B, is the only possible winner until you change almost 70% of the recipe. That's a solid lead.

So the answer isn't "leaderboards are meaningless". Some leads survive almost any recipe. Others hang on a small choice of weights. Right now you can't tell which is which from the leaderboard itself.

## A note on the data

To check my rebuilt scores, I compared them with the published ones. Almost all matched exactly. A few didn't: 16 result files for the original RewardBench don't cover the maths questions in the current test set, and in 12 of 188 RewardBench 2 runs at least one part doesn't match its published score. I'm checking those with the maintainers before saying more. Others have already reported related issues on the RewardBench GitHub ([#273](https://github.com/allenai/reward-bench/issues/273), [#297](https://github.com/allenai/reward-bench/issues/297)).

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
- The results are from public submissions made by many different people with different settings, and only models that publish per-question results are included.

## The paper and code

The full paper, with the proof and every table: https://github.com/Kaustubh1235/leaderboard-flip-distance/blob/main/paper/paper.pdf

Code and data to reproduce every number: https://github.com/Kaustubh1235/leaderboard-flip-distance

If you maintain a leaderboard, or you think I got something wrong, I'd genuinely like to hear it. Reply or DM me.
