## 1. Length penalty on wrong trajectories
#### Description
In a group where all rollouts are wrong, and maybe some of them have artifacts (loops, incoherence) - they can still get positive advantage because one of the rollouts is longer (hence, it has more penalty).

The group std is what makes it full-size: the longest reply gets −2.47 and the others about +0.35, however small the penalty.

The reward gives the same 0 to a wrong answer, a loop and gibberish, so in an all-wrong group nothing ranks garbage below an honest attempt. Only length decides.
#### Possible fix
1. Don't give penalty to incorrect rollouts
2. Don't use std normalization (Dr. GRPO, controversial, but may be good)
3. (also) Drop groups that only have wrong trajectories (trainer.algorithm.dynamic_sampling.type: filter)

## 2. Very long rollouts influence most of the weight update (what could be raising entropy)
#### Description
We use token_mean loss, so longer responses influence loss more, than short ones.

It's mostly fluent text, but gets zero reward, so it raises the entropy.

#### Possible fix
1. use prompt_mean/sequence_mean (may not be good)

## 3. Rollouts that loop/cap stay in the loss ()
#### Description
Loop for 65k tokens and you're still there (you get 0 reward + penalty), but you might even get positive advantage because of 1. problem

#### Possible fix
1. skyrl.generator.apply_overlong_filtering: true
2. stop loops during generation
3. lower the cap of the generation (probably not our case) 

## 4. Staleness
#### Description
Very off-policy rollouts, and also they are long, so they drive most

#### Possible fix
1. Drop groups with big staleness


## RESOURCES

MiniMax-M1
https://arxiv.org/html/2506.13585
(exactly our case)

The main takeaway: our collapse is a known consequence of combining group-normalised advantages, token-level loss and very long outputs, and at a cap like ours it does not go away with tuning alone.


## TODO

Read about DAPO filtering (drop all wrong rollouts)