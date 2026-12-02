"""so_openq reward: precheck + answer extractor + science_v3c correctness + science_chunks_v2 chunk check -> one reward.

    from so_openq_reward import ascore, OpenAIJudge, JudgeSettings, RewardSettings
    judge = OpenAIJudge(JudgeSettings(base_url=..., model="Sparset/Thinklite-27B"))
    out = await ascore(row, response, judge)          # out["reward"], plus every part
"""
from .judge import OpenAIJudge, response_format
from .reward import ascore, final_reward, score
from .settings import JudgeSettings, RewardSettings

__all__ = ["ascore", "score", "final_reward", "OpenAIJudge", "JudgeSettings", "RewardSettings", "response_format"]
