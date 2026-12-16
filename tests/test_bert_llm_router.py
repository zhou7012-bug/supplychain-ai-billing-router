import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from supplychain_ai.classifier.two_stage_router import (
    LLMFallbackClassifier,
    TwoStageCategoryRouter,
)
from supplychain_ai.models import ClassifyRoute


class TestBertLLMRouter(unittest.TestCase):
    def test_fast_path_zero_token_and_long_tail_llm_fallback(self) -> None:
        router = TwoStageCategoryRouter(confidence_threshold=0.90)

        # 7 high-frequency items -> local BERT fast path (0 tokens)
        fast_items = ["农夫山泉矿泉水一箱", "晨光A4纸5包", "耐克运动鞋", "苹果手机", "羽绒服", "三只松鼠零食", "工业锂电池"]
        for item in fast_items:
            res = router.classify(item)
            self.assertEqual(res.route, ClassifyRoute.BERT_FAST_PATH)
            self.assertEqual(res.llm_tokens_used, 0)
            self.assertGreaterEqual(res.confidence, 0.90)

        # 3 colloquial / long-tail items -> LLM fallback
        tail_res = router.classify("露营用的小型压缩气罐两瓶")
        self.assertEqual(tail_res.route, ClassifyRoute.LLM_FALLBACK)
        self.assertTrue(tail_res.restricted)
        self.assertGreater(tail_res.llm_tokens_used, 0)

        router.classify("给爸妈买的保健品礼盒")
        router.classify("机房替换用的工控主板")

        summary = router.metrics_summary()
        self.assertEqual(summary["total_requests"], 10)
        self.assertEqual(summary["fast_path_hits"], 7)
        self.assertGreaterEqual(summary["fast_path_intercept_rate"], 0.65)
        self.assertGreaterEqual(summary["token_saving_ratio"], 0.65)

    def test_prompt_hot_reload_and_llm_timeout_degradation(self) -> None:
        llm = LLMFallbackClassifier(prompt_version="v1", simulate_failure=True)
        router = TwoStageCategoryRouter(llm=llm)
        llm.update_prompt("v2-nacos-hotfix")

        res = router.classify("从未见过的口语化非标配件")
        self.assertEqual(res.route, ClassifyRoute.RULE_DEGRADED)
        self.assertEqual(res.llm_tokens_used, 0)
        self.assertEqual(res.prompt_version, "v2-nacos-hotfix")


if __name__ == "__main__":
    unittest.main()
