def test_evaluation_dependency_imports():
    import peft
    from lm_eval import evaluator

    from aftermath_kv.data.evaluation import get_eval_loaders
    from aftermath_kv.evaluation.evaluate import evaluate_ppl

    assert peft.__version__ == "0.18.0"
    assert callable(evaluator.simple_evaluate)
    assert callable(get_eval_loaders)
    assert callable(evaluate_ppl)
