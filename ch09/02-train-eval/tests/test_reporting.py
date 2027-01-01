"""Exercise reporting without running inference or downloading model weights."""

import json

import pytest

import compare
import eval as evaluator


def test_short_run_counts(tmp_path, monkeypatch, capsys):
    (tmp_path / "step_4000").mkdir()
    monkeypatch.setattr(evaluator, "CKPT_ROOT", tmp_path)
    monkeypatch.setattr(evaluator, "OUT_JSON", tmp_path / "eval.json")
    monkeypatch.setattr(evaluator, "OUT_PNG", tmp_path / "eval.png")
    monkeypatch.setattr(evaluator, "EVAL_STEPS", [4000])
    monkeypatch.setattr(evaluator, "N_EPISODES", 2)
    row = dict(train_step=4000, success_rate=0.5, n_success=1, avg_max_z=0.1, n_grasp=2)
    monkeypatch.setattr(evaluator, "evaluate_one", lambda path, device: row)
    evaluator.main()
    log = capsys.readouterr().out
    assert "(1/2)" in log and "grasp=2/2" in log
    assert json.loads(evaluator.OUT_JSON.read_text())["n_episodes"] == 2
    assert evaluator.OUT_PNG.is_file()


@pytest.mark.parametrize("episodes,seed,steps", [
    (20, 42, compare.CH09_STEPS),
    (2, 42, compare.CH09_STEPS),
    (20, 43, compare.CH09_STEPS),
    (20, 42, compare.CH09_STEPS[:-1]),
    (20, 42, compare.CH09_STEPS[::-1]),
])
def test_comparison_inputs(tmp_path, monkeypatch, episodes, seed, steps):
    path = tmp_path / "eval.json"
    monkeypatch.setattr(compare, "CH09_JSON", path)
    rows = [{"train_step": step} for step in steps]
    path.write_text(json.dumps(dict(n_episodes=episodes, seed=seed, stages=rows)))
    if (episodes, seed, steps) == (20, 42, compare.CH09_STEPS):
        assert compare.load_ch09_stages() == rows
    else:
        with pytest.raises(ValueError, match="20 episodes"):
            compare.load_ch09_stages()
