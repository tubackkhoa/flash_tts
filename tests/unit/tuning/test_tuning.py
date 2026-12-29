import argparse
import json

import numpy as np
import pytest

from tuning import experiments, measure


def result(shift=0.0):
    rows = [{k: 1.0 + 0.01 * (i % 3) + shift * (1 + 0.1 * (i % 2)) for k in measure.KEYS} for i in range(10)]
    return {**{k: float(np.mean([r[k] for r in rows])) for k in measure.KEYS}, "lines": rows}


def test_dev_and_final_lines_do_not_overlap():
    assert not set(measure.SPLITS["dev"]) & set(measure.SPLITS["final"])


def test_ripple_finds_the_frame_rate():
    t = np.arange(measure.SR * 2) / measure.SR
    noise = np.random.default_rng(0).standard_normal(len(t))
    shaky = noise * (1 + 0.5 * np.sin(2 * np.pi * 80 * t))
    assert measure.frame_ripple(shaky, 3000, 8000) > 3 * measure.frame_ripple(noise, 3000, 8000)


def test_compare_knows_which_way_is_better():
    table = experiments.compare(result(0.5), result()).splitlines()
    words = {line.split()[0]: line.split()[-1] for line in table[1:]}
    assert words["quality"] == "better" and words["buzz"] == "WORSE"
    assert "within noise" in experiments.compare(result(), result())


def test_limits_are_enforced():
    with pytest.raises(argparse.ArgumentTypeError):
        experiments.limited("steps")("5000")


def test_adapter_refuses_code_and_flags_worse_models(tmp_path, monkeypatch):
    pytest.importorskip("harness2")
    from tuning import adapter, final

    voice = adapter.VoiceAdapter("sonnet", "sonnet")
    with pytest.raises(ValueError):
        voice.validate_tree({"scripts/x.py": "print(1)"})
    voice.validate_tree({"skills/plan/SKILL.md": "x", "systemprompt.md": "y"})
    (tmp_path / "choice.json").write_text(json.dumps({"choice": "e1"}))
    monkeypatch.setattr(final, "baseline", lambda split: result())
    monkeypatch.setattr(final, "checkpoint", lambda run, name: tmp_path)
    monkeypatch.setattr(final, "check", lambda *a: result(0.5))
    assert voice.score(tmp_path, "clean")["worse"] == ["char_err", "buzz", "ripple"]
