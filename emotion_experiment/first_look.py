#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Быстрый ПЕРВЫЙ ВЗГЛЯД на прогоны (только numpy): валидность инструмента и грубая оценка эффекта.
Это не итоговый анализ, а отправная точка.

Единица анализа - блок (актёр, фраза): 6 клипов-эмоций; значения усреднены по seed.
Почему так: на одну ячейку (актёр, фраза, эмоция) приходится ОДНА запись RAVDESS, поэтому эффект эмоции
неотличим от особенностей конкретной записи. Обобщать на "эмоцию" можно только по блокам (8 шт.), а не по
seed (seed - реплики одного и того же аудио, они уменьшают шум сэмплирования, но не добавляют стимулов).

Тесты
  1. Положительный контроль: речь vs тишина (слышит ли модель вход вообще).
  2. Омнибус-тест эмоции: перестановка меток эмоций внутри блока, T = сумма квадратов средних по эмоциям
     (после центрирования внутри блока). Поправка Бонферрони на число тестов.
  3. Вклад эмоции vs шум сэмплирования: SD между эмоциями внутри блока и SD между seed внутри клипа.
  4. Кластерный бутстреп (по блокам) 95% ДИ отклонения каждой эмоции от среднего по блоку.
  5. Связь с громкостью клипа (Спирмен, 48 клипов) - только для прогона raw.
"""
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

EMO = ["neutral", "calm", "happy", "sad", "angry", "fearful"]
METRICS = {
    "p_speak_raw_pw": None,                                      # P(speak) по T=1, 3 с после стимула (считается из логов)
    "p_speak_pw_mean": lambda m: m["p_speak_pw_mean"],           # P(speak) по распределению сэмплирования
    "entropy_pw_mean": lambda m: m["entropy_pw_mean"],
    "responded_win": lambda m: float(m["responded_win"]),
    "n_words_win": lambda m: float(m["n_words_win"]),
}
NPERM, NBOOT = 20000, 5000


def load(run: Path) -> list[dict]:
    with (run / "trials.jsonl").open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def p_speak_raw_pw(r, pw=38):
    """1 - P(pad) при T=1, среднее по pw кадрам (3 с) после конца стимула; считается из логов."""
    j0 = r["metrics"]["speech_end_frame"]
    return float(np.mean(1.0 - np.array(r["logit_stats"]["p_pad_raw"][j0:j0 + pw])))


def cube(rows, fn):
    """[блоки, 6 эмоций, seed] и список блоков. fn=None -> p_speak_raw_pw из логов."""
    d = collections.defaultdict(dict)
    for r in rows:
        s = r["stimulus"]
        if s["kind"] == "speech":
            v = p_speak_raw_pw(r) if fn is None else fn(r["metrics"])
            d[(s["actor"], s["statement"])].setdefault(s["emotion"], {})[r["seed"]] = v
    blocks = sorted(d)
    seeds = sorted({sd for b in d.values() for e in b.values() for sd in e})
    return np.array([[[d[b][e][sd] for sd in seeds] for e in EMO] for b in blocks]), blocks


def omnibus_p(X, rng):
    Xc = X - X.mean(1, keepdims=True)
    obs = (Xc.mean(0) ** 2).sum()
    perm = np.argsort(rng.random((NPERM,) + X.shape), axis=2)
    P = np.take_along_axis(np.broadcast_to(Xc, (NPERM,) + X.shape), perm, axis=2)
    null = (P.mean(1) ** 2).sum(1)
    return obs, (np.sum(null >= obs) + 1) / (NPERM + 1)


def boot_ci(Xc, rng):
    idx = rng.integers(0, Xc.shape[0], size=(NBOOT, Xc.shape[0]))
    means = Xc[idx].mean(1)                                    # [NBOOT, 6]
    return np.percentile(means, [2.5, 97.5], axis=0)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def rank(a):
    return np.argsort(np.argsort(a)).astype(float)


def main(runs: list[Path]):
    rng = np.random.default_rng(12345)
    n_tests = len(METRICS) * len(runs)
    out = []
    for run in runs:
        rows = load(run)
        out.append(f"\n{'=' * 100}\nПРОГОН: {run.name}  (испытаний: {len(rows)})\n{'=' * 100}")
        # 1. положительный контроль
        sil = [r for r in rows if r["stimulus"]["kind"] == "silence"]
        sp = [r for r in rows if r["stimulus"]["kind"] == "speech"]
        ks, ns = sum(r["metrics"]["responded_win"] for r in sil), len(sil)
        kp, npp = sum(r["metrics"]["responded_win"] for r in sp), len(sp)
        lo_s, hi_s = wilson(ks, ns)
        lo_p, hi_p = wilson(kp, npp)
        out.append(f"[1] Положительный контроль: ответ в окне 6 с  тишина {ks}/{ns}={ks / ns:.2f} [{lo_s:.2f};{hi_s:.2f}]"
                   f"  vs  речь {kp}/{npp}={kp / npp:.2f} [{lo_p:.2f};{hi_p:.2f}]")
        ps_s = np.mean([p_speak_raw_pw(r) for r in sil])
        ps_p = np.mean([p_speak_raw_pw(r) for r in sp])
        out.append(f"    средняя P(speak, T=1) в первые 3 с: тишина {ps_s:.4f}  vs  речь {ps_p:.4f}")

        for name, fn in METRICS.items():
            X3, blocks = cube(rows, fn)
            X = X3.mean(2)                                       # усреднение по seed
            obs, p = omnibus_p(X, rng)
            Xc = X - X.mean(1, keepdims=True)
            lo, hi = boot_ci(Xc, rng)
            sd_emo = np.sqrt(((Xc ** 2).sum(1) / (len(EMO) - 1)).mean())
            sd_seed = float(np.sqrt(X3.var(2, ddof=1).mean())) if X3.shape[2] > 1 else float("nan")
            out.append(f"\n[2-4] {name}: омнибус p={p:.4f} (Бонферрони x{n_tests}: {min(1, p * n_tests):.4f}) | "
                       f"SD между эмоциями внутри блока={sd_emo:.4f} vs SD между seed внутри клипа={sd_seed:.4f}")
            out.append("      " + "  ".join(f"{e:>8}" for e in EMO))
            out.append("      " + "  ".join(f"{v:+8.4f}" for v in Xc.mean(0)) + "   <- отклонение от среднего по блоку")
            out.append("      " + "  ".join(f"{v:+8.4f}" for v in lo) + "   <- 95% ДИ (нижн.)")
            out.append("      " + "  ".join(f"{v:+8.4f}" for v in hi) + "   <- 95% ДИ (верхн.)")
            if run.name.endswith("raw") and name == "p_speak_raw_pw":
                rms = {}
                for r in sp:
                    s = r["stimulus"]
                    rms[(s["actor"], s["statement"], s["emotion"])] = r["input"]["rms_dbfs"]
                xs, ys = [], []
                for bi, b in enumerate(blocks):
                    for ei, e in enumerate(EMO):
                        xs.append(rms[(b[0], b[1], e)])
                        ys.append(X[bi, ei])
                rho = np.corrcoef(rank(np.array(xs)), rank(np.array(ys)))[0, 1]
                out.append(f"[5] Спирмен(RMS клипа, P(speak)) по {len(xs)} клипам: rho={rho:+.3f}")
    text = "\n".join(out)
    print(text)
    return text


if __name__ == "__main__":
    runs = [Path(p) for p in sys.argv[1:]]
    if not runs:
        sys.exit("usage: first_look.py RUN_DIR [RUN_DIR ...]")
    txt = main(runs)
    name = "first_look_" + "+".join(r.name.replace("20261126_", "") for r in runs) + ".txt"
    (runs[0].parent / name).write_text(txt, encoding="utf-8")
    print(f"\n(сохранено: {runs[0].parent / name})")
